"""M0 attempt 3 (D-003 option C): HDC keys from causal syntactic state (astfeat.py) + the last three tokens.

Components, all giving p(true token) at every dev position of the two halves used in R-0010:
  base  : KN5, per-file and whole-stream dynamic n-gram caches, bigram file cache (from x1c *_probs.npz)
  S     : exact count model on the same syntactic state: Witten-Bell (state, t-1, t-2) -> (state, t-1) -> (state)
          -> KN5; counts from train, then updated online while reading dev in order (as the dynamic caches are)
  H     : HDC-AST: key = majority bundle of role ⊗ value for the 13 syntactic columns (1 vote each) and the last
          three tokens (3, 2, 1 votes), 19 votes, D = 8192. Neighbours = near-exact search (1024-bit sketch scan
          over all memory, top 64 re-ranked on the full 8192 bits) over train + dev positions already read.
          p = Σ exp(-(d - dmin)/τ)·[next = w] over the k nearest; (k, τ) chosen on the fit half.
Mixture weights by EM on one half, loss on the other, both directions. Pre-registered pass (JOURNAL 2026-12-26):
gain of H over base+S ≥ 0.05 nats, mean over 3 codebook seeds, both folds.
"""
import argparse, json, os, sys, time
import numpy as np
import numba as nb

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--probs", default="x1c_py_s1", help="x1c probs npz with the base components (same positions)")
ap.add_argument("--tag", default="x1d_py_s1")
ap.add_argument("--recall", type=int, default=300, help="queries for a full-8192 brute-force recall check")
ap.add_argument("--key", default="v1", choices=["v1", "v2"],
                help="v1: 13 syntax columns + last 3 tokens (19 votes). v2 (attempt 4): + tokens t-4..t-6 and the set of "
                     "up to 8 latest bound names in scope (data flow, T3), variable vote count with a tie-break vote")
ap.add_argument("--device", default="numba", choices=["numba", "cuda", "torch-cpu", "jax"],
                help="neighbour shortlist: numba scan on CPU, or the matrix-product search of knn_gpu.py")
args = ap.parse_args()

P = "/mnt/data/kham/data/pystd/"
W, SKW = 128, 16
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int32)
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int32)
Ftr = np.load(P + "train_syn.npy"); Fev = np.load(P + "dev_syn.npy")
NF = Ftr.shape[1]
half = len(ev) // 2
SCORE, FIT = (48, half), (half + 48, len(ev))
stream = np.concatenate([tr, ev]); F = np.concatenate([Ftr, Fev]); NT = len(tr)
t_all = time.time()

# ---------------- S: exact count model on the syntactic state (static train + online dev) ----------------
def state_hash(F):
    h = np.zeros(len(F), np.uint64)
    for c in range(F.shape[1]):
        h = (h ^ (F[:, c].astype(np.int64) + 7).astype(np.uint64)) * np.uint64(0x100000001B3)
    return h


z = np.load(f"/mnt/data/kham/logs/{args.probs}_probs.npz")
pk_dev = np.zeros(len(ev)); pk_dev[SCORE[0]:SCORE[1]] = z["S_pk"]; pk_dev[FIT[0]:FIT[1]] = z["F_pk"]
sh = state_hash(F)
prev1 = np.concatenate([[0], stream[:-1]]).astype(np.uint64); prev2 = np.concatenate([[0, 0], stream[:-2]]).astype(np.uint64)
M = np.uint64(0x9E3779B97F4A7C15)
ctx = [sh * M ^ (prev1 + np.uint64(1)) * np.uint64(0xC2B2AE3D27D4EB4F) ^ (prev2 + np.uint64(3)) * np.uint64(0x165667B19E3779F9),
       sh * M ^ (prev1 + np.uint64(1)) * np.uint64(0xC2B2AE3D27D4EB4F),
       sh]


@nb.njit(cache=True)
def count_model(ctx0, ctx1, ctx2, stream, valid, NT, pk_dev, lo1, hi1, lo2, hi2, cap_bits):
    """Open-addressing tables keyed by (context) and (context, word); one pass over train then dev.
    Returns p(true) for dev positions in [lo1,hi1) ∪ [lo2,hi2) (dev-relative), others 0."""
    cap = 1 << cap_bits
    mask = cap - 1
    ck = np.zeros((3, cap), np.uint64); ctot = np.zeros((3, cap), np.int32); ctyp = np.zeros((3, cap), np.int32)
    wk = np.zeros((3, cap), np.uint64); wc = np.zeros((3, cap), np.int32)
    out = np.zeros(len(stream) - NT)
    for t in range(len(stream)):
        if not valid[t]:
            continue
        w = np.uint64(stream[t])
        d = t - NT
        want = d >= 0 and ((lo1 <= d < hi1) or (lo2 <= d < hi2))
        if want:
            p = pk_dev[d]
            for lv in range(2, -1, -1):          # lowest order first: state, then +t-1, then +t-2
                c = ctx2[t] if lv == 2 else (ctx1[t] if lv == 1 else ctx0[t])
                key = c | np.uint64(1)
                i = np.int64(key & np.uint64(mask))
                while ck[lv, i] != 0 and ck[lv, i] != key:
                    i = (i + 1) & mask
                if ck[lv, i] == key and ctot[lv, i] > 0:
                    k2 = (c * np.uint64(0x9E3779B97F4A7C15) ^ (w + np.uint64(11)) * np.uint64(0xD6E8FEB86659FD93)) | np.uint64(1)
                    j = np.int64(k2 & np.uint64(mask))
                    cw = 0
                    while wk[lv, j] != 0:
                        if wk[lv, j] == k2:
                            cw = wc[lv, j]
                            break
                        j = (j + 1) & mask
                    T_ = ctyp[lv, i]; N_ = ctot[lv, i]
                    p = (cw + T_ * p) / (N_ + T_)
            out[d] = p
        for lv in range(3):
            c = ctx2[t] if lv == 2 else (ctx1[t] if lv == 1 else ctx0[t])
            key = c | np.uint64(1)
            i = np.int64(key & np.uint64(mask))
            while ck[lv, i] != 0 and ck[lv, i] != key:
                i = (i + 1) & mask
            ck[lv, i] = key
            k2 = (c * np.uint64(0x9E3779B97F4A7C15) ^ (w + np.uint64(11)) * np.uint64(0xD6E8FEB86659FD93)) | np.uint64(1)
            j = np.int64(k2 & np.uint64(mask))
            while wk[lv, j] != 0 and wk[lv, j] != k2:
                j = (j + 1) & mask
            if wk[lv, j] == 0:
                wk[lv, j] = k2
                ctyp[lv, i] += 1
            wc[lv, j] += 1
            ctot[lv, i] += 1
    return out


valid = (stream != 0) & (F[:, 0] >= 0)
t0 = time.time()
ps_dev = count_model(ctx[0], ctx[1], ctx[2], stream, valid, NT, pk_dev, SCORE[0], SCORE[1], FIT[0], FIT[1], 23)
ps_dev = np.where(ps_dev > 0, ps_dev, pk_dev)   # <|doc|> positions: fall back to KN5 (as every component does)
del ctx
print(f"S: count model {time.time()-t0:.0f}s", flush=True)

# ---------------- H: HDC keys ----------------
rng = np.random.default_rng(1000 + args.seed)
def rnd(*shape):
    return rng.integers(0, 2**63, size=shape + (W,), dtype=np.int64).astype(np.uint64) ^ (rng.integers(0, 2, size=shape + (W,), dtype=np.int64).astype(np.uint64) << np.uint64(63))
VMAX = int(F.max()) + 1
feat_tab = rnd(NF, VMAX) ^ rnd(NF)[:, None, :]          # role_c ⊗ value_c[v]
tok_tab = rnd(3, 8192) ^ rnd(3)[:, None, :]              # role_prev_i ⊗ token
tok_tab[1] = np.roll(tok_tab[1], 1, axis=1)               # ρ for position (on top of distinct roles)
tok_tab[2] = np.roll(tok_tab[2], 2, axis=1)
VOTES = np.array([1] * NF + [3, 2, 1], np.int64)           # 19 votes: no ties


@nb.njit(parallel=True, cache=True)
def build_keys(F, stream, feat_tab, tok_tab, keys, sk):
    n = len(stream)
    NF = F.shape[1]
    for t in nb.prange(n):
        if F[t, 0] < 0:
            continue
        for wd in range(128):
            c0 = np.uint64(0); c1 = np.uint64(0); c2 = np.uint64(0); c3 = np.uint64(0); c4 = np.uint64(0)
            for it in range(NF + 6):
                if it < NF:
                    x = feat_tab[it, F[t, it], wd]
                else:
                    r = it - NF          # 0,1,2 -> prev1 x3; 3,4 -> prev2 x2; 5 -> prev3 x1
                    lag = 1 if r < 3 else (2 if r < 5 else 3)
                    tk = stream[t - lag] if t - lag >= 0 else 0
                    x = tok_tab[lag - 1, tk, wd]
                carry = x
                n0 = c0 ^ carry; carry = c0 & carry; c0 = n0
                n1 = c1 ^ carry; carry = c1 & carry; c1 = n1
                n2 = c2 ^ carry; carry = c2 & carry; c2 = n2
                n3 = c3 ^ carry; carry = c3 & carry; c3 = n3
                c4 = c4 ^ carry
            maj = c4 | (c3 & (c2 | c1))          # count >= 10 of 19
            keys[t, wd] = maj
            if wd < 16:
                sk[t, wd] = maj


@nb.njit(cache=True)
def mix64(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@nb.njit(parallel=True, cache=True)
def build_keys_v2(F, NMS, stream, feat_tab, tok6, role_nm, tie, seed, keys, sk):
    """Majority of: 13 syntax items (1 vote), tokens t-1..t-6 (4,3,2,2,1,1 votes), each bound name in scope
    (1 vote, role ⊗ name vector, a set: no position), plus one tie-break vote when the total is even."""
    n = len(stream); NF = F.shape[1]; NN = NMS.shape[1]
    LAGV = np.array([4, 3, 2, 2, 1, 1])
    for t in nb.prange(n):
        if F[t, 0] < 0:
            continue
        nn = 0
        for j in range(NN):
            if NMS[t, j] != 0:
                nn += 1
        total = NF + 13 + nn
        even = total % 2 == 0
        if even:
            total += 1
        thr = total // 2 + 1
        for wd in range(128):
            c = np.zeros(6, np.uint64)
            for it in range(NF + 13 + nn + (1 if even else 0)):
                if it < NF:
                    x = feat_tab[it, F[t, it], wd]
                elif it < NF + 13:
                    r = it - NF; acc = 0; lag = 0
                    for L in range(6):
                        acc += LAGV[L]
                        if r < acc:
                            lag = L + 1; break
                    tk = stream[t - lag] if t - lag >= 0 else 0
                    x = tok6[lag - 1, tk, wd]
                elif it < NF + 13 + nn:
                    j = it - NF - 13
                    x = role_nm[wd] ^ mix64(np.uint64(NMS[t, j]) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(wd) * np.uint64(0xD1B54A32D192ED03) + seed)
                else:
                    x = tie[wd]
                carry = x
                for b in range(6):
                    nw = c[b] ^ carry; carry = c[b] & carry; c[b] = nw
            gt = np.uint64(0); eq = ~np.uint64(0)
            for b in range(5, -1, -1):
                if (thr >> b) & 1:
                    eq = eq & c[b]
                else:
                    gt = gt | (eq & c[b]); eq = eq & ~c[b]
            maj = gt | eq
            keys[t, wd] = maj
            if wd < 16:
                sk[t, wd] = maj


keys = np.zeros((len(stream), W), np.uint64); sk = np.zeros((len(stream), SKW), np.uint64)
t0 = time.time()
if args.key == "v1":
    build_keys(F, stream, feat_tab, tok_tab, keys, sk)
else:
    NMS = np.concatenate([np.load(P + "train_scope.npy"), np.load(P + "dev_scope.npy")])
    tok6 = rnd(6, 8192) ^ rnd(6)[:, None, :]
    for L in range(6):
        tok6[L] = np.roll(tok6[L], L, axis=1)
    build_keys_v2(F, NMS, stream, feat_tab, tok6, rnd(), rnd(), np.uint64(args.seed), keys, sk)
    del NMS, tok6
print(f"H: keys built {time.time()-t0:.0f}s ({keys.nbytes/1e9:.2f} GB)", flush=True)

KS = np.array([8, 32]); TAUS = np.array([16.0, 48.0, 128.0, 400.0])


@nb.njit(cache=True)
def pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(parallel=True, cache=True)
def knn(qidx, keys, sk, valid, stream, KS, TAUS, out, dmin_out):
    """Blocks of 32 queries share one scan over memory (sketch distance); causal: memory index m < query q."""
    SL = 64; B = 32
    nblk = (len(qidx) + B - 1) // B
    for blk in nb.prange(nblk):
        a = blk * B; b = min(a + B, len(qidx)); nq = b - a
        bd = np.full((nq, SL), 1 << 30, np.int64); bi = np.full((nq, SL), -1, np.int64)
        worst = np.full(nq, 1 << 30, np.int64); wpos = np.zeros(nq, np.int64)
        qsk = np.empty((nq, 16), np.uint64)
        qmax = 0
        for j in range(nq):
            q = qidx[a + j]
            qmax = max(qmax, q)
            for wd in range(16):
                qsk[j, wd] = sk[q, wd]
        mw = np.empty(16, np.uint64)
        for m in range(qmax):
            if not valid[m]:
                continue
            for wd in range(16):
                mw[wd] = sk[m, wd]
            for j in range(nq):
                if m >= qidx[a + j]:
                    continue
                d = 0
                for wd in range(16):
                    d += pc(qsk[j, wd] ^ mw[wd])
                if d < worst[j]:
                    bd[j, wpos[j]] = d; bi[j, wpos[j]] = m
                    wv = -1; wp = 0
                    for s in range(SL):
                        if bd[j, s] > wv:
                            wv = bd[j, s]; wp = s
                    worst[j] = wv; wpos[j] = wp
        for j in range(nq):
            q = qidx[a + j]
            fd = np.full(SL, 1 << 30, np.int64)
            for s in range(SL):
                if bi[j, s] >= 0:
                    d = 0
                    for wd in range(128):
                        d += pc(keys[q, wd] ^ keys[bi[j, s], wd])
                    fd[s] = d
            order = np.argsort(fd)
            dmin = fd[order[0]]
            dmin_out[a + j] = dmin
            true = stream[q]
            for ka in range(len(KS)):
                for tb in range(len(TAUS)):
                    num = 0.0; den = 0.0
                    for r in range(KS[ka]):
                        s = order[r]
                        if bi[j, s] < 0:
                            continue
                        w = np.exp(-(fd[s] - dmin) / TAUS[tb])
                        den += w
                        if stream[bi[j, s]] == true:
                            num += w
                    out[a + j, ka * len(TAUS) + tb] = num / den if den > 0 else 0.0


@nb.njit(parallel=True, cache=True)
def knn_full(qidx, keys, valid, k):
    res = np.zeros((len(qidx), k), np.int64)
    for qi in nb.prange(len(qidx)):
        q = qidx[qi]
        bd = np.full(k, 1 << 30, np.int64); bi = np.full(k, -1, np.int64); worst = 1 << 30; wpos = 0
        for m in range(q):
            if not valid[m]:
                continue
            d = 0
            for wd in range(128):
                d += pc(keys[q, wd] ^ keys[m, wd])
            if d < worst:
                bd[wpos] = d; bi[wpos] = m
                worst = -1
                for s in range(k):
                    if bd[s] > worst:
                        worst = bd[s]; wpos = s
        res[qi] = bd[np.argsort(bd)]
    return res


# The key at position m describes the context *before* token m; its "next" is stream[m] itself.
qS = np.arange(NT + SCORE[0], NT + SCORE[1]); qF = np.arange(NT + FIT[0], NT + FIT[1])
t0 = time.time()
hS = np.zeros((len(qS), len(KS) * len(TAUS))); dS = np.zeros(len(qS), np.int64)
hF = np.zeros((len(qF), len(KS) * len(TAUS))); dF = np.zeros(len(qF), np.int64)
CH = 8000
LIMIT = int(os.environ.get("X1D_LIMIT", "0"))   # smoke test: only the first LIMIT queries of each half
if args.device != "numba":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import knn_gpu
    def knn(qidx, keys, sk, valid, stream, KS, TAUS, out, dmin_out):   # same contract as the numba version
        lg = lambda i, n: print(f"    shortlist {i}/{n} {(time.time()-t0)/60:.1f} min", flush=True)
        if args.device == "jax":
            cand = knn_gpu.shortlist_jax(qidx, sk, valid, log=lg)
        else:
            cand = knn_gpu.shortlist(qidx, sk, valid, device="cuda" if args.device == "cuda" else "cpu", log=lg)
        knn_gpu.rerank(qidx, cand, keys, stream, KS, TAUS, out, dmin_out)
    CH = 1 << 30
for qs, h, dm, name in ((qS, hS, dS, "S"), (qF, hF, dF, "F")):
    for c in range(0, LIMIT or len(qs), CH):
        e = min(c + CH, LIMIT or len(qs))
        knn(qs[c:e], keys, sk, valid, stream, KS, TAUS, h[c:e], dm[c:e])
        el = time.time() - t0
        print(f"  knn {name} {c + CH}/{len(qs)}  {el/60:.1f} min", flush=True)
knn_min = (time.time() - t0) / 60

# recall of the sketch shortlist vs full brute force (distance of the 8th neighbour)
rq = np.sort(np.random.default_rng(5).choice(qS, max(args.recall, 1), replace=False))
full8 = knn_full(rq, keys, valid, 8)
tmp = np.zeros((len(rq), len(KS) * len(TAUS))); tmpd = np.zeros(len(rq), np.int64)
knn(rq, keys, sk, valid, stream, KS, TAUS, tmp, tmpd)
recall = dict(full_dmin_mean=float(full8[:, 0].mean()), shortlist_dmin_mean=float(tmpd.mean()),
              dmin_equal_share=float((full8[:, 0] == tmpd).mean()))
print("recall check", recall, flush=True)

# ---------------- mixtures by EM, 2-fold ----------------
def comps(h, X, ps):
    hb = X["hb"]
    return {"pk": X["pk"], "pd_file": X["pd_file"], "pd_all": X["pd_all"], "pb": np.where(hb, X["pb"], X["pk"]),
            "ps": ps, "ph": h}


def em(Pm, iters=200):
    k = Pm.shape[1]; w = np.full(k, 1.0 / k)
    for _ in range(iters):
        r = Pm * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
    return w


def loss(Pm, w):
    return float(-np.log(Pm @ w).mean())


EPS = 1e-12
X = {"S": {k[2:]: z[k] for k in z.files if k.startswith("S_")}, "F": {k[2:]: z[k] for k in z.files if k.startswith("F_")}}
PS = {"S": ps_dev[SCORE[0]:SCORE[1]], "F": ps_dev[FIT[0]:FIT[1]]}
H = {"S": hS, "F": hF}
assert len(PS["S"]) == len(X["S"]["pk"]) and len(PS["F"]) == len(X["F"]["pk"])
SETS = {"base": ["pk", "pd_file", "pd_all", "pb"], "base+S": ["pk", "pd_file", "pd_all", "pb", "ps"],
        "base+H": ["pk", "pd_file", "pd_all", "pb", "ph"], "base+S+H": ["pk", "pd_file", "pd_all", "pb", "ps", "ph"],
        "kn5": ["pk"], "kn5+H": ["pk", "ph"], "kn5+S": ["pk", "ps"]}
res = dict(args=vars(args), knn_min=round(knn_min, 1), recall=recall, folds={})
for fit, sco in (("F", "S"), ("S", "F")):
    # choose (k, τ) on the fit half with the full mixture
    best_v, best_l = 0, 1e9
    for v in range(H[fit].shape[1]):
        C = comps(H[fit][:, v], X[fit], PS[fit]); Pm = np.stack([C[c] for c in SETS["base+S+H"]], 1) + EPS
        l = loss(Pm, em(Pm, 60))
        if l < best_l:
            best_l, best_v = l, v
    Cf = comps(H[fit][:, best_v], X[fit], PS[fit]); Cs = comps(H[sco][:, best_v], X[sco], PS[sco])
    r = {"variant": dict(k=int(KS[best_v // len(TAUS)]), tau=float(TAUS[best_v % len(TAUS)]))}
    for name, cs in SETS.items():
        Pf = np.stack([Cf[c] for c in cs], 1) + EPS; Ps_ = np.stack([Cs[c] for c in cs], 1) + EPS
        w = em(Pf)
        r[name] = round(loss(Ps_, w), 4); r["w_" + name] = [round(float(x), 3) for x in w]
    r["gain_S_over_base"] = round(r["base"] - r["base+S"], 4)
    r["gain_H_over_base"] = round(r["base"] - r["base+H"], 4)
    r["gain_H_over_base+S"] = round(r["base+S"] - r["base+S+H"], 4)
    r["gain_H_over_kn5"] = round(r["kn5"] - r["kn5+H"], 4)
    res["folds"][f"fit_{fit}_score_{sco}"] = r
    print(fit, "->", sco, json.dumps(r), flush=True)
g = [v["gain_H_over_base+S"] for v in res["folds"].values()]
res["mean_gain_H_over_base+S"] = round(float(np.mean(g)), 4)
res["mean_gain_S_over_base"] = round(float(np.mean([v["gain_S_over_base"] for v in res["folds"].values()])), 4)
res["mean_gain_H_over_base"] = round(float(np.mean([v["gain_H_over_base"] for v in res["folds"].values()])), 4)
res["pass"] = bool(res["mean_gain_H_over_base+S"] >= 0.05)
res["total_min"] = round((time.time() - t_all) / 60, 1)
np.savez_compressed(f"/mnt/data/kham/logs/{args.tag}_probs.npz", hS=hS, hF=hF, dS=dS, dF=dF, psS=PS["S"], psF=PS["F"])
json.dump(res, open(f"/mnt/data/kham/logs/kham_{args.tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))
