"""M0 confirmation on the untouched TEST split (protocol 6.1; each run logged in TEST_LOG.md, at most 2 per milestone).
Winning configuration (attempt 4): HDC key v2 with a NEW codebook seed, k = 32, τ = 128 (the variant chosen on dev
in every fold). Mixture weights are fitted on dev (both halves pooled, seed-1 HDC arrays) and applied unchanged
to test. Exact side = the strong exact baseline of x1e_check.py (KN5, bigram file cache, dynamic caches order 4
and 7 per file + whole stream, static ∞-gram on train, syntactic count model S). Memory for HDC and S = train +
test positions already read.
  python kham/x1t.py --seed 4
"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1lib import dyn_cache, InfGram
from kn import KN

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=4)
ap.add_argument("--fit", default="x1e_py_s1", help="dev HDC arrays used to fit the weights")
ap.add_argument("--ptag", default="x1c_py_s1")
ap.add_argument("--tag", default="x1t_py_s4")
args = ap.parse_args()
P = "/mnt/data/kham/data/pystd/"; W, SKW = 128, 16
t_all = time.time()
def state_hash(F):
    h = np.zeros(len(F), np.uint64)
    for c in range(F.shape[1]):
        h = (h ^ (F[:, c].astype(np.int64) + 7).astype(np.uint64)) * np.uint64(0x100000001B3)
    return h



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



def bigram_cache(ev, lo, hi):
    pb = np.zeros(hi - lo); hb = np.zeros(hi - lo, bool)
    bi = defaultdict(Counter); s = lo
    while s > 0 and ev[s - 1] != 0:
        s -= 1
    for t in range(s, hi):
        if ev[t] == 0:
            bi.clear()
        if t >= lo and t > 0 and ev[t] != 0:
            c = bi.get(ev[t - 1])
            if c:
                pb[t - lo] = c[ev[t]] / sum(c.values()); hb[t - lo] = True
        if ev[t] != 0 and t > 0 and ev[t - 1] != 0:
            bi[ev[t - 1]][ev[t]] += 1
    return pb, hb


def em(Pm, it=200):
    w = np.full(Pm.shape[1], 1 / Pm.shape[1])
    for _ in range(it):
        r = Pm * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
    return w


tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
dv = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
te = np.fromfile(P + "test.bin", dtype=np.uint16).astype(np.int64)
ig = InfGram(tr)
EX = ["pk", "pb", "pd_file", "pd_all", "d7f", "d7a", "pinf", "ps"]
VI = 1 * 4 + 2                     # x1d variant index of k = 32, τ = 128

# ---- 1. weights on dev ----
z = np.load(f"/mnt/data/kham/logs/{args.ptag}_probs.npz"); h = np.load(f"/mnt/data/kham/logs/{args.fit}_probs.npz")
half = len(dv) // 2
rows = []
for hf, (a, b) in {"S": (48, half), "F": (half + 48, len(dv))}.items():
    pk = z[f"{hf}_pk"]
    n, tot, c = ig.query(dv, np.arange(a, b), 64, 10**9)
    pbd, hbd = bigram_cache(dv, a, b)    # same functions as on test, so the fitted weights mean the same thing
    comp = dict(pk=pk, pb=np.where(hbd, pbd, pk), pd_file=dyn_cache(dv, a, b, pk, True, 4, 17), pd_all=dyn_cache(dv, a, b, pk, False, 4, 21),
                d7f=dyn_cache(dv, a, b, pk, True, 7, 18), d7a=dyn_cache(dv, a, b, pk, False, 7, 21),
                pinf=np.where((tot > 0) & (c >= 0), c / np.maximum(tot, 1), pk), ps=h[f"ps{hf}"], H=h[f"h{hf}"][:, VI])
    rows.append(np.stack([comp[k] for k in EX + ["H"]], 1))
D = np.concatenate(rows) + 1e-12
w_ex = em(D[:, :-1]); w_h = em(D)
print("weights fitted on dev", w_ex.round(3).tolist(), w_h.round(3).tolist(), flush=True)

# ---- 2. test components ----
a, b = 48, len(te)
pos = np.arange(a, b)
kn = KN(tr, 5); pk, _ = kn.prob(te, pos); del kn
pb, hb = bigram_cache(te, a, b)
n, tot, c = ig.query(te, pos, 64, 10**9)
T = dict(pk=pk, pb=np.where(hb, pb, pk), pd_file=dyn_cache(te, a, b, pk, True, 4, 17), pd_all=dyn_cache(te, a, b, pk, False, 4, 21),
         d7f=dyn_cache(te, a, b, pk, True, 7, 18), d7a=dyn_cache(te, a, b, pk, False, 7, 21),
         pinf=np.where((tot > 0) & (c >= 0), c / np.maximum(tot, 1), pk))
print(f"exact components {time.time()-t_all:.0f}s", flush=True)
Ftr = np.load(P + "train_syn.npy"); Fte = np.load(P + "test_syn.npy")
stream = np.concatenate([tr, te]).astype(np.int32); F = np.concatenate([Ftr, Fte]); NT = len(tr)
sh = state_hash(F)
prev1 = np.concatenate([[0], stream[:-1]]).astype(np.uint64); prev2 = np.concatenate([[0, 0], stream[:-2]]).astype(np.uint64)
M = np.uint64(0x9E3779B97F4A7C15)
ctx = [sh * M ^ (prev1 + np.uint64(1)) * np.uint64(0xC2B2AE3D27D4EB4F) ^ (prev2 + np.uint64(3)) * np.uint64(0x165667B19E3779F9),
       sh * M ^ (prev1 + np.uint64(1)) * np.uint64(0xC2B2AE3D27D4EB4F), sh]
valid = (stream != 0) & (F[:, 0] >= 0)
pk_full = np.zeros(len(te)); pk_full[a:b] = pk
ps = count_model(ctx[0], ctx[1], ctx[2], stream, valid, NT, pk_full, a, b, 0, 0, 23)[a:b]
T["ps"] = np.where(ps > 0, ps, pk)
del ctx, sh, prev1, prev2
rng = np.random.default_rng(1000 + args.seed)
def rnd(*shape):
    return rng.integers(0, 2**63, size=shape + (W,), dtype=np.int64).astype(np.uint64) ^ (rng.integers(0, 2, size=shape + (W,), dtype=np.int64).astype(np.uint64) << np.uint64(63))
NF = F.shape[1]; VMAX = int(F.max()) + 1
feat_tab = rnd(NF, VMAX) ^ rnd(NF)[:, None, :]
tok6 = rnd(6, 8192) ^ rnd(6)[:, None, :]
for L in range(6):
    tok6[L] = np.roll(tok6[L], L, axis=1)
NMS = np.concatenate([np.load(P + "train_scope.npy"), np.load(P + "test_scope.npy")])
keys = np.zeros((len(stream), W), np.uint64); sk = np.zeros((len(stream), SKW), np.uint64)
build_keys_v2(F, NMS, stream, feat_tab, tok6, rnd(), rnd(), np.uint64(args.seed), keys, sk)
del NMS, tok6
t0 = time.time()
q = np.arange(NT + a, NT + b)
H = np.zeros((len(q), 1)); dm = np.zeros(len(q), np.int64)
for c0 in range(0, len(q), 8000):
    knn(q[c0:c0 + 8000], keys, sk, valid, stream, np.array([32]), np.array([128.0]), H[c0:c0 + 8000], dm[c0:c0 + 8000])
    print(f"  knn {c0 + 8000}/{len(q)} {(time.time()-t0)/60:.1f} min", flush=True)
T["H"] = H[:, 0]

# ---- 3. score ----
X = np.stack([T[k] for k in EX + ["H"]], 1) + 1e-12
l_kn5 = float(-np.log(T["pk"]).mean())
l_ex = float(-np.log(X[:, :-1] @ w_ex).mean()); l_h = float(-np.log(X @ w_h).mean())
res = dict(args=vars(args), split="test", tokens=int(len(pos)), kn5=round(l_kn5, 4), strong_exact=round(l_ex, 4),
           strong_exact_plus_H=round(l_h, 4), gain_H=round(l_ex - l_h, 4), pass_M0=bool(l_ex - l_h >= 0.05),
           knn_min=round((time.time() - t0) / 60, 1), total_min=round((time.time() - t_all) / 60, 1),
           w_exact=w_ex.round(4).tolist(), w_exact_H=w_h.round(4).tolist())
print(json.dumps(res, indent=1))
json.dump(res, open(f"/mnt/data/kham/logs/kham_{args.tag}.json", "w"), indent=1)
