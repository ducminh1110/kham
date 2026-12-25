"""X1b (design v0.2): does an HDC fallback add anything on top of exact counting?

  (a)  interpolated modified Kneser-Ney 5-gram on the first --tokens of the train split
  (b)  the same KN + an HDC memory trained on the same tokens, mixed in only where KN backs off to order <= 2
  (b') diagnostic only: the same mixture allowed at every position

HDC levels (keys = weighted majority bundles, nearer token = more votes; v0.1's XOR keys are gone):
  T2: last 4 tokens, votes 4,3,2,1, position by rotation ρ^i
  T3: last 12 tokens, votes 12..1, position by rotation
  T4: bag of the last 48 tokens, one vote each, no position
Index: 64 tables × 12 bits. Each candidate is first compared on a 1024-bit sketch kept in RAM (the design's hot
tier); the best --shortlist get the full 8192-bit distance from the key file on disk (warm tier, mmap).
Writes: Hebbian count into the nearest tile when it is within θ_near = 2000 bits; a new tile only when no tile is
near and the level's own prediction gave the true token < 2^-6 (surprise gate, kept only for tile creation).

Mixture p = (1-λ) p_KN + λ p_HDC, one λ per (KN back-off order, HDC evidence bin), fitted on one dev slice,
scored on another dev slice. The real test split is never read here. Gate: (b) ≥ 0.05 nats below (a).
"""
import argparse, json, os, sys, time
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import D, W, TOP, codebook, tiebreak, add_perm_into, pack_majority, lsh_bucket, add_count, hamming, pc
from kn import KN

ap = argparse.ArgumentParser()
ap.add_argument("--data", choices=["vi", "pystd", "toy"], default="vi")
ap.add_argument("--tokens", type=float, default=2.44e6)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--caps", default="300000,1200000,100000", help="tiles per level T2,T3,T4")
ap.add_argument("--tables", type=int, default=64)
ap.add_argument("--bits", type=int, default=12)
ap.add_argument("--per-table", type=int, default=24)
ap.add_argument("--shortlist", type=int, default=32)
ap.add_argument("--theta", type=float, default=2000)
ap.add_argument("--reach", type=float, default=2500, help="tiles farther than this give no evidence")
ap.add_argument("--store", default="/mnt/data/kham/store")
ap.add_argument("--tag", default="x1b")
args = ap.parse_args()

L = 3
WIN = np.array([4, 12, 48], np.int64)
V = 8192
SK = 16  # sketch = first 16 words (1024 bits) of each key


@nb.njit
def encode(tokens, t, lv, bits, tb, acc, bag, key):
    if lv == 2:
        pack_majority(bag, tb, key)
        return
    for j in range(D):
        acc[j] = 0
    w = WIN[lv]
    for i in range(w):
        add_perm_into(acc, bits, tokens[t - 1 - i], i, w - i)
    pack_majority(acc, tb, key)


@nb.njit
def lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist):
    # keys (C, W), sk (C, SK), nxt (T, C): one flat store, each level owns a fixed index range
    """Top-m by full distance among the `short` best candidates by sketch distance."""
    m = ids.shape[0]
    for j in range(short):
        cid[j] = -1; cdist[j] = 1 << 30
    nbm = heads.shape[2] - 1
    for t in range(heads.shape[1]):
        b = lsh_bucket(key, pos, lv, t, nbm)
        i = heads[lv, t, b]
        seen = 0
        while i >= 0 and seen < per_table:
            seen += 1
            d = 0
            for w in range(SK):
                d += pc(key[w] ^ sk[i, w])
            if d < cdist[short - 1]:
                dup = False
                for j in range(short):
                    if cid[j] == i:
                        dup = True
                        break
                if not dup:
                    k = short - 1
                    while k > 0 and cdist[k - 1] > d:
                        cdist[k] = cdist[k - 1]; cid[k] = cid[k - 1]; k -= 1
                    cdist[k] = d; cid[k] = i
            i = nxt[t, i]
    for j in range(m):
        ids[j] = -1; ds[j] = 1 << 30
    for j in range(short):
        i = cid[j]
        if i < 0:
            break
        d = hamming(key, keys[i])
        if d < ds[m - 1]:
            k = m - 1
            while k > 0 and ds[k - 1] > d:
                ds[k] = ds[k - 1]; ids[k] = ids[k - 1]; k -= 1
            ds[k] = d; ids[k] = i


@nb.njit
def evidence(sym, cnt, right, wrong, lv, ids, ds, s, reach):
    num = 0.0; den = 0.0
    for h in range(ids.shape[0]):
        i = ids[h]
        if i < 0 or ds[h] >= reach:
            continue
        r = 1.0 - ds[h] / reach
        r = r * r * (right[i] + 1.0) / (right[i] + wrong[i] + 2.0)
        tot = 0.0; c = 0.0
        for k in range(TOP):
            tot += cnt[0, i, k]
            if sym[0, i, k] == s:
                c = cnt[0, i, k]
        if tot > 0:
            num += r * c / tot
            den += r
    return num, den


@nb.njit
def insert2(keys, sk, heads, nxt, pos, n, lv, key, hi):
    i = n[lv]
    if i >= hi[lv]:
        return -1
    keys[i, :] = key
    sk[i, :] = key[:SK]
    nbm = heads.shape[2] - 1
    for t in range(heads.shape[1]):
        b = lsh_bucket(key, pos, lv, t, nbm)
        nxt[t, i] = heads[lv, t, b]
        heads[lv, t, b] = i
    n[lv] = i + 1
    return i


@nb.njit(parallel=True)
def wake_levels(tokens, a, b, bits, tb, keys, sk, sym, cnt, right, wrong, n, hi, heads, nxt, pos, params, stats):
    """Wake phase over tokens[a:b]. The levels have separate stores, so each level runs on its own core."""
    per_table = int(params[0]); theta = params[1]; reach = params[2]; short = int(params[3])
    for lv in nb.prange(L):
        acc = np.zeros(D, np.int32); bag = np.zeros(D, np.int32); key = np.zeros(W, np.uint64)
        ids = np.zeros(8, np.int64); ds = np.zeros(8, np.int64)
        cid = np.zeros(short, np.int64); cdist = np.zeros(short, np.int64)
        if lv == 2:
            for i in range(a - 48, a):
                add_perm_into(bag, bits, tokens[i], 0, 1)
        for t in range(a, b):
            s = tokens[t]
            encode(tokens, t, lv, bits, tb, acc, bag, key)
            lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist)
            num, den = evidence(sym, cnt, right, wrong, lv, ids, ds, s, reach)
            best = ids[0]
            if best >= 0:
                top = 0
                for k in range(1, TOP):
                    if cnt[0, best, k] > cnt[0, best, top]:
                        top = k
                if sym[0, best, top] == s:
                    right[best] += 1
                else:
                    wrong[best] += 1
            if best >= 0 and ds[0] < theta:
                add_count(sym, cnt, 0, best, s, 1.0 - ds[0] / D)
                stats[lv, 1] += 1
            else:
                p = num / den if den > 0 else 0.0
                if p < 2.0 ** -6:
                    i = insert2(keys, sk, heads, nxt, pos, n, lv, key, hi)
                    if i >= 0:
                        sym[0, i, 0] = s; cnt[0, i, 0] = 1.0
                        stats[lv, 0] += 1
            if lv == 2:
                add_perm_into(bag, bits, tokens[t], 0, 1)
                add_perm_into(bag, bits, tokens[t - 48], 0, -1)


@nb.njit(parallel=True)
def score(tokens, positions, bits, tb, keys, sk, sym, cnt, right, wrong, heads, nxt, pos, params, out_num, out_den, out_d):
    """Frozen evidence at each position for every level; positions spread over the cores."""
    per_table = int(params[0]); reach = params[2]; short = int(params[3])
    N = positions.shape[0]
    CH = 256
    for c in nb.prange((N + CH - 1) // CH):
        acc = np.zeros(D, np.int32); bag = np.zeros(D, np.int32); key = np.zeros(W, np.uint64)
        ids = np.zeros(8, np.int64); ds = np.zeros(8, np.int64)
        cid = np.zeros(short, np.int64); cdist = np.zeros(short, np.int64)
        for q in range(c * CH, min(N, (c + 1) * CH)):
            t = positions[q]
            for j in range(D):
                bag[j] = 0
            for i in range(t - 48, t):
                add_perm_into(bag, bits, tokens[i], 0, 1)
            for lv in range(L):
                encode(tokens, t, lv, bits, tb, acc, bag, key)
                lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist)
                num, den = evidence(sym, cnt, right, wrong, lv, ids, ds, tokens[t], reach)
                out_num[q, lv] = num; out_den[q, lv] = den; out_d[q, lv] = ds[0]


def _mm_unused(name, shape, dtype, fill):
    a = np.lib.format.open_memmap(os.path.join(args.store, name), mode="w+", dtype=dtype, shape=shape)
    a[...] = fill
    return np.asarray(a)


# ---- data ----
if args.data == "vi":
    tr = np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64)[: int(args.tokens)]
    ev = np.fromfile("data/val.bin", dtype=np.uint16).astype(np.int64)
    evm = np.fromfile("data/val.mask", dtype=np.uint8).astype(bool)
    FIT, SCORE = (100_048, 200_000), (48, 100_000)    # dev-A fits λ, dev-B (X1's slice) is scored
elif args.data == "toy":
    # Step A sanity task with a known answer: blocks [a, n, b, y], a/b/n uniform over 64 symbols,
    # n is noise, y = f(a, b) from a fixed random table. Exact counting needs (a, n, b) seen together;
    # a fuzzy key that weights b, n, a can match blocks that share a and b. Only the y positions are scored.
    g = np.random.default_rng(1234)
    f = g.integers(200, 264, (64, 64))
    def blocks(nb, rng):
        a = rng.integers(0, 64, nb); nn = rng.integers(64, 128, nb); b = rng.integers(128, 192, nb)
        out = np.stack([a, nn, b, f[a, b - 128]], 1).reshape(-1)
        msk = np.tile(np.array([0, 0, 0, 1], bool), nb)
        return out.astype(np.int64), msk
    tr, _ = blocks(int(args.tokens) // 4, np.random.default_rng(1))
    ev, evm = blocks(60_000, np.random.default_rng(2))
    FIT, SCORE = (120_000, 240_000), (48, 120_000)
else:
    P = "/mnt/data/kham/data/pystd/"
    tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)[: int(args.tokens)]
    ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
    evm = np.ones(len(ev), bool)
    half = len(ev) // 2
    FIT, SCORE = (half + 48, len(ev)), (48, half)     # dev second half fits λ, first half scored; test unread

# ---- stores: one flat in-RAM store, each level owns a fixed range; saved to --store at the end ----
os.makedirs(args.store, exist_ok=True)
T = args.tables
caps = np.array([int(x) for x in args.caps.split(",")], np.int64)
lo = np.concatenate([[0], np.cumsum(caps)[:-1]]).astype(np.int64)
hi = (lo + caps).astype(np.int64)
C = int(caps.sum())
keys = np.zeros((C, W), np.uint64)
sk = np.zeros((C, SK), np.uint64)
nxt = np.full((T, C), -1, np.int32)
sym = np.full((1, C, TOP), -1, np.int32)
cnt = np.zeros((1, C, TOP), np.float32)
right = np.zeros(C, np.int32)
wrong = np.zeros(C, np.int32)
n = lo.copy()
rng = np.random.default_rng(99 + args.seed)
pos = np.stack([np.stack([rng.choice(D, args.bits, replace=False) for _ in range(T)]) for _ in range(L)]).astype(np.int32)
heads = np.full((L, T, 1 << args.bits), -1, np.int32)
params = np.array([args.per_table, args.theta, args.reach, args.shortlist])
packed, bits = codebook(V, seed=args.seed)
tb = tiebreak(args.seed)

# ---- wake: one pass over the train tokens ----
t0 = time.time()
st = np.zeros((L, 2))
chunk = 200_000
for a in range(48, len(tr), chunk):
    b = min(a + chunk, len(tr))
    wake_levels(tr, a, b, bits, tb, keys, sk, sym, cnt, right, wrong, n, hi, heads, nxt, pos, params, st)
    el = time.time() - t0
    print(f"wake {b/1e6:.2f}M tok  {el/60:.1f} min  {el/(b-48)*1e6:.0f} µs/tok (3 levels in parallel)  tiles {(n - lo).tolist()}  "
          f"new {st[:, 0].astype(int).tolist()}  hebbian {st[:, 1].astype(int).tolist()}", flush=True)
wake_min = (time.time() - t0) / 60

# ---- KN on the same tokens ----
t0 = time.time()
kn = KN(tr, 5)
kn_sec = time.time() - t0


def score_slice(a, b):
    p = np.array([t for t in range(a, b) if evm[t]], np.int64)
    num = np.zeros((len(p), L)); den = np.zeros((len(p), L)); dist = np.zeros((len(p), L), np.int64)
    score(ev, p, bits, tb, keys, sk, sym, cnt, right, wrong, heads, nxt, pos, params, num, den, dist)
    pk, back = kn.prob(ev, p)
    return dict(pk=pk, back=back, num=num.sum(1), den=den.sum(1), hit=(dist < args.theta).mean(0))


t0 = time.time()
fitS = score_slice(*FIT)
scoS = score_slice(*SCORE)
eval_min = (time.time() - t0) / 60

EDGES = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0])
GRID = np.linspace(0, 0.95, 20)


def buckets(S):
    e = np.where(S["den"] > 0, np.digitize(S["den"], EDGES) + 1, 0)
    return np.minimum(S["back"], 5) * 10 + e


def p_hdc(S):
    return np.where(S["den"] > 0, S["num"] / np.maximum(S["den"], 1e-12), 0)


def fit(S, allowed):
    """λ per bucket chosen on the fit slice; buckets without HDC evidence or not allowed keep λ = 0."""
    lam, bk, ph = {}, buckets(S), p_hdc(S)
    for k in np.unique(bk):
        if k % 10 == 0 or (k // 10) not in allowed:
            continue
        sel = bk == k
        nll = [-np.log((1 - l) * S["pk"][sel] + l * ph[sel]).sum() for l in GRID]
        lam[int(k)] = float(GRID[int(np.argmin(nll))])
    return lam


def mix(S, lam):
    l = np.array([lam.get(int(k), 0.0) for k in buckets(S)])
    return (1 - l) * S["pk"] + l * p_hdc(S)


lam_b = fit(fitS, {1, 2})
lam_all = fit(fitS, {1, 2, 3, 4, 5})
low = scoS["back"] <= 2
pb = mix(scoS, lam_b)
res = dict(
    args=vars(args), train_tokens=int(len(tr)), tiles=(n - lo).tolist(), caps=caps.tolist(), level_full=(n >= hi).tolist(), wake_min=round(wake_min, 2), kn_sec=round(kn_sec, 1),
    eval_min=round(eval_min, 2), scored_positions=int(len(pb)), backoff_le2_share=round(float(low.mean()), 4),
    hdc_hit_rate=[round(float(x), 3) for x in scoS["hit"]],
    a_kn5=round(float(-np.log(scoS["pk"]).mean()), 4),
    b_kn5_hdc_backoff=round(float(-np.log(pb).mean()), 4),
    b2_kn5_hdc_everywhere=round(float(-np.log(mix(scoS, lam_all)).mean()), 4),
    a_on_backoff_positions=round(float(-np.log(scoS["pk"][low]).mean()), 4),
    b_on_backoff_positions=round(float(-np.log(pb[low]).mean()), 4),
    lambdas_b=lam_b, lambdas_all=lam_all,
)
res["gain_b_vs_a"] = round(res["a_kn5"] - res["b_kn5_hdc_backoff"], 4)
res["gain_b2_vs_a"] = round(res["a_kn5"] - res["b2_kn5_hdc_everywhere"], 4)
res["verdict"] = "keep HDC" if res["gain_b_vs_a"] >= 0.05 else "drop the HDC representation"
print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
os.makedirs("/mnt/data/kham/logs", exist_ok=True)
json.dump(res, open(f"/mnt/data/kham/logs/kham_{args.tag}.json", "w"), indent=1, ensure_ascii=False)

t0 = time.time()
for lv in range(L):
    np.save(os.path.join(args.store, f"keys_T{lv+2}.npy"), keys[lo[lv]:n[lv]])
    np.save(os.path.join(args.store, f"sym_T{lv+2}.npy"), sym[0, lo[lv]:n[lv]])
    np.save(os.path.join(args.store, f"cnt_T{lv+2}.npy"), cnt[0, lo[lv]:n[lv]])
print(f"store saved to {args.store} in {time.time()-t0:.0f}s", flush=True)
