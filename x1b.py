"""X1b (design v0.2): does an HDC fallback add anything on top of exact counting?

  (a) interpolated modified Kneser-Ney 5-gram on the first --tokens of data/train.bin
  (b) the same KN + an HDC memory on the same tokens, mixed in only where KN backs off to order <= 2
  (b') diagnostic only: the same mixture allowed everywhere

HDC levels (keys = weighted majority bundles, nearer token = more votes; v0.1's XOR keys are gone):
  T2: last 4 tokens, votes 4,3,2,1, position by rotation ρ^i
  T3: last 12 tokens, votes 12..1, position by rotation
  T4: bag of the last 48 tokens, one vote each, no position
Index: 64 tables × 12 bits, θ_near = 2000 bits. Hebbian count into the nearest tile when it is within θ_near,
a new tile only when no tile is near and the level's own prediction missed by > 6 bits (surprise gate).
Keys and LSH chains live in memory-mapped files on --store (the 80 GB disk).

Mixture p = (1-λ) p_KN + λ p_HDC, one λ per (KN backoff order, HDC evidence bin), fitted on a dev slice of
val.bin (tokens 100k-200k). The score is on tokens 0-100k, same positions as X1. Gate: (b) at least 0.05 nats
below (a), or the HDC representation is dropped.
"""
import argparse, json, math, os, sys, time
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import D, W, TOP, codebook, tiebreak, add_perm_into, pack_majority, insert, nearest, add_count, hamming
from kn import KN

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=float, default=2.44e6)
ap.add_argument("--cap", type=int, default=1_000_000)
ap.add_argument("--tables", type=int, default=64)
ap.add_argument("--bits", type=int, default=12)
ap.add_argument("--per-table", type=int, default=24)
ap.add_argument("--theta", type=float, default=2000)
ap.add_argument("--reach", type=float, default=2500, help="tiles farther than this give no evidence")
ap.add_argument("--store", default="/mnt/data/kham/store")
ap.add_argument("--tag", default="x1b")
args = ap.parse_args()

L = 3
WIN = np.array([4, 12, 48], np.int64)
V = 8192


@nb.njit
def hdc_pass(tokens, a, b, learn, bits, tb, keys, sym, cnt, right, wrong, n, cap, heads, nxt, pos, stamp, qid,
             params, out_num, out_den, out_d, stats):
    """Positions t in [a, b). Fills out_num/out_den[t-a, lvl] (evidence for the true token / total evidence)
    and out_d (distance of the nearest tile). learn=1 also writes. stats: [new tiles, hebbian adds]."""
    m = 8
    per_table = int(params[0]); theta = params[1]; reach = params[2]
    acc = np.zeros(D, np.int32)
    bag = np.zeros(D, np.int32)
    key = np.zeros(W, np.uint64)
    ids = np.zeros(m, np.int64)
    ds = np.zeros(m, np.int64)
    for i in range(a - 48, a):
        add_perm_into(bag, bits, tokens[i], 0, 1)
    for t in range(a, b):
        s = tokens[t]
        for lv in range(L):
            if lv == 2:
                pack_majority(bag, tb, key)
            else:
                for j in range(D):
                    acc[j] = 0
                w = WIN[lv]
                for i in range(w):
                    add_perm_into(acc, bits, tokens[t - 1 - i], i, w - i)
                pack_majority(acc, tb, key)
            nearest(keys, heads, nxt, pos, stamp, qid, lv, key, m, per_table, 0, ids, ds)
            num = 0.0; den = 0.0
            for h in range(m):
                i = ids[h]
                if i < 0 or ds[h] >= reach:
                    continue
                r = 1.0 - ds[h] / reach
                r = r * r * (right[lv, i] + 1.0) / (right[lv, i] + wrong[lv, i] + 2.0)
                tot = 0.0; c = 0.0
                for k in range(TOP):
                    tot += cnt[lv, i, k]
                    if sym[lv, i, k] == s:
                        c = cnt[lv, i, k]
                if tot > 0:
                    num += r * c / tot
                    den += r
            out_num[t - a, lv] = num
            out_den[t - a, lv] = den
            out_d[t - a, lv] = ds[0]
            if learn:
                best = ids[0]
                if best >= 0:
                    top = 0
                    for k in range(1, TOP):
                        if cnt[lv, best, k] > cnt[lv, best, top]:
                            top = k
                    if sym[lv, best, top] == s:
                        right[lv, best] += 1
                    else:
                        wrong[lv, best] += 1
                if best >= 0 and ds[0] < theta:
                    add_count(sym, cnt, lv, best, s, 1.0 - ds[0] / D)
                    stats[1] += 1
                else:
                    p = num / den if den > 0 else 0.0
                    if p < 2.0 ** -6:
                        i = insert(keys, heads, nxt, pos, n, lv, key, cap)
                        if i >= 0:
                            sym[lv, i, 0] = s; cnt[lv, i, 0] = 1.0
                            stats[0] += 1
        add_perm_into(bag, bits, tokens[t], 0, 1)
        add_perm_into(bag, bits, tokens[t - 48], 0, -1)


def mm(name, shape, dtype, fill):
    path = os.path.join(args.store, name)
    a = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    a[...] = fill
    return np.asarray(a)


os.makedirs(args.store, exist_ok=True)
cap, T = args.cap, args.tables
keys = mm("keys.npy", (L, cap, W), np.uint64, 0)
nxt = mm("nxt.npy", (L, T, cap), np.int32, -1)
sym = np.full((L, cap, TOP), -1, np.int32)
cnt = np.zeros((L, cap, TOP), np.float32)
right = np.zeros((L, cap), np.int32)
wrong = np.zeros((L, cap), np.int32)
stamp = np.zeros((L, cap), np.int64)
n = np.zeros(L, np.int64)
rng = np.random.default_rng(99)
pos = np.stack([np.stack([rng.choice(D, args.bits, replace=False) for _ in range(T)]) for _ in range(L)]).astype(np.int32)
heads = np.full((L, T, 1 << args.bits), -1, np.int32)
qid = np.zeros(1, np.int64)
params = np.array([args.per_table, args.theta, args.reach])
packed, bits = codebook(V, seed=1)
tb = tiebreak(1)

tr = np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64)[: int(args.tokens)]
va = np.fromfile("data/val.bin", dtype=np.uint16).astype(np.int64)
vam = np.fromfile("data/val.mask", dtype=np.uint8)


def run(tokens, a, b, learn):
    N = b - a
    num = np.zeros((N, L)); den = np.zeros((N, L)); dist = np.zeros((N, L), np.int64); st = np.zeros(2)
    hdc_pass(tokens, a, b, learn, bits, tb, keys, sym, cnt, right, wrong, n, cap, heads, nxt, pos, stamp, qid,
             params, num, den, dist, st)
    return num, den, dist, st


# ---- train the HDC memory (one pass, wake) ----
t0 = time.time()
run(tr, 48, 1048, 1)  # compile
new = heb = 0
chunk = 100_000
for a in range(1048, len(tr), chunk):
    b = min(a + chunk, len(tr))
    _, _, _, st = run(tr, a, b, 1)
    new += st[0]; heb += st[1]
    el = time.time() - t0
    print(f"wake {b/1e6:.2f}M tok  {el/60:.1f} min  {el/(b-48)*1e6:.0f} µs/tok  tiles {list(n)}  new {int(new)}  hebbian {int(heb)}", flush=True)
wake_min = (time.time() - t0) / 60

# ---- KN on the same tokens ----
t0 = time.time()
kn = KN(tr, 5)
kn_sec = time.time() - t0


def score_slice(a, b):
    num, den, dist, _ = run(va, a, b, 0)
    p = np.array([t for t in range(a, b) if vam[t]])
    pk, back = kn.prob(va, p)
    i = p - a
    return dict(pk=pk, back=back, num=num[i].sum(1), den=den[i].sum(1), hit=(dist[i] < args.theta).mean(0))


t0 = time.time()
dev = score_slice(100_048, 200_000)
test = score_slice(48, 100_000)
eval_min = (time.time() - t0) / 60

EDGES = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0])
GRID = np.linspace(0, 0.95, 20)


def buckets(S):
    g = np.minimum(S["back"], 5)  # KN order reached: 1..5
    e = np.where(S["den"] > 0, np.digitize(S["den"], EDGES) + 1, 0)
    return g * 10 + e


def fit(S, allowed):
    """λ per bucket, chosen on dev; buckets with no HDC evidence or not allowed keep λ = 0."""
    lam = {}
    bk = buckets(S)
    phd = np.where(S["den"] > 0, S["num"] / np.maximum(S["den"], 1e-12), 0)
    for k in np.unique(bk):
        if k % 10 == 0 or (k // 10) not in allowed:
            continue
        sel = bk == k
        nll = [-np.log((1 - l) * S["pk"][sel] + l * phd[sel]).sum() for l in GRID]
        lam[int(k)] = float(GRID[int(np.argmin(nll))])
    return lam


def apply(S, lam):
    bk = buckets(S)
    l = np.array([lam.get(int(k), 0.0) for k in bk])
    phd = np.where(S["den"] > 0, S["num"] / np.maximum(S["den"], 1e-12), 0)
    return float(-np.log((1 - l) * S["pk"] + l * phd).mean())


lam_b = fit(dev, allowed={1, 2})
lam_all = fit(dev, allowed={1, 2, 3, 4, 5})
low = test["back"] <= 2
res = dict(
    args=vars(args), tiles=[int(x) for x in n], wake_min=round(wake_min, 2), kn_sec=round(kn_sec, 1), eval_min=round(eval_min, 2),
    test_positions=int(len(test["pk"])), backoff_le2_share=round(float(low.mean()), 4),
    hdc_hit_rate_test=[round(float(x), 3) for x in test["hit"]],
    a_kn5=round(float(-np.log(test["pk"]).mean()), 4),
    b_kn5_hdc_backoff=round(apply(test, lam_b), 4),
    b2_kn5_hdc_everywhere=round(apply(test, lam_all), 4),
    a_on_backoff_positions=round(float(-np.log(test["pk"][low]).mean()), 4),
    b_on_backoff_positions=round(float(-np.log(np.exp(-0) * 1) if False else 0), 4),
    lambdas_b=lam_b, lambdas_all=lam_all,
)
# loss of (b) restricted to the back-off positions, to see the local effect
bk = buckets(test)
l = np.array([lam_b.get(int(k), 0.0) for k in bk])
phd = np.where(test["den"] > 0, test["num"] / np.maximum(test["den"], 1e-12), 0)
pb = (1 - l) * test["pk"] + l * phd
res["b_on_backoff_positions"] = round(float(-np.log(pb[low]).mean()), 4)
res["gain_b_vs_a"] = round(res["a_kn5"] - res["b_kn5_hdc_backoff"], 4)
res["verdict"] = "keep HDC" if res["gain_b_vs_a"] >= 0.05 else "drop the HDC representation"
print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
json.dump(res, open(f"/mnt/data/kham/logs/kham_{args.tag}.json", "w"), indent=1, ensure_ascii=False)
