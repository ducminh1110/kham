"""Step B diagnosis for M0: is the HDC fallback limited by the LSH index or by the representation itself?

Loads a saved X1b store (keys, symbols, counts per level), takes a sample of scored dev positions and finds the
EXACT top-8 nearest tiles by brute force (no LSH). Evidence is computed as in X1b (confidence set to 1/2 because
right/wrong counts were not saved), mixed with KN5 with λ per (back-off order, evidence bin) fitted on one half of
the sample, scored on the other half.

  python kham/oracle.py --store /mnt/data/kham/store_py_s1 --seed 1
"""
import argparse, json, os, sys
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import D, W, TOP, codebook, tiebreak, add_perm_into, pack_majority, pc
from kn import KN

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--n", type=int, default=6000, help="sampled positions (half fit, half scored)")
ap.add_argument("--reach", type=float, default=2500)
args = ap.parse_args()
WIN = np.array([4, 12, 48], np.int64)

P = "/mnt/data/kham/data/pystd/"
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
half = len(ev) // 2
packed, bits = codebook(8192, seed=args.seed)
tb = tiebreak(args.seed)
kn = KN(tr, 5)


@nb.njit
def key_at(tokens, t, lv, bits, tb, out):
    acc = np.zeros(D, np.int32)
    if lv == 2:
        for i in range(t - 48, t):
            add_perm_into(acc, bits, tokens[i], 0, 1)
    else:
        w = WIN[lv]
        for i in range(w):
            add_perm_into(acc, bits, tokens[t - 1 - i], i, w - i)
    pack_majority(acc, tb, out)


@nb.njit(parallel=True)
def brute(qkeys, keys, m, out_id, out_d):
    for q in nb.prange(qkeys.shape[0]):
        for j in range(m):
            out_id[q, j] = -1; out_d[q, j] = 1 << 30
        for i in range(keys.shape[0]):
            d = 0
            for w in range(W):
                d += pc(qkeys[q, w] ^ keys[i, w])
            if d < out_d[q, m - 1]:
                k = m - 1
                while k > 0 and out_d[q, k - 1] > d:
                    out_d[q, k] = out_d[q, k - 1]; out_id[q, k] = out_id[q, k - 1]; k -= 1
                out_d[q, k] = d; out_id[q, k] = i


rng = np.random.default_rng(7)
# sample from the fit slice (second half of dev) and from the scored slice (first half), like X1b
fitp = np.sort(rng.choice(np.arange(half + 48, len(ev)), args.n // 2, replace=False))
scop = np.sort(rng.choice(np.arange(48, half), args.n // 2, replace=False))
res = {}
for name, P_ in (("fit", fitp), ("score", scop)):
    pk, back = kn.prob(ev, P_)
    num = np.zeros(len(P_)); den = np.zeros(len(P_)); dmin = np.zeros((len(P_), 3))
    for lv in range(3):
        keys = np.load(os.path.join(args.store, f"keys_T{lv+2}.npy"))
        sym = np.load(os.path.join(args.store, f"sym_T{lv+2}.npy"))
        cnt = np.load(os.path.join(args.store, f"cnt_T{lv+2}.npy"))
        q = np.zeros((len(P_), W), np.uint64)
        for i, t in enumerate(P_):
            key_at(ev, t, lv, bits, tb, q[i])
        ids = np.zeros((len(P_), 8), np.int64); ds = np.zeros((len(P_), 8), np.int64)
        brute(q, keys, 8, ids, ds)
        dmin[:, lv] = ds[:, 0]
        for i, t in enumerate(P_):
            for h in range(8):
                j = ids[i, h]
                if j < 0 or ds[i, h] >= args.reach:
                    continue
                r = (1 - ds[i, h] / args.reach) ** 2 * 0.5
                tot = cnt[j].sum()
                c = cnt[j][sym[j] == ev[t]].sum()
                if tot > 0:
                    num[i] += r * c / tot; den[i] += r
    res[name] = dict(pk=pk, back=back, num=num, den=den, dmin=dmin)

EDGES = np.array([1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0]); GRID = np.linspace(0, 0.95, 20)
def bk(S):
    return np.minimum(S["back"], 5) * 10 + np.where(S["den"] > 0, np.digitize(S["den"], EDGES) + 1, 0)
def ph(S):
    return np.where(S["den"] > 0, S["num"] / np.maximum(S["den"], 1e-12), 0)
def fit(S, allowed):
    lam, b, p = {}, bk(S), ph(S)
    for k in np.unique(b):
        if k % 10 == 0 or k // 10 not in allowed:
            continue
        s_ = b == k
        lam[int(k)] = float(GRID[int(np.argmin([-np.log((1 - l) * S["pk"][s_] + l * p[s_]).sum() for l in GRID]))])
    return lam
def mix(S, lam):
    l = np.array([lam.get(int(k), 0.0) for k in bk(S)])
    return (1 - l) * S["pk"] + l * ph(S)

S = res["score"]; low = S["back"] <= 2
out = dict(store=args.store, sampled_scored=int(len(S["pk"])), backoff_le2_share=round(float(low.mean()), 4),
           exact_nn_hit_rate=[round(float(x), 3) for x in (S["dmin"] < 2000).mean(0)],
           median_nn_distance=[int(x) for x in np.median(S["dmin"], 0)],
           kn5=round(float(-np.log(S["pk"]).mean()), 4))
for tag, allowed in (("gated_le2", {1, 2}), ("everywhere", {1, 2, 3, 4, 5})):
    p = mix(S, fit(res["fit"], allowed))
    out[f"kn5_hdc_{tag}"] = round(float(-np.log(p).mean()), 4)
    out[f"gain_{tag}"] = round(out["kn5"] - out[f"kn5_hdc_{tag}"], 4)
    out[f"gain_{tag}_on_backoff_positions"] = round(float(-np.log(S["pk"][low]).mean() + np.log(p[low]).mean()), 4)
print(json.dumps(out, indent=1))
json.dump(out, open(f"/mnt/data/kham/logs/oracle_{os.path.basename(args.store)}.json", "w"), indent=1)
