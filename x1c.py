"""M0 attempt 2 (D-003 option B): the HDC memory keeps writing while it reads the evaluation files.

Starts from a store saved by x1b.py (trained on the train split), rebuilds its LSH index, then runs the wake phase
over the dev scored half in order, recording each level's evidence for the true token before writing it, then over
the fit half. Compared with KN5, KN5 + exact per-file cache (unigram + bigram) and KN5 + cache + HDC.
Strict rule (DECISIONS D-003): HDC counts only if KN5+cache+HDC is ≥ 0.05 nats below KN5+cache.
"""
import argparse, itertools, json, os, sys, time
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import D, W, TOP, codebook, tiebreak
from hdc import L, SK, insert2, wake_levels_out
from kn import KN

ap = argparse.ArgumentParser()
ap.add_argument("--store", default="/mnt/data/kham/store_py_s1")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--extra", type=int, default=500_000, help="room for new tiles per level")
ap.add_argument("--tag", default="x1c_py_s1")
args = ap.parse_args()

P = "/mnt/data/kham/data/pystd/"
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
half = len(ev) // 2
SCORE, FIT = (48, half), (half + 48, len(ev))

# ---- rebuild the store from disk ----
t0 = time.time()
lv_keys = [np.load(f"{args.store}/keys_T{lv+2}.npy") for lv in range(L)]
lv_sym = [np.load(f"{args.store}/sym_T{lv+2}.npy") for lv in range(L)]
lv_cnt = [np.load(f"{args.store}/cnt_T{lv+2}.npy") for lv in range(L)]
caps = np.array([len(k) + args.extra for k in lv_keys], np.int64)
lo = np.concatenate([[0], np.cumsum(caps)[:-1]]).astype(np.int64); hi = lo + caps
C, T, BITS = int(caps.sum()), 64, 12
keys = np.zeros((C, W), np.uint64); sk = np.zeros((C, SK), np.uint64); nxt = np.full((T, C), -1, np.int32)
sym = np.full((1, C, TOP), -1, np.int32); cnt = np.zeros((1, C, TOP), np.float32)
right = np.zeros(C, np.int32); wrong = np.zeros(C, np.int32); n = lo.copy()
rng = np.random.default_rng(99 + args.seed)   # same LSH bit positions as x1b for this seed
pos = np.stack([np.stack([rng.choice(D, BITS, replace=False) for _ in range(T)]) for _ in range(L)]).astype(np.int32)
heads = np.full((L, T, 1 << BITS), -1, np.int32)
for lv in range(L):
    for j in range(len(lv_keys[lv])):
        i = insert2(keys, sk, heads, nxt, pos, n, lv, lv_keys[lv][j], hi)
        sym[0, i] = lv_sym[lv][j]; cnt[0, i] = lv_cnt[lv][j]
print(f"store rebuilt: {(n - lo).tolist()} tiles in {time.time()-t0:.0f}s", flush=True)
packed, bits = codebook(8192, seed=args.seed); tb = tiebreak(args.seed)
params = np.array([24, 2000, 2500, 32])


def online(a, b):
    num = np.zeros((b - a, L)); den = np.zeros((b - a, L)); st = np.zeros((L, 2))
    for c in range(a, b, 20_000):
        e = min(c + 20_000, b)
        wake_levels_out(ev, c, e, bits, tb, keys, sk, sym, cnt, right, wrong, n, hi, heads, nxt, pos, params, st,
                        num[c - a:e - a], den[c - a:e - a])
    return num.sum(1), den.sum(1), st


t0 = time.time()
sc_num, sc_den, st1 = online(*SCORE)   # scored half first, so it never benefits from the fit half
fi_num, fi_den, st2 = online(*FIT)
online_min = (time.time() - t0) / 60
kn = KN(tr, 5)


def cache(lo_, hi_, window=2000):
    pu = np.zeros(hi_ - lo_); pb = np.zeros(hi_ - lo_); hu = np.zeros(hi_ - lo_, bool); hb = np.zeros(hi_ - lo_, bool)
    s = lo_
    while s > 0 and ev[s - 1] != 0:
        s -= 1
    uni = Counter(); bi = defaultdict(Counter); hist = []
    for t in range(s, hi_):
        if ev[t] == 0:
            uni.clear(); bi.clear(); hist = []
        if t >= lo_ and hist:
            i = t - lo_
            pu[i] = uni[ev[t]] / len(hist); hu[i] = True
            c = bi[ev[t - 1]]; tot = sum(c.values())
            if tot:
                pb[i] = c[ev[t]] / tot; hb[i] = True
        if ev[t] != 0:
            uni[ev[t]] += 1
            if hist:
                bi[ev[t - 1]][ev[t]] += 1
            hist.append(ev[t])
            if len(hist) > window:
                uni[hist.pop(0)] -= 1
    return pu, pb, hu, hb


def dyn_cache(a, b, pk, per_file, order=4):
    """Exact dynamic n-gram over the stream read so far (orders 1..order), Witten-Bell recursion whose base
    distribution is the static KN5. per_file=True resets the counts at each <|doc|>. Reads ev[a:b] in order;
    the start of the run is the beginning of the dev stream (or of the current file), never anything after t."""
    start = 0
    if per_file:
        start = a
        while start > 0 and ev[start - 1] != 0:
            start -= 1
    cnt = [defaultdict(Counter) for _ in range(order + 1)]   # cnt[k][context of length k-1][w]
    out = np.zeros(b - a)
    def ctx(t, k):
        return tuple(ev[t - k + 1:t]) if k > 1 else ()
    for t in range(start, b):
        if per_file and ev[t] == 0:
            cnt = [defaultdict(Counter) for _ in range(order + 1)]
        if t >= a:
            p = pk[t - a]
            for k in range(1, order + 1):
                c = cnt[k].get(ctx(t, k))
                if c:
                    tot = sum(c.values()); T_ = len(c)
                    p = (c[ev[t]] + T_ * p) / (tot + T_)
            out[t - a] = p
        if ev[t] != 0:
            for k in range(1, order + 1):
                if t - k + 1 >= start:
                    cnt[k][ctx(t, k)][ev[t]] += 1
    return out


def pack(a, b, num, den):
    pk, _ = kn.prob(ev, np.arange(a, b))
    pu, pb, hu, hb = cache(a, b)
    ph = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return dict(pk=pk, pu=pu, pb=pb, hu=hu, hb=hb, ph=ph, hh=den > 0,
                pd_file=dyn_cache(a, b, pk, True), pd_all=dyn_cache(a, b, pk, False))


S, F = pack(*SCORE, sc_num, sc_den), pack(*FIT, fi_num, fi_den)


def nll(X, a, b, h):
    wa = np.where(X["hu"], a, 0.0); wb = np.where(X["hb"], b, 0.0); wh = np.where(X["hh"], h, 0.0)
    return float(-np.log((1 - wa - wb - wh) * X["pk"] + wa * X["pu"] + wb * X["pb"] + wh * X["ph"]).mean())


G = np.round(np.linspace(0, 0.6, 13), 3)
def best(cands):
    return min(((nll(F, *c), c) for c in cands if sum(c) < 0.95))[1]
cfg = {"kn5": (0, 0, 0),
       "kn5_hdc": best([(0, 0, h) for h in G]),
       "kn5_cache": best([(a, b, 0) for a, b in itertools.product(G, G)]),
       "kn5_cache_hdc": best(list(itertools.product(G, G, G)))}
np.savez_compressed(f"/mnt/data/kham/logs/{args.tag}_probs.npz", **{f"S_{k}": v for k, v in S.items()}, **{f"F_{k}": v for k, v in F.items()})


def nll2(X, dyn, w, h, g):
    """(1-w-h-g) KN5 + w dynamic cache + h HDC + g bigram file cache."""
    wh = np.where(X["hh"], h, 0.0); wg = np.where(X["hb"], g, 0.0)
    return float(-np.log((1 - w - wh - wg) * X["pk"] + w * X[dyn] + wh * X["ph"] + wg * X["pb"]).mean())


G2 = np.round(np.linspace(0, 0.9, 19), 3)
strong = {}
for dyn in ("pd_file", "pd_all"):
    base = min(((nll2(F, dyn, w, 0, g), (w, 0.0, g)) for w in G2 for g in G[:7] if w + g < 0.95))
    full = min(((nll2(F, dyn, w, h, g), (w, h, g)) for w in G2 for h in G[:9] for g in G[:7] if w + h + g < 0.95))
    strong[dyn] = dict(base_fit=base[0], base=round(nll2(S, dyn, *base[1]), 4), base_w=list(map(float, base[1])),
                       with_hdc=round(nll2(S, dyn, *full[1]), 4), with_hdc_w=list(map(float, full[1])))
best_dyn = min(strong, key=lambda k: strong[k]["base_fit"])   # chosen on the fit half

res = dict(args=vars(args), strong_cache=strong, strong_cache_choice=best_dyn, online_min=round(online_min, 2), new_tiles_scored_half=st1[:, 0].astype(int).tolist(),
           hdc_evidence_share=round(float(S["hh"].mean()), 3),
           **{k: round(nll(S, *v), 4) for k, v in cfg.items()}, weights={k: list(map(float, v)) for k, v in cfg.items()})
res["gain_hdc_vs_kn5"] = round(res["kn5"] - res["kn5_hdc"], 4)
res["gain_hdc_vs_kn5_cache"] = round(res["kn5_cache"] - res["kn5_cache_hdc"], 4)
res["gain_hdc_vs_strong_cache"] = round(strong[best_dyn]["base"] - strong[best_dyn]["with_hdc"], 4)
res["pass_strict"] = bool(res["gain_hdc_vs_kn5_cache"] >= 0.05 and res["gain_hdc_vs_kn5"] >= 0.05)
res["pass_vs_strong_cache"] = bool(res["gain_hdc_vs_strong_cache"] >= 0.05)
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(f"/mnt/data/kham/logs/kham_{args.tag}.json", "w"), indent=1)
