"""M1 evaluation on dev (or test with --split test, logged in TEST_LOG.md): bits per byte per domain.

Models (all exact counting, R0; mixture weights by EM per bin, R1-free: EM is closed-form counting):
  KN-k          static interpolated modified Kneser-Ney, k = 4, 5, 6
  KN+inf        best KN interpolated with the ∞-gram estimate c(ctx+w)/c(ctx) of the longest matching context
                (bins: ∞-gram match length × KN back-off order). With KN-k: the "best n-gram / ∞-gram" baseline.
  KHAM-v0.3     KN + ∞-gram + per-document dynamic cache + whole-stream dynamic cache (learning while reading),
                same bins.
Weights are fitted on one half of the documents and scored on the other, both ways (2-fold), so every token is
scored by weights that never saw it. bpb = Σ nats / ln 2 / Σ bytes, bytes = UTF-8 bytes of the scored tokens.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1lib import KN2, InfGram, dyn_cache

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--orders", default="4,5,6")
ap.add_argument("--tag", default="m1_dev")
args = ap.parse_args()
P = "/mnt/data/kham/data/m1/"
meta = json.load(open(P + "meta.json"))
DOMS = meta["domain_order"]
DOMS = [d for d in DOMS if meta["eval"].get(f"{d}_{args.split}", {}).get("tokens", 0) > 0]
t_all = time.time()
train = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
tokj = json.load(open(P + "tok.json"))
V = len(tokj["model"]["vocab"])           # 16,384 (<|doc|> is id 0 inside the vocab)
tokbytes = np.zeros(V, np.int64)
for s, i in tokj["model"]["vocab"].items():
    tokbytes[i] = len(s)                  # byte-level alphabet: one character per byte
tokbytes[0] = 0                           # <|doc|>
ev = {d: np.fromfile(P + f"{d}_{args.split}.bin", dtype=np.uint16).astype(np.int64) for d in DOMS}
pos = {d: np.nonzero((ev[d] != 0) & (np.arange(len(ev[d])) >= 1))[0] for d in DOMS}
docid = {d: np.cumsum(ev[d] == 0)[pos[d]] for d in DOMS}
nbytes = {d: tokbytes[ev[d][pos[d]]] for d in DOMS}
for d in DOMS:   # sanity: bytes of scored tokens == UTF-8 bytes of the documents
    assert int(nbytes[d].sum()) == meta["eval"][f"{d}_{args.split}"]["bytes"], (d, int(nbytes[d].sum()))
res = dict(args=vars(args), train_tokens=int(len(train)), domains={}, timing={}, size_bytes={})
# C0 (research/compact-files.md): bytes per block, as held in RAM now; lzma size of the training tokens is the
# floor-ish reference for a compressed ∞-gram text store
import lzma
res["size_bytes"]["train_tokens_uint16"] = int(len(train) * 2)
res["size_bytes"]["train_tokens_xz"] = len(lzma.compress(train.astype(np.uint16).tobytes(), preset=6))

# ---- KN for several orders ----
pk = {}; back = {}
orders = [int(x) for x in args.orders.split(",")]
for k in orders:
    t0 = time.time()
    kn = KN2(train, k, V=V)
    res["timing"][f"kn{k}_build_s"] = round(time.time() - t0)
    res["size_bytes"][f"kn{k}_tables"] = int(sum(a.nbytes for lv in kn.lv for a in lv.values() if hasattr(a, "nbytes")))
    res["size_bytes"][f"kn{k}_entries"] = int(sum(len(lv["g"]) + len(lv["ctx"]) for lv in kn.lv))
    for d in DOMS:
        p, b = kn.prob(ev[d], pos[d])
        pk[(d, k)] = p; back[(d, k)] = b
    del kn
    print(f"KN{k} built {res['timing'][f'kn{k}_build_s']}s", flush=True)

# ---- ∞-gram ----
t0 = time.time()
ig = InfGram(train)
res["timing"]["sa_build_s"] = round(time.time() - t0)
res["size_bytes"]["infgram_text_plus_sa"] = int(ig.R.nbytes + ig.sa.nbytes)
inf = {}
for d in DOMS:
    n, tot, c = ig.query(ev[d], pos[d], max_n=64, scan_cap=200_000)
    inf[d] = (n, tot, c)
del ig
print(f"∞-gram built {res['timing']['sa_build_s']}s", flush=True)
res["timing"]["train_total_s"] = sum(v for k, v in res["timing"].items() if k.endswith("build_s"))


def bits(nats, d):
    return float(nats.sum() / np.log(2) / nbytes[d].sum())


def em(Pm, iters=150):
    w = np.full(Pm.shape[1], 1.0 / Pm.shape[1])
    for _ in range(iters):
        r = Pm * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
    return w


def binned_mix(Pm, bins, fold):
    """EM weights per bin on one fold, applied to the other; returns per-token nats."""
    out = np.zeros(len(Pm))
    nb_ = bins.max() + 1
    for f in (0, 1):
        fit, sco = fold != f, fold == f
        wg = em(Pm[fit])                                   # pooled weights as the fallback for thin bins
        for b in range(nb_):
            fb = fit & (bins == b); sb = sco & (bins == b)
            if not sb.any():
                continue
            w = em(Pm[fb]) if fb.sum() >= 200 else wg
            out[sb] = -np.log(Pm[sb] @ w)
    return out


EPS = 1e-12
for d in DOMS:
    r = {"bytes": int(nbytes[d].sum()), "tokens": int(len(pos[d]))}
    for k in orders:
        r[f"KN{k}"] = bits(-np.log(pk[(d, k)]), d)
    kbest = min(orders, key=lambda k: r[f"KN{k}"])     # baseline gets the best order chosen on the scored set
    r["KN_best_order"] = kbest
    p = pk[(d, kbest)]; bk = back[(d, kbest)]
    n, tot, c = inf[d]
    pinf = np.where((tot > 0) & (c >= 0), c / np.maximum(tot, 1), p)
    nb = np.digitize(n, [1, 5, 8, 12, 20])                # 0..5
    bins = nb * 8 + np.minimum(bk, 7)
    fold = docid[d] % 2
    r["KN+inf"] = bits(binned_mix(np.stack([p, pinf], 1) + EPS, bins, fold), d)
    t0 = time.time()
    st = ev[d]
    lo = 0; hi = len(st)
    base_full = np.zeros(len(st)); base_full[pos[d]] = p
    pdoc = dyn_cache(st, lo, hi, base_full, True, 4, 17)[pos[d]]
    pall = dyn_cache(st, lo, hi, base_full, False, 4, 22)[pos[d]]
    r["cache_s"] = round(time.time() - t0)
    r["KHAM_v0.3"] = bits(binned_mix(np.stack([p, pinf, pdoc, pall], 1) + EPS, bins, fold), d)
    # without the whole-stream cache (that one adapts across documents, like dynamic evaluation); this is the
    # number to compare with a transformer that reads each window on its own
    r["KHAM_v0.3_doc_only"] = bits(binned_mix(np.stack([p, pinf, pdoc], 1) + EPS, bins, fold), d)
    r["KHAM_v0.3_static_part"] = r["KN+inf"]
    r["best_ngram_infgram"] = min(r[f"KN{kbest}"], r["KN+inf"])
    r["gain_vs_best_ngram"] = round(r["best_ngram_infgram"] - r["KHAM_v0.3"], 4)
    r["inf_match_len_mean"] = round(float(n.mean()), 2)
    for k_ in list(r):
        if isinstance(r[k_], float):
            r[k_] = round(r[k_], 4)
    res["domains"][d] = r
    print(d, json.dumps(r), flush=True)
res["pass_all_domains"] = bool(all(v["gain_vs_best_ngram"] > 0 for v in res["domains"].values()))
res["total_min"] = round((time.time() - t_all) / 60, 1)
json.dump(res, open(f"/mnt/data/kham/logs/{args.tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "domains"}, indent=1))
