"""Robustness check for M0 attempt 2 (reads the *_probs.npz written by x1c.py; no retraining).

Baseline = the strongest exact mixture: KN5 + per-file dynamic n-gram + whole-stream dynamic n-gram + bigram
file cache. Then the same + HDC. All weights by grid search on one dev half, loss on the other; both directions
(2-fold), so the answer does not hang on which half was used for fitting.

  python kham/x1c_check.py x1c_py_s1 [x1c_py_s2 ...]
"""
import itertools, json, sys
import numpy as np

G = np.round(np.linspace(0, 0.6, 7), 2)


def load(tag):
    z = np.load(f"/mnt/data/kham/logs/{tag}_probs.npz")
    return {h: {k[2:]: z[k] for k in z.files if k.startswith(h + "_")} for h in ("S", "F")}


def nll(X, w):
    a, b, c, h = w
    wc = np.where(X["hb"], c, 0.0); wh = np.where(X["hh"], h, 0.0)
    p = (1 - a - b - wc - wh) * X["pk"] + a * X["pd_file"] + b * X["pd_all"] + wc * X["pb"] + wh * X["ph"]
    return float(-np.log(p).mean())


def best(X, use_hdc):
    hs = G if use_hdc else [0.0]
    return min(((nll(X, w), w) for w in itertools.product(G, G, G, hs) if sum(w) < 0.95))[1]


out = {}
for tag in sys.argv[1:]:
    d = load(tag)
    r = {}
    for fit, sco in (("F", "S"), ("S", "F")):
        wb, wh = best(d[fit], False), best(d[fit], True)
        base, full = nll(d[sco], wb), nll(d[sco], wh)
        r[f"fit_{fit}_score_{sco}"] = dict(base=round(base, 4), with_hdc=round(full, 4), gain=round(base - full, 4),
                                           w_base=[float(x) for x in wb], w_hdc=[float(x) for x in wh])
    r["mean_gain"] = round(np.mean([v["gain"] for v in r.values()]), 4)
    out[tag] = r
    print(tag, json.dumps(r), flush=True)
json.dump(out, open("/mnt/data/kham/logs/x1c_check.json", "w"), indent=1)
