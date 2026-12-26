"""Fairness check for M0 attempt 4 (JOURNAL 2026-12-26): give the exact side the same context length as key v2.
Exact components: KN5, bigram file cache, dynamic caches order 4 and order 7 (per file + whole stream), ∞-gram on
train (longest match, static), S. Then + H-v2 (variant chosen per fold as in x1d). EM weights 2-fold.
Also: share of H's gain coming from the top-5 files.
  python kham/x1e_check.py x1e_py_s1 x1c_py_s1
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1lib import dyn_cache, InfGram

tag, ptag = sys.argv[1], sys.argv[2]
P = "/mnt/data/kham/data/pystd/"
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
half = len(ev) // 2
R = {"S": (48, half), "F": (half + 48, len(ev))}
z = np.load(f"/mnt/data/kham/logs/{ptag}_probs.npz"); h = np.load(f"/mnt/data/kham/logs/{tag}_probs.npz")
res = json.load(open(f"/mnt/data/kham/logs/kham_{tag}.json"))
KS = [8, 32]; TAUS = [16.0, 48.0, 128.0, 400.0]
ig = InfGram(tr)
C = {}
for hf, (a, b) in R.items():
    pk = z[f"{hf}_pk"]
    base = np.zeros(len(ev)); base[a:b] = pk
    d7f = dyn_cache(ev, a, b, pk, True, 7, 18); d7a = dyn_cache(ev, a, b, pk, False, 7, 21)
    n, tot, c = ig.query(ev, np.arange(a, b), 64, 10**9)
    pinf = np.where((tot > 0) & (c >= 0), c / np.maximum(tot, 1), pk)
    doc = np.cumsum(ev == 0)[a:b]
    C[hf] = dict(pk=pk, pb=np.where(z[f"{hf}_hb"], z[f"{hf}_pb"], pk), pd_file=z[f"{hf}_pd_file"], pd_all=z[f"{hf}_pd_all"],
                 d7f=d7f, d7a=d7a, pinf=pinf, ps=h[f"ps{hf}"], H=h[f"h{hf}"], doc=doc)


def em(Pm, it=200):
    w = np.full(Pm.shape[1], 1 / Pm.shape[1])
    for _ in range(it):
        r = Pm * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
    return w


EX = ["pk", "pb", "pd_file", "pd_all", "d7f", "d7a", "pinf", "ps"]
out = {}
for fit, sco in (("F", "S"), ("S", "F")):
    v = res["folds"][f"fit_{fit}_score_{sco}"]["variant"]; vi = KS.index(v["k"]) * len(TAUS) + TAUS.index(v["tau"])
    def mat(hf, names, H=False):
        cols = [C[hf][n] for n in names] + ([C[hf]["H"][:, vi]] if H else [])
        return np.stack(cols, 1) + 1e-12
    r = {}
    for name, names in (("old_exact", ["pk", "pb", "pd_file", "pd_all", "ps"]), ("strong_exact", EX)):
        w0 = em(mat(fit, names)); w1 = em(mat(fit, names, True))
        l0 = -np.log(mat(sco, names) @ w0); l1 = -np.log(mat(sco, names, True) @ w1)
        r[name] = round(float(l0.mean()), 4); r[name + "+H"] = round(float(l1.mean()), 4)
        r["gain_H_over_" + name] = round(float(l0.mean() - l1.mean()), 4)
        if name == "strong_exact":
            g = l0 - l1; doc = C[sco]["doc"]
            per = np.bincount(doc - doc.min(), weights=g)
            top = np.sort(per)[::-1]
            r["H_gain_share_top5_files"] = round(float(top[:5].sum() / max(per.sum(), 1e-9)), 3)
            ntok = np.bincount(doc - doc.min())
            files = json.load(open(P + "split.json"))["files"]["dev"]
            order = np.argsort(per)[::-1]
            r["top5"] = [(files[int(i + doc.min()) - 1], int(ntok[i]), round(float(per[i] / max(ntok[i], 1)), 3)) for i in order[:5]]
            rest = np.isin(doc - doc.min(), order[5:])
            r["gain_without_top5_files"] = round(float(g[rest].mean()), 4)
            r["tokens_without_top5"] = int(rest.sum())
            r["files"] = int((np.bincount(doc - doc.min()) > 0).sum())
            r["w_strong_exact+H"] = [round(float(x), 3) for x in w1]
    out[f"fit_{fit}_score_{sco}"] = r
    print(fit, "->", sco, json.dumps(r), flush=True)
out["mean_gain_H_over_strong_exact"] = round(np.mean([v["gain_H_over_strong_exact"] for v in out.values()]), 4)
print(json.dumps({"mean_gain_H_over_strong_exact": out["mean_gain_H_over_strong_exact"]}))
json.dump(out, open(f"/mnt/data/kham/logs/{tag}_check.json", "w"), indent=1)
