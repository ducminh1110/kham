"""Fit the match ranker on dream tasks only (D-011 step 4). Never sees a benchmark task.

Input: <tag>_all.jsonl from m2search --dataset dream --dump (each match has generic features and a label from the
hidden checks). Model: logistic regression on ~20 features (tiny R2 helper; fitting takes seconds). Reports top-1
accuracy on held-out dream tasks against the prior ranking and the spec-check rule, then writes assets/verifier.json.
"""
import json, os, random, sys
from pathlib import Path
import numpy as np

tag = sys.argv[1]
OUT = Path(os.environ.get("KHAM_M2", "/mnt/data/kham/m2"))
tasks = [json.loads(l) for l in open(OUT / f"{tag}_all.jsonl")]
tasks = [t for t in tasks if t.get("cands")]
keys = sorted({k for t in tasks for c in t["cands"] for k in c["f"]})
rnd = random.Random(0); rnd.shuffle(tasks)
cut = int(len(tasks) * 0.8)
tr, te = tasks[:cut], tasks[cut:]


def mat(ts):
    X, y = [], []
    for t in ts:
        for c in t["cands"]:
            X.append([c["f"].get(k, 0.0) for k in keys]); y.append(c["y"])
    return np.array(X, dtype=float), np.array(y, dtype=float)


def fit(ts, l2=1e-2, steps=3000, lr=0.5):
    X, y = mat(ts)
    # weight each task equally (tasks with many matches would dominate otherwise)
    w_s = np.concatenate([np.full(len(t["cands"]), 1.0 / len(t["cands"])) for t in ts]); w_s /= w_s.mean()
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ ((p - y) * w_s) / len(y) + l2 * w
        w -= lr * g
    return w


def top1(ts, score):
    hit = 0
    for t in ts:
        best = max(t["cands"], key=score)
        hit += best["y"]
    return hit


def spec_rule(c):
    f = c["f"]
    bad = (f["uses_all"] < 1) or f["copies_output"] or f["crash"] > 0.5 or f["type_change"] > 0.25 or f["constant"]
    return (0 if bad else 1, f["prior"])


w = fit(tr)
W = dict(zip(keys, w))
learned = lambda c: sum(W[k] * c["f"].get(k, 0.0) for k in keys)
solv = lambda ts: sum(any(c["y"] for c in t["cands"]) for t in ts)
rep = dict(train_tasks=len(tr), test_tasks=len(te), test_oracle=solv(te),
           test_top1_prior=top1(te, lambda c: c["f"]["prior"]),
           test_top1_first=top1(te, lambda c: -c["f"]["rank_pos"]),
           test_top1_spec=top1(te, spec_rule),
           test_top1_learned=top1(te, learned))
print(json.dumps(rep))
wa = fit(tasks)                      # final weights on all dream tasks
json.dump(dict(w=dict(zip(keys, map(float, wa))), source=tag, report=rep),
          open(Path(__file__).resolve().parent / "assets" / "verifier.json", "w"), indent=1)
print(json.dumps({k: round(float(v), 3) for k, v in zip(keys, wa)}))
