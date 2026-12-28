import json, numpy as np
D = json.load(open("/mnt/data/kham/sbx/behav_feats.json"))
F = sorted(D["ct"][0]["groups"][0]["x"])
def mat(t): return np.array([[g["x"][k] for k in F] for g in t["groups"]]), np.array([float(g["y"]) for g in t["groups"]])
tr = [mat(t) for t in D["ct"]]; tr = [(X, y) for X, y in tr if 0 < y.sum() < len(y)]
mu = np.concatenate([X for X, _ in tr]).mean(0); sd = np.concatenate([X for X, _ in tr]).std(0) + 1e-6
w = np.zeros(len(F))
for ep in range(3000):
    gw = np.zeros_like(w)
    for X, y in tr:
        Z = (X - mu) / sd; s = Z @ w; p = np.exp(s - s.max()); p /= p.sum(); gw += Z.T @ (p - y / y.sum())
    w -= 0.1 * (gw / len(tr) + 1e-3 * w)
print("train tasks", len(tr)); print({k: round(float(v), 2) for k, v in zip(F, w)})
def ev(name, rows):
    n = orc = first = agree = learned = 0
    for t in rows:
        X, y = mat(t); Z = (X - mu) / sd; n += 1; orc += y.max() > 0
        i_first = int(np.argmax(X[:, F.index("first")])); first += y[i_first]
        agree += y[int(np.lexsort((-X[:, F.index("first")], -np.minimum(X[:, F.index("agree")], np.log1p(3)))) [0])]
        learned += y[int(np.argmax(Z @ w))]
    print(name, dict(tasks=n, oracle=int(orc), first=int(first), agree_then_first=int(agree), behaviour=int(learned)))
ev("ct(train)", D["ct"]); ev("mbpp dev", D["mbpp"])
