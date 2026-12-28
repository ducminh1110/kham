"""Sleep phase for the English counts (D-025 anti-bloat): sum count files, drop co-occurrences seen < MIN times,
PPMI with context smoothing (alpha 0.75), truncated SVD → word vectors (targets × DIM, float16). Only the vectors
ship (assets/en_vec.npz); raw counts stay on the data disk. Prints nearest neighbours of probe words."""
import glob, json, sys, time
import numpy as np

MIN, DIM = 5, 256
files = sorted(glob.glob("/mnt/data/kham/en/counts/*.npz"))
V = json.load(open("/home/ubuntu/minichat/kham/assets/en_vocab.json")); T = V["targets"]
M = None; tok = 0
for f in files:
    z = np.load(f); m = z["M"].astype(np.uint64); tok += int(z["tokens"][0])
    M = m if M is None else M + m
print(json.dumps({"files": len(files), "words_read": tok}), flush=True)
M[M < MIN] = 0
X = M.astype(np.float64); del M
tot = X.sum(); pw = X.sum(1, keepdims=True) / tot; pc = X.sum(0, keepdims=True) ** 0.75; pc /= pc.sum()
with np.errstate(divide="ignore", invalid="ignore"):
    P = np.log((X / tot) / (pw * pc)); P[~np.isfinite(P)] = 0; P[P < 0] = 0
P = P.astype(np.float32); del X
print(json.dumps({"nonzero": int((P > 0).sum()), "density": round(float((P > 0).mean()), 4)}), flush=True)
G = P.T @ P                                   # 4k × 4k
w, U = np.linalg.eigh(G); idx = np.argsort(w)[::-1][:DIM]
Vt = U[:, idx]; S = np.sqrt(np.maximum(w[idx], 1e-9))
E = (P @ Vt) / np.sqrt(S)                     # targets × DIM  (U Σ^0.5)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
E = E.astype(np.float16)
np.savez_compressed("/home/ubuntu/minichat/kham/assets/en_vec.npz", E=E, words=np.array(T))
I = {w: i for i, w in enumerate(T)}
for q in ["remove", "largest", "sort", "reverse", "count", "duplicate", "vowel", "prime", "even", "sum", "string", "palindrome", "minimum", "delete", "first"]:
    if q in I:
        s = E.astype(np.float32) @ E[I[q]].astype(np.float32); nb = [T[j] for j in np.argsort(-s)[1:9]]
        print(q, "->", " ".join(nb))
