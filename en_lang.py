"""Package the big-corpus word vectors (en_merge.py, 76.6B words) in the lang_en.npz layout used by m2search
(--expand near words via sign bits, --sem dense vectors) and score both on SimLex-999 (Spearman).
Writes assets/lang_en_big.npz; m2search picks it with --langfile."""
import numpy as np, sys


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def simlex(vocab, E):
    I = {w: i for i, w in enumerate(vocab)}; g, s = [], []
    for l in list(open("/mnt/data/kham/eval_lang/SimLex-999/SimLex-999.txt"))[1:]:
        p = l.split("\t")
        if p[0] in I and p[1] in I:
            g.append(float(p[3])); s.append(float(E[I[p[0]]] @ E[I[p[1]]]))
    return round(spearman(np.array(g), np.array(s)), 3), len(g)


if __name__ == "__main__":
    old = np.load("assets/lang_en.npz")
    Eo = old["emb"].astype(np.float32) * (old["emb_scale"][:, None] / 127.0)
    Eo /= np.linalg.norm(Eo, axis=1, keepdims=True) + 1e-9
    print("old lang_en simlex", simlex(list(old["vocab"]), Eo))
    z = np.load("assets/en_vec.npz"); E = z["E"].astype(np.float32); vocab = [str(w) for w in z["words"]]
    print("big simlex", simlex(vocab, E))
    rng = np.random.default_rng(0); R = rng.standard_normal((E.shape[1], 1024)).astype(np.float32)
    bits = np.packbits((E @ R) > 0, axis=1)
    scale = np.abs(E).max(1) + 1e-9
    emb = np.round(E / scale[:, None] * 127).astype(np.int8)
    np.savez_compressed("assets/lang_en_big.npz", vocab=np.array(vocab), bits=bits, freq=np.zeros(len(vocab), np.int64),
                        emb=emb, emb_scale=scale.astype(np.float32))
