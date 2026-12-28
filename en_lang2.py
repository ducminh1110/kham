"""R-0140b: concatenate the code-adjacent space (lang_en.npz) and the big general space (en_vec.npz) per word.
Words missing in one space get zeros there. Writes assets/lang_en_cat.npz (same layout)."""
import numpy as np
from en_lang import simlex
o = np.load("assets/lang_en.npz"); Eo = o["emb"].astype(np.float32) * (o["emb_scale"][:, None] / 127.0)
Eo /= np.linalg.norm(Eo, axis=1, keepdims=True) + 1e-9
z = np.load("assets/en_vec.npz"); Eb = z["E"].astype(np.float32); vb = {str(w): i for i, w in enumerate(z["words"])}
vocab = [str(w) for w in o["vocab"]]
E = np.zeros((len(vocab), Eo.shape[1] + Eb.shape[1]), np.float32)
for i, w in enumerate(vocab):
    E[i, :Eo.shape[1]] = Eo[i]
    if w in vb:
        E[i, Eo.shape[1]:] = Eb[vb[w]]
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
print("cat simlex", simlex(vocab, E))
R = np.random.default_rng(0).standard_normal((E.shape[1], 1024)).astype(np.float32)
scale = np.abs(E).max(1) + 1e-9
np.savez_compressed("assets/lang_en_cat.npz", vocab=np.array(vocab), bits=np.packbits((E @ R) > 0, axis=1),
                    freq=o["freq"], emb=np.round(E / scale[:, None] * 127).astype(np.int8), emb_scale=scale.astype(np.float32))
