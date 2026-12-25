"""KHẢM P0: hypervectors, tile store, LSH index. Numba on CPU, no GPU, no gradients.

Vectors are D = 8192 bits = 128 uint64 words.
  bind     a ⊗ b   XOR
  bundle   ⊕(...)  bitwise majority (ties broken by a fixed random vector)
  permute  ρ^i     rotate by i words (a fixed permutation; any fixed permutation works)
  sim      1 - Hamming/D, Hamming = popcount(a XOR b)
Symbol vectors come from a seeded generator, so nothing needs storing: same seed, same vectors.

Tile (one per row of the store, one store per encoding level, as the design says):
  key 1024 B | content: top-16 next symbols + counts | right/wrong counts | 8 out-links + weights |
  last use, use count | source position
LSH: T tables, each addresses a bucket with B sampled key bits (24 in the design). Buckets are linked
lists in flat arrays. Candidates are re-checked with true Hamming distance.
"""
import numpy as np
import numba as nb

D = 8192
W = D // 64
TOP = 16
LINKS = 8


def codebook(V, seed):
    """Random symbol vectors, packed (V, W) uint64, and unpacked as int8 ±1 (V, D) for fast bundling."""
    rng = np.random.default_rng(seed)
    packed = np.frombuffer(rng.bytes(V * W * 8), dtype=np.uint64).reshape(V, W).copy()
    bits = np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little").astype(np.int8)
    return packed, (bits * 2 - 1).astype(np.int8)


def tiebreak(seed):
    rng = np.random.default_rng(seed + 7)
    return np.frombuffer(rng.bytes(W * 8), dtype=np.uint64).copy()


@nb.njit(inline="always")
def pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(fastmath=True)
def hamming(a, b):
    s = np.uint64(0)
    for i in range(W):
        s += pc(a[i] ^ b[i])
    return np.int64(s)


@nb.njit
def bind_perm_into(out, packed, sym, shift):
    """out ^= ρ^shift(packed[sym])"""
    for i in range(W):
        out[(i + shift) % W] ^= packed[sym, i]


@nb.njit
def add_perm_into(acc, bits, sym, shift, sign):
    """acc += sign * ρ^shift(bits[sym]) in unpacked ±1 form (word rotation = 64-bit block rotation)."""
    off = (shift % W) * 64
    for j in range(D):
        acc[(j + off) % D] += sign * bits[sym, j]


@nb.njit
def pack_majority(acc, tb, out):
    for i in range(W):
        w = np.uint64(0)
        for b in range(64):
            v = acc[i * 64 + b]
            bit = (tb[i] >> np.uint64(b)) & np.uint64(1) if v == 0 else (np.uint64(1) if v > 0 else np.uint64(0))
            w |= bit << np.uint64(b)
        out[i] = w


class Store:
    """All levels in one set of arrays (first index = level) so Numba code can take them directly."""

    def __init__(self, levels, cap, tables=16, bits=24, bucket_bits=20, seed=0):
        L = levels
        self.cap = cap
        self.keys = np.zeros((L, cap, W), np.uint64)
        self.sym = np.full((L, cap, TOP), -1, np.int32)
        self.cnt = np.zeros((L, cap, TOP), np.float32)
        self.right = np.zeros((L, cap), np.int32)
        self.wrong = np.zeros((L, cap), np.int32)
        self.uses = np.zeros((L, cap), np.int32)
        self.last = np.zeros((L, cap), np.int64)
        self.src = np.zeros((L, cap), np.int64)
        self.ldst = np.full((L, cap, LINKS), -1, np.int32)
        self.lw = np.zeros((L, cap, LINKS), np.float32)
        self.n = np.zeros(L, np.int64)
        rng = np.random.default_rng(seed + 99)
        self.pos = np.stack([np.stack([rng.choice(D, bits, replace=False) for _ in range(tables)]) for _ in range(L)]).astype(np.int32)
        self.heads = np.full((L, tables, 1 << bucket_bits), -1, np.int32)
        self.nxt = np.full((L, tables, cap), -1, np.int32)
        self.stamp = np.zeros((L, cap), np.int64)
        self.qid = np.zeros(1, np.int64)

    def nbytes(self, level=None):
        arrs = [self.keys, self.sym, self.cnt, self.right, self.wrong, self.uses, self.last, self.src, self.ldst, self.lw]
        per_tile = sum(a[0, 0].nbytes if a.ndim == 3 else a.itemsize for a in arrs)
        return per_tile


@nb.njit
def lsh_bucket(key, pos, lvl, t, nb_mask):
    code = np.uint64(0)
    for b in range(pos.shape[2]):
        p = pos[lvl, t, b]
        bit = (key[p >> 6] >> np.uint64(p & 63)) & np.uint64(1)
        code |= bit << np.uint64(b)
    code = (code * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - 32)
    return np.int64(code) & nb_mask


@nb.njit
def insert(keys, heads, nxt, pos, n, lvl, key, cap):
    i = n[lvl]
    if i >= cap:
        return -1
    keys[lvl, i, :] = key
    nbm = heads.shape[2] - 1
    for t in range(heads.shape[1]):
        b = lsh_bucket(key, pos, lvl, t, nbm)
        nxt[lvl, t, i] = heads[lvl, t, b]
        heads[lvl, t, b] = i
    n[lvl] = i + 1
    return i


@nb.njit
def nearest(keys, heads, nxt, pos, stamp, qid, lvl, key, m, per_table, probes, out_id, out_d):
    """Top-m nearest tiles of one level. probes = how many single-bit-flip neighbour buckets to also scan."""
    qid[0] += 1
    q = qid[0]
    for j in range(m):
        out_id[j] = -1
        out_d[j] = 1 << 30
    nbm = heads.shape[2] - 1
    nbits = pos.shape[2]
    for t in range(heads.shape[1]):
        for pr in range(probes + 1):
            if pr == 0:
                b = lsh_bucket(key, pos, lvl, t, nbm)
            else:  # flip one sampled bit
                p = pos[lvl, t, (pr - 1) % nbits]
                key[p >> 6] ^= np.uint64(1) << np.uint64(p & 63)
                b = lsh_bucket(key, pos, lvl, t, nbm)
                key[p >> 6] ^= np.uint64(1) << np.uint64(p & 63)
            i = heads[lvl, t, b]
            seen = 0
            while i >= 0 and seen < per_table:
                seen += 1
                if stamp[lvl, i] != q:
                    stamp[lvl, i] = q
                    d = hamming(key, keys[lvl, i])
                    if d < out_d[m - 1]:
                        k = m - 1
                        while k > 0 and out_d[k - 1] > d:
                            out_d[k] = out_d[k - 1]; out_id[k] = out_id[k - 1]; k -= 1
                        out_d[k] = d; out_id[k] = i
                i = nxt[lvl, t, i]


@nb.njit
def add_count(sym, cnt, lvl, i, s, w):
    """Space-saving top-16: add w to s; if absent, take an empty slot or replace the smallest count."""
    mn = 0
    for k in range(TOP):
        if sym[lvl, i, k] == s:
            cnt[lvl, i, k] += w
            return
        if cnt[lvl, i, k] < cnt[lvl, i, mn]:
            mn = k
    for k in range(TOP):
        if sym[lvl, i, k] < 0:
            sym[lvl, i, k] = s; cnt[lvl, i, k] = w
            return
    sym[lvl, i, mn] = s
    cnt[lvl, i, mn] += w


@nb.njit
def link(ldst, lw, lvl, a, b):
    mn = 0
    for k in range(LINKS):
        if ldst[lvl, a, k] == b:
            lw[lvl, a, k] += 1.0
            return
        if lw[lvl, a, k] < lw[lvl, a, mn]:
            mn = k
    ldst[lvl, a, mn] = b
    lw[lvl, a, mn] = lw[lvl, a, mn] * 0.5 + 1.0
