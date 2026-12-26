"""Neighbour search for x1d.py on a GPU (or torch on CPU for testing).

Hamming distance on the 1024-bit sketch as a matrix product: d(a, b) = |a| + |b| - 2 a·b with a, b in {0,1}^1024.
fp16 tensor cores give exact integers here (all values ≤ 2048). Causal: memory m must be < query q. Returns the 64
sketch-nearest memory indices per query; x1d's numba code then re-ranks them on the full 8192-bit keys (CPU).
"""
import numpy as np
import numba as nb
try:
    import torch
except ImportError:      # TPU runtime without torch: only shortlist_jax is used
    torch = None


def unpack_bits(sk):
    """(N, 16) uint64 -> (N, 1024) uint8 {0,1}."""
    return np.unpackbits(sk.view(np.uint8).reshape(len(sk), -1), axis=1)


def shortlist(qidx, sk, valid, device="cuda", SL=64, qb=2048, mb=262_144, log=None):
    dt = torch.float16 if device == "cuda" else torch.float32
    N = int(qidx.max())                         # memory needed: positions < max query
    bits = torch.from_numpy(unpack_bits(sk[:N])).to(device=device, dtype=dt)
    nb_ = bits.sum(1)
    big = torch.tensor(4096.0, device=device, dtype=dt)
    inval = torch.from_numpy(~valid[:N]).to(device)
    out = np.zeros((len(qidx), SL), np.int64)
    ar = torch.arange(mb, device=device)
    for a in range(0, len(qidx), qb):
        q = torch.from_numpy(qidx[a:a + qb]).to(device)
        A = torch.from_numpy(unpack_bits(sk[qidx[a:a + qb]])).to(device=device, dtype=dt)
        na = A.sum(1)
        best_d = torch.full((len(q), SL), 1e4, device=device, dtype=torch.float32)
        best_i = torch.full((len(q), SL), -1, device=device, dtype=torch.int64)
        qmax = int(q.max())
        for m0 in range(0, qmax, mb):
            m1 = min(m0 + mb, qmax)
            d = (na[:, None] + nb_[None, m0:m1]) - 2 * (A @ bits[m0:m1].T)
            idx = ar[: m1 - m0] + m0
            d = d.masked_fill((idx[None, :] >= q[:, None]) | inval[m0:m1][None, :], big)
            k = min(SL, m1 - m0)
            v, i = torch.topk(d.float(), k, dim=1, largest=False)
            cd = torch.cat([best_d, v], 1); ci = torch.cat([best_i, i + m0], 1)
            v2, j = torch.topk(cd, SL, dim=1, largest=False)
            best_d = v2; best_i = torch.gather(ci, 1, j)
        best_i = torch.where(best_d >= 4096, torch.full_like(best_i, -1), best_i)
        out[a:a + len(q)] = best_i.cpu().numpy()
        if log and (a // qb) % 20 == 0:
            log(a + len(q), len(qidx))
    return out


def shortlist_jax(qidx, sk, valid, SL=64, qb=2048, mb=65536, log=None):
    """Same contract as shortlist(), on a TPU (or any JAX device). Sketch bits as bf16 {0,1}; the dot product is
    accumulated in fp32, so distances are exact integers. Memory scanned in fixed chunks of mb (static shapes)."""
    import jax, jax.numpy as jnp
    from jax import lax
    N = int(qidx.max()); Np = ((N + mb - 1) // mb) * mb
    b = np.zeros((Np, 1024), np.uint8); b[:N] = unpack_bits(sk[:N])
    inval = np.ones(Np, bool); inval[:N] = ~valid[:N]
    bits = jnp.asarray(b, dtype=jnp.bfloat16); del b
    nbv = jnp.sum(bits.astype(jnp.float32), 1)
    invj = jnp.asarray(inval)

    @jax.jit
    def step(bits, nbv, invj, A, na, q, m0, best_d, best_i):
        Bc = lax.dynamic_slice(bits, (m0, 0), (mb, 1024))
        dot = jnp.dot(A, Bc.T, preferred_element_type=jnp.float32)
        d = na[:, None] + lax.dynamic_slice(nbv, (m0,), (mb,))[None, :] - 2.0 * dot
        idx = m0 + jnp.arange(mb)
        mask = (idx[None, :] >= q[:, None]) | lax.dynamic_slice(invj, (m0,), (mb,))[None, :]
        d = jnp.where(mask, 4096.0, d)
        v, i = lax.top_k(-d, SL)
        cd = jnp.concatenate([best_d, -v], 1); ci = jnp.concatenate([best_i, i + m0], 1)
        v2, j = lax.top_k(-cd, SL)
        return -v2, jnp.take_along_axis(ci, j, 1)

    out = np.zeros((len(qidx), SL), np.int64)
    for a in range(0, len(qidx), qb):
        qq = qidx[a:a + qb]; n = len(qq)
        qp = np.zeros(qb, np.int64); qp[:n] = qq                       # padding rows: q = 0 masks everything
        A = np.zeros((qb, 1024), np.uint8); A[:n] = unpack_bits(sk[qq])
        Aj = jnp.asarray(A, dtype=jnp.bfloat16); na = jnp.sum(Aj.astype(jnp.float32), 1)
        qj = jnp.asarray(qp, dtype=jnp.int32)
        bd = jnp.full((qb, SL), 1e4, jnp.float32); bi = jnp.full((qb, SL), -1, jnp.int32)
        for m0 in range(0, int(qq.max()), mb):
            bd, bi = step(bits, nbv, invj, Aj, na, qj, jnp.int32(m0), bd, bi)
        bdn = np.asarray(bd); bin_ = np.asarray(bi).astype(np.int64)
        bin_[bdn >= 4096] = -1
        out[a:a + n] = bin_[:n]
        if log and (a // qb) % 20 == 0:
            log(a + n, len(qidx))
    return out


@nb.njit(cache=True)
def _pc(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@nb.njit(parallel=True, cache=True)
def rerank(qidx, cand, keys, stream, KS, TAUS, out, dmin_out):
    """Same output as x1d.knn, from a given shortlist (cand: -1 = empty)."""
    SL = cand.shape[1]
    for j in nb.prange(len(qidx)):
        q = qidx[j]
        fd = np.full(SL, 1 << 30, np.int64)
        for s in range(SL):
            m = cand[j, s]
            if m >= 0:
                d = 0
                for wd in range(128):
                    d += _pc(keys[q, wd] ^ keys[m, wd])
                fd[s] = d
        order = np.argsort(fd)
        dmin = fd[order[0]]
        dmin_out[j] = dmin
        true = stream[q]
        for ka in range(len(KS)):
            for tb in range(len(TAUS)):
                num = 0.0; den = 0.0
                for r in range(KS[ka]):
                    s = order[r]
                    m = cand[j, s]
                    if m < 0:
                        continue
                    w = np.exp(-(fd[s] - dmin) / TAUS[tb])
                    den += w
                    if stream[m] == true:
                        num += w
                out[j, ka * len(TAUS) + tb] = num / den if den > 0 else 0.0
