"""Neighbour search for x1d.py on a GPU (or torch on CPU for testing).

Hamming distance on the 1024-bit sketch as a matrix product: d(a, b) = |a| + |b| - 2 a·b with a, b in {0,1}^1024.
fp16 tensor cores give exact integers here (all values ≤ 2048). Causal: memory m must be < query q. Returns the 64
sketch-nearest memory indices per query; x1d's numba code then re-ranks them on the full 8192-bit keys (CPU).
"""
import numpy as np
import numba as nb
import torch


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
