"""M1 counting core: memory-lean interpolated modified Kneser-Ney, ∞-gram on a suffix array, dynamic caches.

KN2(tok, order, V)      same estimator as kn.py, but hashes are built per order (peak RAM ~ 5 arrays of N).
InfGram(tok)            suffix array over the reversed training stream; for each query position the longest
                        context suffix seen in train (n tokens), total count and count of the true token after it.
dyn_cache(...)          exact dynamic n-gram over what has been read (per document or whole stream), Witten-Bell
                        recursion on a base probability (as in x1c.py), numba.
"""
import numpy as np
import numba as nb

M = np.uint64(0x9E3779B97F4A7C15)


def hashes(tok, k):
    t = tok.astype(np.uint64) + np.uint64(1)
    h = np.zeros(len(tok), np.uint64)
    with np.errstate(over="ignore"):
        for i in range(k):
            sh = np.zeros(len(tok), np.uint64)
            sh[i:] = t[: len(tok) - i]
            h = h * M + sh
            h ^= h >> np.uint64(29)
    return h


def discounts(counts):
    n = [max(int(np.sum(counts == i)), 1) for i in (1, 2, 3, 4)]
    Y = n[0] / (n[0] + 2 * n[1])
    return np.array([0.0, 1 - 2 * Y * n[1] / n[0], 2 - 3 * Y * n[2] / n[1], 3 - 4 * Y * n[3] / n[2]])


@nb.njit(cache=True)
def _kgh(tok, t, k):
    """same value as hashes(tok, k)[t]"""
    h = np.uint64(0)
    for i in range(k):
        sh = np.uint64(tok[t - i] + 1) if t - i >= 0 else np.uint64(0)
        h = h * M + sh
        h ^= h >> np.uint64(29)
    return h


@nb.njit(cache=True)
def _slot(keys, used, key, mask):
    i = (key * np.uint64(0xBF58476D1CE4E5B9)) >> np.uint64(20)
    i = np.int64(i & mask)
    while used[i] and keys[i] != key:
        i = (i + 1) & mask
    return i


@nb.njit(cache=True)
def _level(tok, k, top, start, keys, used, cnt, ctx, skeys, sused, n_dist, n_set):
    """Fill the k-gram table from position `start`. top: raw counts; else continuation counts via the set of
    distinct (k+1)-grams. Returns the next position to process (== len(tok) when done) and the new sizes;
    stops early when a table passes 70% load so the caller can grow it."""
    mask = len(keys) - 1; smask = len(skeys) - 1
    N = len(tok)
    for t in range(start, N):
        if n_dist * 10 > len(keys) * 7 or (not top and n_set * 10 > len(skeys) * 7):
            return t, n_dist, n_set
        if not top:
            hn = _kgh(tok, t, k + 1)
            j = _slot(skeys, sused, hn, smask)
            if sused[j]:
                continue
            sused[j] = True; skeys[j] = hn; n_set += 1
        g = _kgh(tok, t, k)
        i = _slot(keys, used, g, mask)
        if not used[i]:
            used[i] = True; keys[i] = g; n_dist += 1
            ctx[i] = _kgh(tok, t - 1, k - 1) if k > 1 else np.uint64(0)
        cnt[i] += 1
    return N, n_dist, n_set


@nb.njit(cache=True)
def _rehash_map(keys, used, cnt, ctx, nk, nu, nc, nx):
    mask = len(nk) - 1
    for i in range(len(keys)):
        if used[i]:
            j = _slot(nk, nu, keys[i], mask)
            nu[j] = True; nk[j] = keys[i]; nc[j] = cnt[i]; nx[j] = ctx[i]


@nb.njit(cache=True)
def _rehash_set(keys, used, nk, nu):
    mask = len(nk) - 1
    for i in range(len(keys)):
        if used[i]:
            j = _slot(nk, nu, keys[i], mask)
            nu[j] = True; nk[j] = keys[i]


class KN2:
    """Build with numba hash tables (peak RAM ≈ token array + two tables), no full-length hash arrays."""
    def __init__(self, tok, order=5, V=16384):
        self.order, self.V = order, V
        tok = np.ascontiguousarray(tok, dtype=np.int64)
        self.lv = []
        for k in range(1, order + 1):
            top = k == order
            sz = 1 << 20
            keys = np.zeros(sz, np.uint64); used = np.zeros(sz, np.bool_)
            cnt = np.zeros(sz, np.int32); ctx = np.zeros(sz, np.uint64)
            ssz = 1 << (4 if top else 20)
            skeys = np.zeros(ssz, np.uint64); sused = np.zeros(ssz, np.bool_)
            t, nd, ns = (k - 1 if top else k), 0, 0
            while True:
                t, nd, ns = _level(tok, k, top, t, keys, used, cnt, ctx, skeys, sused, nd, ns)
                if t >= len(tok):
                    break
                if nd * 10 > len(keys) * 7:
                    n2 = len(keys) * 2
                    nk = np.zeros(n2, np.uint64); nu = np.zeros(n2, np.bool_)
                    nc = np.zeros(n2, np.int32); nx = np.zeros(n2, np.uint64)
                    _rehash_map(keys, used, cnt, ctx, nk, nu, nc, nx)
                    keys, used, cnt, ctx = nk, nu, nc, nx
                if not top and ns * 10 > len(skeys) * 7:
                    n2 = len(skeys) * 2
                    nk = np.zeros(n2, np.uint64); nu = np.zeros(n2, np.bool_)
                    _rehash_set(skeys, sused, nk, nu)
                    skeys, sused = nk, nu
            del skeys, sused
            g = keys[used]; c = cnt[used].astype(np.float32); cx = ctx[used]
            del keys, used, cnt, ctx
            o = np.argsort(g); g = g[o]; c = c[o]; cx = cx[o]; del o
            D = discounts(c)
            o = np.argsort(cx, kind="stable"); cs = cx[o]; cc = c[o]; del cx, o
            uc, start = np.unique(cs, return_index=True); del cs
            tot = np.add.reduceat(cc.astype(np.float64), start)
            n1 = np.add.reduceat((cc == 1).astype(np.float64), start)
            n2_ = np.add.reduceat((cc == 2).astype(np.float64), start)
            n3 = np.add.reduceat((cc >= 3).astype(np.float64), start)
            del cc
            self.lv.append(dict(g=g, cnt=c, D=D, ctx=uc, tot=tot.astype(np.float32),
                                gnum=(D[1] * n1 + D[2] * n2_ + D[3] * n3).astype(np.float32)))

    @staticmethod
    def _look(keys, vals, q):
        i = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        return np.where(keys[i] == q, vals[i], 0.0)

    def prob(self, tok, positions, upto=None):
        """p(tok[t] | previous tokens) for t in positions, using orders 1..upto (default all)."""
        upto = upto or self.order
        p = np.full(len(positions), 1.0 / self.V)
        back = np.ones(len(positions), np.int64)
        for k in range(1, upto + 1):
            L = self.lv[k - 1]
            Hk = hashes(tok, k)
            c = self._look(L["g"], L["cnt"], Hk[positions]); del Hk
            ctxq = hashes(tok, k - 1)[positions - 1] if k > 1 else np.zeros(len(positions), np.uint64)
            tot = self._look(L["ctx"], L["tot"], ctxq)
            gnum = self._look(L["ctx"], L["gnum"], ctxq)
            d = L["D"][np.minimum(c, 3).astype(int)]
            seen = tot > 0
            p = np.where(seen, (np.maximum(c - d, 0) + gnum * p) / np.maximum(tot, 1), p)
            back = np.where(seen, k, back)
        return p, back


# ---------------- suffix array (prefix doubling, numpy) ----------------
def suffix_array(s):
    """s: int array, values >= 1 (0 is used as the end sentinel). Returns int64 SA."""
    n = len(s)
    rank = s.astype(np.int64)
    sa = np.argsort(rank, kind="stable")
    k = 1
    while True:
        r2 = np.zeros(n, np.int64); r2[:n - k] = rank[k:] + 1 if k < n else 0
        key = rank * (n + 2) + r2
        sa = np.argsort(key, kind="stable")
        ks = key[sa]
        new = np.empty(n, np.int64)
        new[sa] = np.concatenate([[0], np.cumsum(ks[1:] != ks[:-1])])
        rank = new
        if rank.max() == n - 1:
            return sa
        k *= 2


@nb.njit(cache=True)
def _cmp_at(R, pos, depth, c):
    """symbol of suffix starting at pos at offset depth (-1 past the end) compared with c."""
    i = pos + depth
    v = R[i] if i < len(R) else -1
    return v - c


@nb.njit(parallel=True, cache=True)
def infgram_query(R, sa, ctx_stream, positions, max_n, scan_cap):
    """R = reversed train stream (int64, DOC tokens kept as barriers). For each position t of ctx_stream:
    longest n ≤ max_n such that ctx_stream[t-n..t-1] occurs in train followed by a token; returns n, total count,
    count of ctx_stream[t] as the next token (exact if the range is ≤ scan_cap, else -1)."""
    out_n = np.zeros(len(positions), np.int64); out_tot = np.zeros(len(positions), np.int64)
    out_c = np.zeros(len(positions), np.int64)
    NR = len(R)
    for qi in nb.prange(len(positions)):
        t = positions[qi]
        lo = 0; hi = len(sa)
        n = 0
        blo = 0; bhi = 0; bn = 0
        while n < max_n and t - 1 - n >= 0:
            c = ctx_stream[t - 1 - n]
            if c == 1:                       # DOC (+1): do not cross a document boundary
                break
            # lower bound: first suffix in [lo,hi) with symbol at depth n >= c
            a = lo; b = hi
            while a < b:
                m = (a + b) // 2
                if _cmp_at(R, sa[m], n, c) < 0:
                    a = m + 1
                else:
                    b = m
            nlo = a
            a = nlo; b = hi
            while a < b:
                m = (a + b) // 2
                if _cmp_at(R, sa[m], n, c) <= 0:
                    a = m + 1
                else:
                    b = m
            nhi = a
            if nhi <= nlo:
                break
            lo = nlo; hi = nhi; n += 1
            blo = lo; bhi = hi; bn = n
        out_n[qi] = bn
        if bn == 0:
            continue
        # next token in forward order = R[pos - 1] (the symbol before the match in reversed order)
        tot = 0; cw = 0
        w = ctx_stream[t]
        if bhi - blo > scan_cap:
            out_tot[qi] = bhi - blo; out_c[qi] = -1
            continue
        for i in range(blo, bhi):
            pos = sa[i]
            if pos == 0:
                continue
            nx = R[pos - 1]
            if nx == 1:                      # next is DOC
                continue
            tot += 1
            if nx == w:
                cw += 1
        out_tot[qi] = tot; out_c[qi] = cw
    return out_n, out_tot, out_c


class InfGram:
    def __init__(self, tok):
        R = tok[::-1].astype(np.int64) + 1          # +1: 0 stays free as the end sentinel; DOC (0) -> 1
        self.R = R
        self.sa = suffix_array(R)

    def query(self, stream, positions, max_n=64, scan_cap=200_000):
        return infgram_query(self.R, self.sa, stream.astype(np.int64) + 1, positions, max_n, scan_cap)


@nb.njit(cache=True)
def _h(a, b):
    return (a * np.uint64(0x9E3779B97F4A7C15) ^ (b + np.uint64(1))) * np.uint64(0xC2B2AE3D27D4EB4F)


@nb.njit(cache=True)
def dyn_cache(stream, lo, hi, base, per_doc, order, cap_bits):
    """Witten-Bell dynamic n-gram (orders 1..order) over stream[start:t], base = probability of the true token for
    positions lo..hi-1 (array of length hi-lo). per_doc resets at each DOC (0) token. Returns p for lo..hi-1.
    Reading starts at the beginning of the stream (whole-stream mode) or of the current document."""
    cap = 1 << cap_bits; mask = cap - 1
    ck = np.zeros((order + 1, cap), np.uint64); ctot = np.zeros((order + 1, cap), np.int32)
    ctyp = np.zeros((order + 1, cap), np.int32)
    wk = np.zeros((order + 1, cap), np.uint64); wc = np.zeros((order + 1, cap), np.int32)
    out = np.zeros(hi - lo)
    start = 0
    if per_doc:
        start = lo
        while start > 0 and stream[start - 1] != 0:
            start -= 1
    dstart = start
    for t in range(start, hi):
        if stream[t] == 0:
            if per_doc:
                ck[:] = 0; ctot[:] = 0; ctyp[:] = 0; wk[:] = 0; wc[:] = 0
            dstart = t + 1
            if t >= lo:
                out[t - lo] = base[t - lo]
            continue
        w = np.uint64(stream[t])
        if t >= lo:
            p = base[t - lo]
            for k in range(1, order + 1):
                if t - k + 1 < dstart:
                    break
                c = np.uint64(k)
                for j in range(1, k):
                    c = _h(c, np.uint64(stream[t - j]))
                key = c | np.uint64(1)
                i = np.int64(key & np.uint64(mask))
                while ck[k, i] != 0 and ck[k, i] != key:
                    i = (i + 1) & mask
                if ck[k, i] != key:
                    break
                k2 = _h(key, w) | np.uint64(1)
                j2 = np.int64(k2 & np.uint64(mask)); cw = 0
                while wk[k, j2] != 0:
                    if wk[k, j2] == k2:
                        cw = wc[k, j2]; break
                    j2 = (j2 + 1) & mask
                T_ = ctyp[k, i]; N_ = ctot[k, i]
                p = (cw + T_ * p) / (N_ + T_)
            out[t - lo] = p
        for k in range(1, order + 1):
            if t - k + 1 < dstart:
                break
            c = np.uint64(k)
            for j in range(1, k):
                c = _h(c, np.uint64(stream[t - j]))
            key = c | np.uint64(1)
            i = np.int64(key & np.uint64(mask))
            while ck[k, i] != 0 and ck[k, i] != key:
                i = (i + 1) & mask
            ck[k, i] = key
            k2 = _h(key, w) | np.uint64(1)
            j2 = np.int64(k2 & np.uint64(mask))
            while wk[k, j2] != 0 and wk[k, j2] != k2:
                j2 = (j2 + 1) & mask
            if wk[k, j2] == 0:
                wk[k, j2] = k2; ctyp[k, i] += 1
            wc[k, j2] += 1; ctot[k, i] += 1
    return out
