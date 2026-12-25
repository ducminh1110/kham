"""Interpolated modified Kneser-Ney n-gram (v0.2 core of KHẢM: exact counts, always written).

  kn = KN(train_tokens, order=5); p, back = kn.prob(tokens, positions)
  p[i]    = P(tokens[t] | the order-1 tokens before t), t = positions[i]
  back[i] = highest order whose context was seen in training (1 = only unigram, 5 = full 4-token context)

Highest order uses raw counts, lower orders use continuation counts (number of distinct left neighbours),
three discounts per order (D1, D2, D3+) from count-of-counts (Chen & Goodman). Contexts are hashed to
uint64 (collisions are negligible at this size). The bottom level interpolates with uniform 1/V.
"""
import numpy as np

V = 8192
M = np.uint64(0x9E3779B97F4A7C15)


def hashes(tok, k):
    """H[t] = hash of tokens[t-k+1 .. t] (k-gram ending at t); 0 for k = 0. Undefined for t < k-1."""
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
    n = [np.sum(counts == i) for i in (1, 2, 3, 4)]
    n = [max(x, 1) for x in n]
    Y = n[0] / (n[0] + 2 * n[1])
    return np.array([0.0, 1 - 2 * Y * n[1] / n[0], 2 - 3 * Y * n[2] / n[1], 3 - 4 * Y * n[3] / n[2]])


class KN:
    def __init__(self, tok, order=5):
        self.order = order
        N = len(tok)
        H = [hashes(tok, k) for k in range(order + 1)]
        self.lv = []
        for k in range(1, order + 1):
            pos = np.arange(k - 1 if k < order else order - 1, N)
            pos = pos[pos >= k - 1]
            if k == order:  # raw counts
                g, idx, cnt = np.unique(H[k][pos], return_index=True, return_counts=True)
                ctx = H[k - 1][pos[idx] - 1] if k > 1 else np.zeros(len(g), np.uint64)
            else:  # continuation counts: distinct (k+1)-grams that end with this k-gram
                p2 = np.arange(k, N)
                _, i2 = np.unique(H[k + 1][p2], return_index=True)
                suffix_pos = p2[i2]
                g, idx, cnt = np.unique(H[k][suffix_pos], return_index=True, return_counts=True)
                ctx = H[k - 1][suffix_pos[idx] - 1] if k > 1 else np.zeros(len(g), np.uint64)
            cnt = cnt.astype(np.float64)
            D = discounts(cnt)
            order_c = np.argsort(ctx, kind="stable")
            cs = ctx[order_c]; cc = cnt[order_c]
            uc, start = np.unique(cs, return_index=True)
            tot = np.add.reduceat(cc, start)
            n1 = np.add.reduceat((cc == 1).astype(np.float64), start)
            n2 = np.add.reduceat((cc == 2).astype(np.float64), start)
            n3 = np.add.reduceat((cc >= 3).astype(np.float64), start)
            gamma_num = D[1] * n1 + D[2] * n2 + D[3] * n3
            self.lv.append(dict(g=g, cnt=cnt, D=D, ctx=uc, tot=tot, gnum=gamma_num))

    @staticmethod
    def _look(keys, vals, q):
        i = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        return np.where(keys[i] == q, vals[i], 0.0)

    def prob(self, tok, positions):
        H = [hashes(tok, k) for k in range(self.order + 1)]
        p = np.full(len(positions), 1.0 / V)
        back = np.ones(len(positions), np.int64)
        for k in range(1, self.order + 1):
            L = self.lv[k - 1]
            c = self._look(L["g"], L["cnt"], H[k][positions])
            ctxq = H[k - 1][positions - 1] if k > 1 else np.zeros(len(positions), np.uint64)
            tot = self._look(L["ctx"], L["tot"], ctxq)
            gnum = self._look(L["ctx"], L["gnum"], ctxq)
            d = L["D"][np.minimum(c, 3).astype(int)]
            seen = tot > 0
            newp = (np.maximum(c - d, 0) + gnum * p) / np.maximum(tot, 1)
            p = np.where(seen, newp, p)
            back = np.where(seen, k, back)
        return p, back
