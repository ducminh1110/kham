"""KHẢM P1: the wake phase (one pass, write on surprise, Hedge mixing of levels) and frozen evaluation.

Levels for Vietnamese text, predicting the next token (the code-only levels T2 AST / T3 data-flow don't apply):
  0  last 1 token          (short context)
  1  last 3 tokens         (T1-like)
  2  last 6 tokens         (T1-like)
  3  bag of last 48 tokens (T4-like: topic / intent, unordered majority)
Encoding of levels 0-2: "xor"  = ⊗ of ρ^i(token_i)    (as the design writes it)
                        "maj"  = ⊕ of ρ^i(token_i)    (majority: keeps partial similarity, see E0)
Update rules and defaults follow the design's pseudocode and appendix B.
"""
import numpy as np
import numba as nb
from core import D, W, TOP, hamming, bind_perm_into, add_perm_into, pack_majority, insert, nearest, add_count, link

L = 4
CTX = np.array([1, 3, 6, 48], np.int64)


@nb.njit
def encode(tokens, t, lvl, mode, packed, bits, tb, acc, bag, out):
    """Key of level lvl for predicting tokens[t] from tokens before t. bag = running sum for level 3."""
    if lvl == 3:
        pack_majority(bag, tb, out)
        return
    n = CTX[lvl]
    if mode == 0:  # xor
        for i in range(W):
            out[i] = 0
        for i in range(n):
            bind_perm_into(out, packed, tokens[t - 1 - i], i)
    else:  # majority
        for j in range(D):
            acc[j] = 0
        for i in range(n):
            add_perm_into(acc, bits, tokens[t - 1 - i], i, 1)
        pack_majority(acc, tb, out)


@nb.njit
def level_prob(sym, cnt, right, wrong, lvl, ids, ds, s, uni_p, beta):
    num = beta * uni_p
    den = beta
    for h in range(ids.shape[0]):
        i = ids[h]
        if i < 0:
            continue
        r = 1.0 - ds[h] / 4096.0
        if r <= 0.0:
            continue
        r = r * r
        conf = (right[lvl, i] + 1.0) / (right[lvl, i] + wrong[lvl, i] + 2.0)
        a = r * conf
        tot = 0.0
        c = 0.0
        for k in range(TOP):
            tot += cnt[lvl, i, k]
            if sym[lvl, i, k] == s:
                c = cnt[lvl, i, k]
        if tot > 0:
            num += a * c / tot
            den += a
    return num / den


@nb.njit
def run(tokens, mask, start, end, learn, mode, packed, bits, tb,
        keys, sym, cnt, right, wrong, uses, last, src, ldst, lw, n, cap,
        heads, nxt, pos, stamp, qid, ctype, logw, uni, params, stats):
    """One pass over tokens[start:end]. learn=1: wake phase (writes). learn=0: frozen evaluation.
    params: m, per_table, probes, theta_near, tau_low, tau_high, eta, beta, fixed_share, hit_ctx
      fixed_share > 0: after each Hedge step give every level that share back (keeps levels from dying)
      hit_ctx = 1: the Hedge context also says which level is the deepest with a close tile (d < theta_near/2)
    stats:  [bits_all, n_all, bits_masked, n_masked, new_tiles, hebbian, rewards, full]"""
    m = int(params[0]); per_table = int(params[1]); probes = int(params[2])
    theta_near = params[3]; tau_low = params[4]; tau_high = params[5]; eta = params[6]; beta = params[7]
    share = params[8]; hit_ctx = int(params[9])
    V = uni.shape[0]
    acc = np.zeros(D, np.int32)
    bag = np.zeros(D, np.int32)
    key = np.zeros(W, np.uint64)
    keys_t = np.zeros((L, W), np.uint64)
    ids = np.zeros((L, m), np.int64)
    ds = np.zeros((L, m), np.int64)
    pL = np.zeros(L)
    prev = np.full(L, -1, np.int64)
    first = max(start, 48)
    for i in range(first - 48, first):  # warm the bag
        add_perm_into(bag, bits, tokens[i], 0, 1)
    uni_tot = uni.sum()
    for t in range(first, end):
        s = tokens[t]
        c = ctype[tokens[t - 1]]
        uni_p = uni[s] / uni_tot
        for lv in range(L):
            encode(tokens, t, lv, mode, packed, bits, tb, acc, bag, key)
            keys_t[lv, :] = key
            nearest(keys, heads, nxt, pos, stamp, qid, lv, key, m, per_table, probes, ids[lv], ds[lv])
            pL[lv] = level_prob(sym, cnt, right, wrong, lv, ids[lv], ds[lv], s, uni_p, beta)
        if hit_ctx:
            deep = 0
            for lv in range(3):
                if ds[lv, 0] < theta_near / 2:
                    deep = lv + 1
            c = c * 4 + deep
        # Hedge mixture, weights per context type, kept in log2
        mx = logw[c, 0]
        for lv in range(1, L):
            mx = max(mx, logw[c, lv])
        num = 0.0; den = 0.0
        for lv in range(L):
            w = 2.0 ** (logw[c, lv] - mx)
            num += w * pL[lv]; den += w
        p = num / den
        surprise = -np.log2(p)
        stats[0] += surprise; stats[1] += 1
        if mask[t]:
            stats[2] += surprise; stats[3] += 1
        if learn:
            for lv in range(L):
                logw[c, lv] -= eta * (-np.log2(pL[lv]))
            mx = logw[c, 0]
            for lv in range(1, L):
                mx = max(mx, logw[c, lv])
            for lv in range(L):
                logw[c, lv] -= mx
            if share > 0:
                tot = 0.0
                for lv in range(L):
                    tot += 2.0 ** logw[c, lv]
                for lv in range(L):
                    logw[c, lv] = np.log2((1 - share) * (2.0 ** logw[c, lv]) / tot + share / L)
            for lv in range(L):
                best = ids[lv, 0]
                d = ds[lv, 0]
                if best >= 0:
                    # bookkeeping for "độ tin": did this tile's top symbol match?
                    top = 0
                    for k in range(1, TOP):
                        if cnt[lv, best, k] > cnt[lv, best, top]:
                            top = k
                    if sym[lv, best, top] == s:
                        right[lv, best] += 1
                    else:
                        wrong[lv, best] += 1
                    uses[lv, best] += 1
                    last[lv, best] = t
                if surprise < tau_low and best >= 0 and d < theta_near:
                    stats[6] += 1                                   # confident and right: only trust goes up
                elif best >= 0 and d < theta_near:
                    add_count(sym, cnt, lv, best, s, 1.0 - d / D)   # Hebbian, weighted by similarity
                    stats[5] += 1
                elif surprise > tau_high:
                    i = insert(keys, heads, nxt, pos, n, lv, keys_t[lv], cap)
                    if i >= 0:
                        sym[lv, i, 0] = s; cnt[lv, i, 0] = 1.0; src[lv, i] = t; last[lv, i] = t
                        best = i
                        stats[4] += 1
                    else:
                        stats[7] = 1
                        best = -1
                else:
                    best = -1 if d >= theta_near else best
                if best >= 0 and prev[lv] >= 0:
                    link(ldst, lw, lv, prev[lv], best)
                prev[lv] = best
            uni[s] += 1.0
            uni_tot += 1.0
        # slide the bag (level 3)
        add_perm_into(bag, bits, tokens[t], 0, 1)
        add_perm_into(bag, bits, tokens[t - 48], 0, -1)
    return stats
