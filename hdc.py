"""Shared HDC fallback kernels for X1b/X1c (weighted bundle keys, 64×12-bit LSH, 1024-bit sketch filter).
Flat store: keys (C, W), sk (C, SK), nxt (T, C), sym/cnt (1, C, TOP), right/wrong (C,); level lv owns [lo[lv], hi[lv]).
"""
import numpy as np
import numba as nb
from core import D, W, TOP, add_perm_into, pack_majority, lsh_bucket, add_count, hamming, pc

L = 3
WIN = np.array([4, 12, 48], np.int64)
V = 8192
SK = 16  # sketch = first 16 words (1024 bits) of each key


@nb.njit
def encode(tokens, t, lv, bits, tb, acc, bag, key):
    if lv == 2:
        pack_majority(bag, tb, key)
        return
    for j in range(D):
        acc[j] = 0
    w = WIN[lv]
    for i in range(w):
        add_perm_into(acc, bits, tokens[t - 1 - i], i, w - i)
    pack_majority(acc, tb, key)


@nb.njit
def lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist):
    # keys (C, W), sk (C, SK), nxt (T, C): one flat store, each level owns a fixed index range
    """Top-m by full distance among the `short` best candidates by sketch distance."""
    m = ids.shape[0]
    for j in range(short):
        cid[j] = -1; cdist[j] = 1 << 30
    nbm = heads.shape[2] - 1
    for t in range(heads.shape[1]):
        b = lsh_bucket(key, pos, lv, t, nbm)
        i = heads[lv, t, b]
        seen = 0
        while i >= 0 and seen < per_table:
            seen += 1
            d = 0
            for w in range(SK):
                d += pc(key[w] ^ sk[i, w])
            if d < cdist[short - 1]:
                dup = False
                for j in range(short):
                    if cid[j] == i:
                        dup = True
                        break
                if not dup:
                    k = short - 1
                    while k > 0 and cdist[k - 1] > d:
                        cdist[k] = cdist[k - 1]; cid[k] = cid[k - 1]; k -= 1
                    cdist[k] = d; cid[k] = i
            i = nxt[t, i]
    for j in range(m):
        ids[j] = -1; ds[j] = 1 << 30
    for j in range(short):
        i = cid[j]
        if i < 0:
            break
        d = hamming(key, keys[i])
        if d < ds[m - 1]:
            k = m - 1
            while k > 0 and ds[k - 1] > d:
                ds[k] = ds[k - 1]; ids[k] = ids[k - 1]; k -= 1
            ds[k] = d; ids[k] = i


@nb.njit
def evidence(sym, cnt, right, wrong, lv, ids, ds, s, reach):
    num = 0.0; den = 0.0
    for h in range(ids.shape[0]):
        i = ids[h]
        if i < 0 or ds[h] >= reach:
            continue
        r = 1.0 - ds[h] / reach
        r = r * r * (right[i] + 1.0) / (right[i] + wrong[i] + 2.0)
        tot = 0.0; c = 0.0
        for k in range(TOP):
            tot += cnt[0, i, k]
            if sym[0, i, k] == s:
                c = cnt[0, i, k]
        if tot > 0:
            num += r * c / tot
            den += r
    return num, den


@nb.njit
def insert2(keys, sk, heads, nxt, pos, n, lv, key, hi):
    i = n[lv]
    if i >= hi[lv]:
        return -1
    keys[i, :] = key
    sk[i, :] = key[:SK]
    nbm = heads.shape[2] - 1
    for t in range(heads.shape[1]):
        b = lsh_bucket(key, pos, lv, t, nbm)
        nxt[t, i] = heads[lv, t, b]
        heads[lv, t, b] = i
    n[lv] = i + 1
    return i


@nb.njit(parallel=True)
def wake_levels(tokens, a, b, bits, tb, keys, sk, sym, cnt, right, wrong, n, hi, heads, nxt, pos, params, stats):
    """Wake phase over tokens[a:b]. The levels have separate stores, so each level runs on its own core."""
    per_table = int(params[0]); theta = params[1]; reach = params[2]; short = int(params[3])
    for lv in nb.prange(L):
        acc = np.zeros(D, np.int32); bag = np.zeros(D, np.int32); key = np.zeros(W, np.uint64)
        ids = np.zeros(8, np.int64); ds = np.zeros(8, np.int64)
        cid = np.zeros(short, np.int64); cdist = np.zeros(short, np.int64)
        if lv == 2:
            for i in range(a - 48, a):
                add_perm_into(bag, bits, tokens[i], 0, 1)
        for t in range(a, b):
            s = tokens[t]
            encode(tokens, t, lv, bits, tb, acc, bag, key)
            lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist)
            num, den = evidence(sym, cnt, right, wrong, lv, ids, ds, s, reach)
            best = ids[0]
            if best >= 0:
                top = 0
                for k in range(1, TOP):
                    if cnt[0, best, k] > cnt[0, best, top]:
                        top = k
                if sym[0, best, top] == s:
                    right[best] += 1
                else:
                    wrong[best] += 1
            if best >= 0 and ds[0] < theta:
                add_count(sym, cnt, 0, best, s, 1.0 - ds[0] / D)
                stats[lv, 1] += 1
            else:
                p = num / den if den > 0 else 0.0
                if p < 2.0 ** -6:
                    i = insert2(keys, sk, heads, nxt, pos, n, lv, key, hi)
                    if i >= 0:
                        sym[0, i, 0] = s; cnt[0, i, 0] = 1.0
                        stats[lv, 0] += 1
            if lv == 2:
                add_perm_into(bag, bits, tokens[t], 0, 1)
                add_perm_into(bag, bits, tokens[t - 48], 0, -1)


@nb.njit(parallel=True)
def score(tokens, positions, bits, tb, keys, sk, sym, cnt, right, wrong, heads, nxt, pos, params, out_num, out_den, out_d):
    """Frozen evidence at each position for every level; positions spread over the cores."""
    per_table = int(params[0]); reach = params[2]; short = int(params[3])
    N = positions.shape[0]
    CH = 256
    for c in nb.prange((N + CH - 1) // CH):
        acc = np.zeros(D, np.int32); bag = np.zeros(D, np.int32); key = np.zeros(W, np.uint64)
        ids = np.zeros(8, np.int64); ds = np.zeros(8, np.int64)
        cid = np.zeros(short, np.int64); cdist = np.zeros(short, np.int64)
        for q in range(c * CH, min(N, (c + 1) * CH)):
            t = positions[q]
            for j in range(D):
                bag[j] = 0
            for i in range(t - 48, t):
                add_perm_into(bag, bits, tokens[i], 0, 1)
            for lv in range(L):
                encode(tokens, t, lv, bits, tb, acc, bag, key)
                lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist)
                num, den = evidence(sym, cnt, right, wrong, lv, ids, ds, tokens[t], reach)
                out_num[q, lv] = num; out_den[q, lv] = den; out_d[q, lv] = ds[0]



@nb.njit(parallel=True)
def wake_levels_out(tokens, a, b, bits, tb, keys, sk, sym, cnt, right, wrong, n, hi, heads, nxt, pos, params, stats, out_num, out_den):
    """Same as wake_levels, and records the evidence each level had for the true token BEFORE writing it."""
    per_table = int(params[0]); theta = params[1]; reach = params[2]; short = int(params[3])
    for lv in nb.prange(L):
        acc = np.zeros(D, np.int32); bag = np.zeros(D, np.int32); key = np.zeros(W, np.uint64)
        ids = np.zeros(8, np.int64); ds = np.zeros(8, np.int64)
        cid = np.zeros(short, np.int64); cdist = np.zeros(short, np.int64)
        if lv == 2:
            for i in range(a - 48, a):
                add_perm_into(bag, bits, tokens[i], 0, 1)
        for t in range(a, b):
            s = tokens[t]
            encode(tokens, t, lv, bits, tb, acc, bag, key)
            lookup(keys, sk, heads, nxt, pos, lv, key, per_table, short, ids, ds, cid, cdist)
            num, den = evidence(sym, cnt, right, wrong, lv, ids, ds, s, reach)
            out_num[t - a, lv] = num; out_den[t - a, lv] = den
            best = ids[0]
            if best >= 0:
                top = 0
                for k in range(1, TOP):
                    if cnt[0, best, k] > cnt[0, best, top]:
                        top = k
                if sym[0, best, top] == s:
                    right[best] += 1
                else:
                    wrong[best] += 1
            if best >= 0 and ds[0] < theta:
                add_count(sym, cnt, 0, best, s, 1.0 - ds[0] / D)
                stats[lv, 1] += 1
            else:
                p = num / den if den > 0 else 0.0
                if p < 2.0 ** -6:
                    i = insert2(keys, sk, heads, nxt, pos, n, lv, key, hi)
                    if i >= 0:
                        sym[0, i, 0] = s; cnt[0, i, 0] = 1.0
                        stats[lv, 0] += 1
            if lv == 2:
                add_perm_into(bag, bits, tokens[t], 0, 1)
                add_perm_into(bag, bits, tokens[t - 48], 0, -1)


