"""M-A (D-026, agent 6 doc 5 §3): element-level deduction for list -> list tasks.
map:    one list parameter p and an output list of the same length in every example -> per-position pairs
        (p[i], scalars) -> out[i] become many small examples for the expression search; answer [e for v in p].
filter: the output is a subsequence of p -> keep/drop labels decided only where EVERY feasible alignment agrees
        (prefix/suffix feasibility tables, O(n·m)); a value-only predicate must treat equal values alike, else the
        filter hypothesis is dropped (no fake labels); answer [v for v in p if g].
Candidates are checked on the full visible examples before they are returned."""
import copy


def forced_labels(xs, ys):
    """keep/drop per position of xs for subsequence ys: True/False when all alignments agree, None when free;
    returns None if ys is not a subsequence of xs."""
    n, m = len(xs), len(ys)
    eq = lambda a, b: repr(a) == repr(b)
    # F[i][j]: xs[:i] can produce ys[:j];  B[i][j]: xs[i:] can produce ys[j:]
    F = [[False] * (m + 1) for _ in range(n + 1)]; F[0][0] = True
    for i in range(n):
        for j in range(m + 1):
            if F[i][j]:
                F[i + 1][j] = True
                if j < m and eq(xs[i], ys[j]):
                    F[i + 1][j + 1] = True
    if not F[n][m]:
        return None
    B = [[False] * (m + 1) for _ in range(n + 1)]; B[n][m] = True
    for i in range(n - 1, -1, -1):
        for j in range(m, -1, -1):
            B[i][j] = B[i + 1][j] or (j < m and eq(xs[i], ys[j]) and B[i + 1][j + 1])
    lab = []
    for i in range(n):
        keep = any(F[i][j] and j < m and eq(xs[i], ys[j]) and B[i + 1][j + 1] for j in range(m))
        drop = any(F[i][j] and B[i + 1][j] for j in range(m + 1))
        lab.append(True if keep and not drop else False if drop and not keep else None)
    return lab


def _run(expr, params, args, G):
    try:
        g = dict(G); g.update(dict(zip(params, copy.deepcopy(list(args)))))
        return eval(expr, g)
    except BaseException:
        return "__ERR__"


def _check(expr, params, ex, G):
    return all(repr(_run(expr, params, a, G)) == repr(o) for a, o in ex)


def candidates(params, ex, search, budget, max_exprs, G):
    """search(params, ex, budget, max_exprs, k) -> matching expressions (m2search.search)."""
    out = []
    if not ex or not all(isinstance(o, (list, tuple)) for _, o in ex):
        return out
    for pi, p in enumerate(params):
        if not all(isinstance(a[pi], (list, tuple)) for a, _ in ex):
            continue
        others = [q for j, q in enumerate(params) if j != pi]
        wrap = (lambda s: f"tuple({s})") if all(isinstance(o, tuple) for _, o in ex) else (lambda s: s)
        sub = ["v"] + others
        # map
        if all(len(a[pi]) == len(o) for a, o in ex):
            el = {}
            for a, o in ex:
                rest = [a[j] for j in range(len(params)) if j != pi]
                for x, y in zip(a[pi], o):
                    el[repr((x, *rest))] = ((x, *rest), y)
            el = list(el.values())
            if len(el) >= 3 and not all(repr(x[0][0]) == repr(x[1]) for x in el):
                try:
                    for e in search(sub, el, budget, max_exprs, k=3):
                        c = wrap(f"[{e} for v in {p}]")
                        if _check(c, params, ex, G):
                            out.append(("map", c)); break
                except BaseException:
                    pass
        # filter
        labs = []
        ok = True
        for a, o in ex:
            lb = forced_labels(list(a[pi]), list(o))
            if lb is None:
                ok = False; break
            labs.append(lb)
        if ok and any(len(o) < len(a[pi]) for a, o in ex):
            byval = {}
            for (a, _), lb in zip(ex, labs):
                for x, l in zip(a[pi], lb):
                    if l is not None:
                        byval.setdefault(repr((x, *[a[j] for j in range(len(params)) if j != pi])), set()).add(l)
            if all(len(s) == 1 for s in byval.values()):
                el = {}
                for (a, _), lb in zip(ex, labs):
                    rest = [a[j] for j in range(len(params)) if j != pi]
                    for x, l in zip(a[pi], lb):
                        k = repr((x, *rest))
                        if l is None and k in byval:
                            l = next(iter(byval[k]))
                        if l is not None:
                            el[k] = ((x, *rest), l)
                el = list(el.values())
                if len(el) >= 3 and len({y for _, y in el}) == 2:
                    try:
                        for g in search(sub, el, budget, max_exprs, k=3):
                            c = wrap(f"[v for v in {p} if {g}]")
                            if _check(c, params, ex, G):
                                out.append(("filter", c)); break
                    except BaseException:
                        pass
    return out


if __name__ == "__main__":
    assert forced_labels([2, 2, 3], [2, 3]) == [None, None, True]
    assert forced_labels([1, 2, 3, 4], [2, 4]) == [False, True, False, True]
    assert forced_labels([1, 2], [3]) is None
    assert forced_labels([5, 1, 5], [5]) == [None, False, None]
    print("ok")
