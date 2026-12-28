"""M-C (D-026): spec-anchored repair of the chosen tile. Only edits that the task text names explicitly:
 - comparator inclusiveness: "at least / at most / or equal / not less than / no more than / inclusive" vs
   "strictly / exceeds / more than / less than" (without "or equal");
 - an integer written in the description replacing a different small literal in the code.
One site per candidate edit; an edit is kept only if the edited tile still fits every visible example and
behaves differently from the original somewhere (else it changes nothing). Edited tiles run in a forked child
with a memory cap and timeout (the caller runs inside bwrap)."""
import ast, copy, json, os, re, signal

INCL = re.compile(r"\b(at least|at most|or equal|or equals|not less than|not more than|no more than|no less than|"
                  r"inclusive|up to and including|minimum of|maximum of)\b", re.I)
STRICT = re.compile(r"\b(strictly|exceeds?|exceeding)\b", re.I)
SWAP_TO_INCL = {ast.Gt: ast.GtE, ast.Lt: ast.LtE}
SWAP_TO_STRICT = {ast.GtE: ast.Gt, ast.LtE: ast.Lt}


def anchors(text):
    t = " ".join(l for l in text.split("\n") if not re.search(r"assert|>>>|==", l))
    incl, strict = bool(INCL.search(t)), bool(STRICT.search(t))
    nums = [int(m.group(1)) for m in re.finditer(r"(?<![\w.])(\d{1,4})(?![\w.])", t)]
    return incl and not strict, strict and not incl, sorted(set(nums))


def edits(code, text):
    to_incl, to_strict, nums = anchors(text)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []
    cmps = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    for ci, c in enumerate(cmps):
        for oi, op in enumerate(c.ops):
            table = SWAP_TO_INCL if to_incl else SWAP_TO_STRICT if to_strict else {}
            if type(op) in table:
                t2 = copy.deepcopy(tree)
                c2 = [n for n in ast.walk(t2) if isinstance(n, ast.Compare)][ci]
                c2.ops[oi] = table[type(op)]()
                out.append(("cmp", ast.unparse(t2)))
    if nums:
        lits = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int and 2 <= n.value <= 1000]
        for li, n in enumerate(lits):
            if n.value in nums:
                continue
            for k in nums:
                if k < 2:
                    continue
                t2 = copy.deepcopy(tree)
                [m for m in ast.walk(t2) if isinstance(m, ast.Constant) and type(m.value) is int and 2 <= m.value <= 1000][li].value = k
                out.append(("const", ast.unparse(t2)))
    return out[:12]


def run(code, inputs, timeout=2):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid()
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)); signal.alarm(timeout + 1)
        res = []
        try:
            g = {}; exec("import math, collections, functools, itertools, re, string, operator, heapq, bisect\n" + code, g)
            f = g["_tile"]
            for a in inputs:
                try:
                    res.append(repr(f(*copy.deepcopy(list(a))))[:300])
                except BaseException:
                    res.append("ERR")
        except BaseException:
            res = ["ERR"] * len(inputs)
        os.write(w, json.dumps(res).encode()); os._exit(0)
    os.close(w); buf = b""
    while True:
        c = os.read(r, 1 << 16)
        if not c:
            break
        buf += c
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass
    os.close(r); os.waitpid(pid, 0)
    try:
        return json.loads(buf)
    except ValueError:
        return None


def repair(code, text, ex, probe_inputs):
    """-> (kind, new_code) or None."""
    cands = edits(code, text)
    if not cands:
        return None
    want = [repr(o)[:300] for _, o in ex]
    base = run(code, probe_inputs) if probe_inputs else None
    for kind, c in cands:
        got = run(c, [a for a, _ in ex])
        if got != want:
            continue
        if probe_inputs and base is not None and run(c, probe_inputs) == base:
            continue
        return kind, c
    return None


if __name__ == "__main__":
    code = "def _tile(a, n):\n    return [x for x in a if x > n]"
    print(edits(code, "Return the items that are at least n"))
    print(repair(code, "Return the items that are at least n", [(([1, 5, 9], 4), [5, 9])], [([4, 5], 4)]))
