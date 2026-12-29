import sys; sys.path.insert(0, "/home/ubuntu/minichat/kham")
"""Reasoning Gym reading v3 (R-0142): before template slots, two generic span rules —
an arithmetic expression (numbers or 0x-hex joined by + - * / << >> with optional parentheses) is ONE string slot,
and a comma-separated run of >= 3 numbers is ONE list slot. Quoted text stays one slot (v2). No per-task code."""
import collections, json, re
import rg_dream1 as V1

NUM = r"(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)"
_EX = re.compile(r"(?:<<|>>|[-+*/()]|[ \t]|%s)+" % NUM)


class _Expr:
    """maximal run of numbers / operators / parentheses with >= 2 numbers and >= 1 binary operator"""
    def finditer(self, q):
        for m in _EX.finditer(q):
            t = m.group(0)
            if len(re.findall(NUM, t)) >= 2 and re.search(r"%s\s*\)*\s*(?:<<|>>|[-+*/])" % NUM, t):
                yield _M(m, t)


class _M:
    def __init__(self, m, t):
        lead = len(t) - len(t.lstrip()); self._s = m.start() + lead; self._t = t.strip()
    def start(self): return self._s
    def end(self): return self._s + len(self._t)
    def group(self, i=0): return self._t


EXPR = _Expr()
NLIST = re.compile(r"-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){2,}")
SPANS = [(V1.QUOTED, lambda m: m.group(1) if m.group(1) is not None else m.group(2)),
         (EXPR, lambda m: re.sub(r"\s+", " ", m.group(0).strip())),
         (NLIST, lambda m: [float(p) if "." in p else int(p) for p in re.split(r"\s*,\s*", m.group(0))])]


def slots_of(q, tmpl):
    hits = []
    for rx, f in SPANS:
        for m in rx.finditer(q):
            if not any(m.start() < e and s < m.end() for s, e, _ in hits):
                hits.append((m.start(), m.end(), f(m)))
    hits.sort(key=lambda h: h[0])
    out, pos = [], 0
    for s, e, v in hits:
        out += V1._slots_plain(q[pos:s], tmpl); out.append(v); pos = e
    return out + V1._slots_plain(q[pos:], tmpl)


if __name__ == "__main__":
    T = V1.templates("/mnt/data/kham/rg/train_md.jsonl")
    g = collections.defaultdict(list)
    for l in open("/mnt/data/kham/rg/train_md.jsonl"):
        x = json.loads(l); s = slots_of(x["question"], T[x["task"]])
        if 1 <= len(s) <= 4:
            g[(x["task"], tuple(V1.kind(v) for v in s))].append((x, s))
    n = 0
    with open("/mnt/data/kham/m2/rg_read3md.jsonl", "w") as f:
        for (task, ks), items in sorted(g.items()):
            if len(items) < 20:
                continue
            words = sorted(T[task], key=lambda w: items[0][0]["question"].find(w))
            words = [w for w in words if w.isalpha()]
            ex = [[s, V1.ans(x["answer"])] for x, s in items[:66]]
            f.write(json.dumps({"task_id": "rgR/%s/%s" % (task, "-".join(ks)), "src": "rg", "own": "", "kinds": list(ks),
                                "words": words, "examples": ex[:6], "hidden": ex[6:]}) + "\n"); n += 1
    print(n, "tasks")
