"""Reasoning Gym → KHẢM dream tasks, reading v1 (R-0138): template induction instead of fixed number slots.
For each task type, tokens that occur in >= 90% of its training questions form the template; each maximal run of
other tokens is a slot. A slot is an int/float if it is one number, a list if it is a comma-separated run, else a
string. Answers: Python literal if it parses, else number, else string. Generic, no per-task code."""
import ast, collections, json, re

TOK = re.compile(r"-?\d+(?:\.\d+)?|\w+|[^\w\s]")


def toks(q):
    return TOK.findall(q)


def typed(span):
    s = " ".join(span)
    if len(span) == 1 and re.fullmatch(r"-?\d+", span[0]):
        return int(span[0])
    if len(span) == 1 and re.fullmatch(r"-?\d+\.\d+", span[0]):
        return float(span[0])
    if "," in span:
        parts = [p.strip() for p in " ".join(span).split(",") if p.strip()]
        if len(parts) >= 2:
            return [typed(p.split()) if len(p.split()) == 1 else p for p in parts]
    return s.replace(" ' ", "'").replace(' " ', '"')


QUOTED = re.compile(r'"([^"]*)"|\'([^\']{2,})\'')


def slots_of(q, tmpl):
    """v2: a quoted span is always one string slot (never split by template words)."""
    out, cur = [], []
    pos = 0
    for m in QUOTED.finditer(q):
        out_part = _slots_plain(q[pos:m.start()], tmpl)
        out += out_part
        out.append(m.group(1) if m.group(1) is not None else m.group(2))
        pos = m.end()
    return out + _slots_plain(q[pos:], tmpl)


def _slots_plain(q, tmpl):
    t = toks(q); out, cur = [], []
    for w in t:
        if w in tmpl:
            if cur:
                out.append(typed(cur)); cur = []
        else:
            cur.append(w)
    if cur:
        out.append(typed(cur))
    return out


def ans(a):
    a = a.strip()
    try:
        return ast.literal_eval(a)
    except Exception:
        return a


def templates(path):
    by = collections.defaultdict(list)
    for l in open(path):
        x = json.loads(l); by[x["task"]].append(x)
    T = {}
    for task, xs in by.items():
        df = collections.Counter()
        for x in xs:
            df.update(set(toks(x["question"])))
        T[task] = {w for w, c in df.items() if c >= 0.9 * len(xs)}
    return T


def kind(v):
    return type(v).__name__


if __name__ == "__main__":
    T = templates("/mnt/data/kham/rg/train.jsonl")
    json.dump({k: sorted(v) for k, v in T.items()}, open("/mnt/data/kham/rg/templates_v1.json", "w"))
    g = collections.defaultdict(list)
    for l in open("/mnt/data/kham/rg/train.jsonl"):
        x = json.loads(l); s = slots_of(x["question"], T[x["task"]])
        if 1 <= len(s) <= 4:
            g[(x["task"], tuple(kind(v) for v in s))].append((x, s))
    n = 0
    with open("/mnt/data/kham/m2/rg_dream2.jsonl", "w") as f:
        for (task, ks), items in sorted(g.items()):
            if len(items) < 20:
                continue
            words = sorted(T[task], key=lambda w: items[0][0]["question"].find(w))
            words = [w for w in words if w.isalpha()]
            ex = [[s, ans(x["answer"])] for x, s in items[:66]]
            f.write(json.dumps({"task_id": "rg2/%s/%s" % (task, "-".join(ks)), "src": "rg", "own": "", "kinds": list(ks),
                                "words": words, "examples": ex[:6], "hidden": ex[6:]}) + "\n"); n += 1
    print(n, "tasks")
