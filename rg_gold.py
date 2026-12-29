"""A6 #10 gold-field test on Reasoning Gym (D-026): does reading or solving limit KHAM-KL?
Arm G gives the solver the generator's own fields (metadata) that are stated in the question: a field is kept only if
its value appears in the question text (scalars; every element of a list; every key and value of a dict) and is not
the answer, so derived fields (result, sorted words, rotation, ...) never leak. Same items, same answer typing as
reading v1 (rg_dream1, R-0138). Writes rg_gold.jsonl (arm G); arm R is rg_dream2.jsonl."""
import collections, json, sys
sys.path.insert(0, "/home/ubuntu/minichat/kham")
from rg_dream1 import ans, kind

SKIP = {"source_dataset", "source_index", "difficulty"}


def _pos(e, q, start=0):
    """Position of e in q as a whole token (numbers not inside longer numbers, words not inside words), else -1."""
    import re
    m = re.compile(r"(?<![\w.])" + re.escape(str(e)) + r"(?![\w])").search(q, start)
    return m.start() if m else -1


def stated(v, q):
    """Stated = every part occurs in the question as a whole token, list elements in the same order."""
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float, str)):
        return len(str(v)) > 0 and _pos(v, q) >= 0
    if isinstance(v, list):
        if not 0 < len(v) <= 40 or not all(isinstance(e, (int, float, str)) for e in v):
            return False
        at = 0
        for e in v:
            p = _pos(e, q, at)
            if p < 0:
                return False
            at = p + 1
        return True
    if isinstance(v, dict):
        return 0 < len(v) <= 20 and all(_pos(k, q) >= 0 and _pos(e, q) >= 0 for k, e in v.items())
    return False


def gold(x):
    q, a = x["question"], x["answer"].strip()
    md = (x.get("entry") or {}).get("metadata") or {}
    fs = []
    for k, v in md.items():
        if k in SKIP or not stated(v, q) or str(v).strip() == a:
            continue
        first = q.find(str(v)) if not isinstance(v, (list, dict)) else min(q.find(str(e)) for e in (v if isinstance(v, list) else v.keys()))
        fs.append((first, k, v))
    fs.sort()
    return [v for _, _, v in fs], [k for _, k, _ in fs]


g = collections.defaultdict(list)
for l in open("/mnt/data/kham/rg/train_md.jsonl"):
    x = json.loads(l); vals, names = gold(x)
    if 1 <= len(vals) <= 4:
        g[(x["task"], tuple(names), tuple(kind(v) for v in vals))].append((x, vals))
n = 0
with open("/mnt/data/kham/m2/rg_gold.jsonl", "w") as f:
    for (task, names, ks), items in sorted(g.items()):
        if len(items) < 20:
            continue
        ex = [[s, ans(x["answer"])] for x, s in items[:66]]
        words = [w for nm in names for w in nm.split("_")] + task.split("_")
        f.write(json.dumps({"task_id": "rgG/%s/%s" % (task, "-".join(names)), "src": "rg", "own": "", "kinds": list(ks),
                            "words": words, "examples": ex[:6], "hidden": ex[6:]}, default=str) + "\n"); n += 1
print(n, "tasks,", len({k[0] for k, v in g.items() if len(v) >= 20}), "task types")
