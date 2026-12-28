"""Reasoning Gym → KHẢM dream tasks (R-0137b). Each (task, slot count) group of TRAIN items becomes one task:
words = the question with numbers removed, examples = 6 train items, hidden = 60 more train items. The eval
split (seed 1) is never shown to the search; rg_eval.py applies the found programs to it and asks
reasoning_gym's verifier. Slots v1: numbers in order (a trailing sentence period is not a decimal point)."""
import collections, json, re

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
WRD = re.compile(r"[A-Za-z]+")


def slots(q):
    return [float(x) if "." in x else int(x) for x in NUM.findall(q)]


def ans(a):
    a = a.strip()
    for t in (int, float):
        try:
            return t(a)
        except ValueError:
            pass
    return a


if __name__ == "__main__":
    g = collections.defaultdict(list)
    for l in open("/mnt/data/kham/rg/train.jsonl"):
        x = json.loads(l); s = slots(x["question"])
        if 1 <= len(s) <= 4:
            g[(x["task"], len(s))].append((x, s))
    n = 0
    with open("/mnt/data/kham/m2/rg_dream.jsonl", "w") as f:
        for (task, k), items in sorted(g.items()):
            if len(items) < 20:
                continue
            words = WRD.findall(items[0][0]["question"])
            ex = [[s, ans(x["answer"])] for x, s in items[:66]]
            kinds = ["float" if isinstance(v, float) else "int" for v in items[0][1]]
            f.write(json.dumps({"task_id": "rg/%s/%d" % (task, k), "src": "rg", "own": "", "kinds": kinds, "words": words,
                                "examples": ex[:6], "hidden": ex[6:]}) + "\n"); n += 1
    print(n, "tasks")
