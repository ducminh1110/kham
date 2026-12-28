"""Human-worded function tasks from APPS (MIT; Codewars-style call-based problems), for screening and for learning
choice from human text (D-021/D-027). Skips LeetCode-style class problems (LeetCode solution repos are in the store).
>= 4 test cases with JSON-simple values: 3 visible, the rest hidden. Split by id hash: apps_dev / apps_confirm.
usage: apps_build.py APPS_DIR OUT_DIR"""
import json, sys, re, hashlib
from pathlib import Path
def simple(v, d=0):
    # small values only: huge ints / long strings make C-level work (pow, repeat) that per-task timers cannot stop
    if d > 4: return False
    if isinstance(v, bool) or v is None: return True
    if isinstance(v, int): return abs(v) <= 10 ** 5
    if isinstance(v, float): return abs(v) <= 1e5
    if isinstance(v, str): return len(v) <= 200
    if isinstance(v, list): return len(v) <= 60 and all(simple(x, d + 1) for x in v)
    return False
rows = {"dev": [], "confirm": []}; seen = set()
for f in ("train", "test"):
    for l in open(Path(sys.argv[1]) / f"{f}.jsonl"):
        t = json.loads(l)
        if t["difficulty"] not in ("introductory", "interview") or "class Solution" in (t.get("starter_code") or ""):
            continue
        try:
            io = json.loads(t["input_output"])
        except Exception:
            continue
        if "fn_name" not in io: continue
        cases = []
        for a, o in zip(io["inputs"], io["outputs"]):
            if isinstance(o, list) and len(o) == 1: o = o[0]
            if isinstance(a, list) and simple(a) and simple(o) and len(json.dumps([a, o])) < 2000:
                cases.append([a, o])
        if len(cases) < 4 or len({len(a) for a, _ in cases}) != 1: continue
        q = re.sub(r"```.*?```", " ", t["question"], flags=re.S)
        words = q.split()[:150]
        key = " ".join(words[:40])
        if key in seen: continue
        seen.add(key)
        tid = f"apps/{f}{t['id']}"
        half = "dev" if int(hashlib.sha1(tid.encode()).hexdigest(), 16) % 2 == 0 else "confirm"
        rows[half].append(dict(task_id=tid, src="apps/" + str(t["id"]), own="", kinds=[type(v).__name__ for v in cases[0][0]],
                               words=words + ["function", io["fn_name"]], examples=cases[:3], hidden=cases[3:]))
for h, R in rows.items():
    with open(Path(sys.argv[2]) / f"apps_{h}.jsonl", "w") as g:
        for r in R: g.write(json.dumps(r) + "\n")
    print(h, len(R), "tasks, median hidden", sorted(len(r["hidden"]) for r in R)[len(R) // 2])
