"""0b part 2 (D-027): full-MBPP tasks (CC BY 4.0) that are NOT in MbppPlus, as a same-style screening set.
Validation only: never training, tiles, plans or per-task rules. 1 visible assert (like MbppPlus prompts), the
other asserts hidden. Split by task-id hash into dev / confirm (confirm locked).
usage: ob_mbpp.py MBPP.jsonl MBPPPLUS.jsonl OUT_DIR"""
import json, sys, ast, hashlib
from pathlib import Path
plus = {int(json.loads(l)["task_id"].split("/")[1]) for l in open(sys.argv[2])}
rows = {"dev": [], "confirm": []}; skip = 0
for l in open(sys.argv[1]):
    t = json.loads(l)
    if t["task_id"] in plus: continue
    cases = []; name = None
    try:
        for a in t["test_list"]:
            node = ast.parse(a.strip()).body[0]
            assert isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
            call, rhs = node.test.left, node.test.comparators[0]
            assert isinstance(node.test.ops[0], ast.Eq) and isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            name = call.func.id
            args = [ast.literal_eval(x) for x in call.args]; exp = ast.literal_eval(rhs)
            assert not call.keywords
            json.dumps([args, exp])
            cases.append([args, exp])
    except Exception:
        skip += 1; continue
    if len(cases) < 2: skip += 1; continue
    tid = f"obm/{t['task_id']}"
    half = "dev" if int(hashlib.sha1(tid.encode()).hexdigest(), 16) % 2 == 0 else "confirm"
    words = t["text"].split() + [t["test_list"][0]]   # prompt = description + one visible assert, as in MbppPlus
    rows[half].append(dict(task_id=tid, src="mbpp-full/" + str(t["task_id"]), own=name,
                           kinds=str([type(v).__name__ for v in cases[0][0]]), words=words, examples=cases[:1], hidden=cases[1:]))
for h, R in rows.items():
    with open(Path(sys.argv[3]) / f"obm_{h}.jsonl", "w") as g:
        for r in R: g.write(json.dumps(r) + "\n")
    print(h, len(R))
print("skipped", skip)
