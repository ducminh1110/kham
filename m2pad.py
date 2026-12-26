"""EvalPlus scores only complete sample files. Fill tasks outside the chosen half with a constant stub
(def f(*a, **k): return None) so that the harness runs; scores are then read per half from the per-task results.
A stub carries no information about the other half, so this does not count as touching it."""
import json, sys
from evalplus.data import get_human_eval_plus, get_mbpp_plus
path, dataset = sys.argv[1], sys.argv[2]
data = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
have = {json.loads(l)["task_id"] for l in open(path)}
with open(path, "a") as f:
    for tid, t in data.items():
        if tid not in have:
            f.write(json.dumps({"task_id": tid, "solution": f"def {t['entry_point']}(*a, **k):\n    return None\n"}) + "\n")
print("padded", len(data) - len(have))
