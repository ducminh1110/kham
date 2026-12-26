"""pass counts for one half of a benchmark from EvalPlus per-task results."""
import hashlib, json, sys
path, half = sys.argv[1], sys.argv[2]
r = json.load(open(path))["eval"]
sel = {k: v[0] for k, v in r.items() if half == "all" or ("dev" if int(hashlib.sha1(k.encode()).hexdigest(), 16) % 2 == 0 else "test") == half}
b = sum(x["base_status"] == "pass" for x in sel.values()); p = sum(x["base_status"] == "pass" and x["plus_status"] == "pass" for x in sel.values())
print(json.dumps({"half": half, "tasks": len(sel), "base": b, "plus": p, "base_pct": round(100 * b / len(sel), 1), "plus_pct": round(100 * p / len(sel), 1)}))
