"""0b (D-026): human-worded validation tasks from exercism/problem-specifications (MIT). Never used for training,
tile building or tuning rules on individual tasks. One task per (exercise, property) with >= 4 simple cases:
3 visible examples, the rest hidden. Split by exercise hash into ob_dev / ob_confirm (confirm is locked).
usage: ob_build.py SPECS_DIR OUT_DIR"""
import json, sys, re, hashlib
from pathlib import Path
spec, out = Path(sys.argv[1]), Path(sys.argv[2])
def simple(v, d=0):
    if d > 3: return False
    if isinstance(v, (bool, int, float, str)) or v is None: return True
    if isinstance(v, list): return all(simple(x, d + 1) for x in v)
    return False
def flat(cases):
    for c in cases:
        if "cases" in c: yield from flat(c["cases"])
        else: yield c
def snake(s): return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()
def desc(ex):
    t = (ex / "description.md").read_text(errors="replace") if (ex / "description.md").exists() else ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S); t = re.sub(r"^#.*$", " ", t, flags=re.M)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t); t = re.sub(r"[*_`>|]", " ", t)
    return t.split()[:120]
rows = {"dev": [], "confirm": []}
for ex in sorted((spec / "exercises").iterdir()):
    f = ex / "canonical-data.json"
    if not f.exists() or (ex / ".deprecated").exists(): continue
    d = json.loads(f.read_text()); by = {}
    for c in flat(d.get("cases", [])):
        inp, exp = c.get("input", {}), c.get("expected")
        if not isinstance(inp, dict) or not inp or isinstance(exp, dict) or not simple(exp): continue
        if not all(simple(v) for v in inp.values()): continue
        by.setdefault((c["property"], tuple(inp.keys())), []).append([list(inp.values()), exp])
    w = desc(ex)
    if len(w) < 8: continue
    for (prop, keys), cs in by.items():
        if len(cs) < 4: continue
        tid = f"ob/{ex.name}/{snake(prop)}"
        half = "dev" if int(hashlib.sha1(ex.name.encode()).hexdigest(), 16) % 2 == 0 else "confirm"
        rows[half].append(dict(task_id=tid, src="exercism-spec/" + ex.name, own=snake(prop), kinds=str([type(v).__name__ for v in cs[0][0]]),
                               words=w + ["function", snake(prop).replace("_", " ")] + list(keys), examples=cs[:3], hidden=cs[3:]))
for h, R in rows.items():
    with open(out / f"ob_{h}.jsonl", "w") as g:
        for r in R: g.write(json.dumps(r) + "\n")
    print(h, len(R), "tasks,", sum(len(r["hidden"]) for r in R), "hidden cases")
