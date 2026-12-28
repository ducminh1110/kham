"""APPS (MIT) human solutions as a tile corpus (D-026 coverage). Call-based problems only (functions with
parameters); problems in apps_dev / apps_confirm are excluded so the APPS screen stays clean. Each file: the problem
text as the module docstring, then up to 3 distinct solutions (separate files). m2retr's 13-gram check against
HumanEval+/MBPP+ solutions applies at build time.  usage: apps_corpus.py APPS_DIR SETS_DIR OUT_DIR"""
import ast, json, re, sys
from pathlib import Path
held = set()
for h in ("dev", "confirm"):
    for l in open(Path(sys.argv[2]) / f"apps_{h}.jsonl"):
        held.add(json.loads(l)["task_id"].split("/", 1)[1])
out = Path(sys.argv[3]); n = files = 0
for f in ("train", "test"):
    for l in open(Path(sys.argv[1]) / f"{f}.jsonl"):
        t = json.loads(l)
        if f"{f}{t['id']}" in held:
            continue
        try:
            io = json.loads(t["input_output"]) if t.get("input_output") else {}
            sols = json.loads(t["solutions"]) if t.get("solutions") else []
        except Exception:
            continue
        if "fn_name" not in io or "class Solution" in (t.get("starter_code") or ""):
            continue
        q = " ".join(re.sub(r"```.*?```", " ", t["question"], flags=re.S).split()[:150]).replace('"""', "'''").replace("\\", " ")
        seen = set(); k = 0
        for s in sols:
            if k >= 3 or len(s.splitlines()) > 60:
                continue
            try:
                norm = ast.dump(ast.parse(s))
            except Exception:
                continue
            if norm in seen:
                continue
            seen.add(norm); k += 1
            (out / f"{f}{t['id']}_{k}.py").write_text(f'"""{q}"""\n\n{s}\n')
            files += 1
        n += k > 0
print(json.dumps({"problems": n, "files": files}))
