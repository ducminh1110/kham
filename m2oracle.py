"""Diagnostic (dev only): how many tasks have at least one correct program among the search's matches (oracle@k).
Reads <tag>_all.jsonl from m2search --dump. Each candidate is compared with the reference solution on the task's
base inputs, in a subprocess with a timeout. Uses dev tasks only; never the test half."""
import json, subprocess, sys, os, tempfile
from pathlib import Path
from evalplus.data import get_human_eval_plus, get_mbpp_plus
tag, dataset = sys.argv[1], sys.argv[2]
OUT = Path(os.environ.get("KHAM_M2", "/mnt/data/kham/m2"))
data = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
RUN = '''
import json, sys, math, collections, functools
ns_ref, ns_c = {}, {}
exec(REF, ns_ref); exec(CAND, ns_c)
ref, cand = ns_ref[NAME], ns_c[NAME]
import copy
for a in INPUTS:
    w = ref(*copy.deepcopy(a)); g = cand(*copy.deepcopy(a))
    if isinstance(w, float) or isinstance(g, float):
        if not (isinstance(g, (int, float)) and abs(g - w) <= max(ATOL, 1e-6) * max(1, abs(w))):
            sys.exit(1)
    elif g != w:
        sys.exit(1)
'''
hit = tot = 0
for line in open(OUT / f"{tag}_all.jsonl"):
    r = json.loads(line); t = data[r["task_id"]]; tot += 1
    name = t["entry_point"]
    ref = t["prompt"] + t["canonical_solution"] if dataset == "humaneval" else t["canonical_solution"]
    ok = False
    for e in r["found"][:30]:
        cand = (f"import math, collections, functools\ndef {name}({', '.join(r['params'])}):\n    return {e}\n")
        src = (f"REF = {ref!r}\nCAND = {cand!r}\nNAME = {name!r}\nINPUTS = {json.dumps(t['base_input'])!r}\n"
               f"ATOL = {float(t.get('atol') or 0)}\nimport json\nINPUTS = json.loads(INPUTS)\n" + RUN)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(src)
        try:
            ok = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        os.unlink(f.name)
        if ok:
            break
    hit += ok
print(json.dumps({"tag": tag, "tasks_with_matches": tot, "oracle_at_30": hit}))
