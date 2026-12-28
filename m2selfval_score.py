"""Score m2search outputs on the self-made validation set (m2selfval.py): a task counts as solved when the solution
returns the verified answer on every hidden pair. Runs all solutions in bubblewrap (no network, memory cap).
  python m2selfval_score.py SELFVAL.jsonl RESULTS.jsonl"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

RUNNER = r'''
import json, sys, math, signal
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try: return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        except TypeError: return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
def to(*_): raise TimeoutError
signal.signal(signal.SIGALRM, to)
jobs = json.load(open(sys.argv[1])); out = {}
for j in jobs:
    ok = False
    try:
        signal.alarm(5); g = {}; exec(j["code"], g); f = g["_f"]
        ok = all(same(json.loads(json.dumps(f(*a), default=repr)), o) for a, o in j["hidden"])
    except BaseException:
        ok = False
    finally:
        signal.alarm(0)
    out[j["id"]] = ok
print(json.dumps(out))
'''
tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(sys.argv[1])}
jobs = []
for n, l in enumerate(open(sys.argv[2])):
    r = json.loads(l); s = r.get("solution", ""); i = s.find("\nimport math")
    if r["task_id"] in tasks and i >= 0 and "def _f(" in s:
        jobs.append(dict(id=f"{r['task_id']}#{n}", code=s[i:], hidden=tasks[r["task_id"]]["hidden"]))
SBX = os.environ.get("KHAM_SBX", "/mnt/data/kham/sbx"); os.makedirs(SBX, exist_ok=True); res = {}
for c in range(0, len(jobs), 100):
    with tempfile.TemporaryDirectory(dir=SBX) as d:
        Path(d, "r.py").write_text(RUNNER); json.dump(jobs[c:c + 100], open(Path(d, "j.json"), "w"))
        cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", d, d, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--unshare-net", "--unshare-pid", "--die-with-parent", "prlimit", "--as=1073741824", "--",
               sys.executable, "-I", "-S", d + "/r.py", d + "/j.json"]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=900, start_new_session=True, text=True)
            res.update(json.loads(r.stdout.strip().splitlines()[-1]))
        except Exception as e:
            print("chunk failed", c, str(e)[:80])
per = {}
for k, v in res.items():
    t = k.split("#")[0]; per[t] = per.get(t, False) or v
if len(sys.argv) > 3:
    json.dump(per, open(sys.argv[3], "w"))
if len(sys.argv) > 4:
    json.dump(res, open(sys.argv[4], "w"))
print(json.dumps({"tasks": len(tasks), "with_solution": len({j["id"].split("#")[0] for j in jobs}),
                  "solved": sum(per.values()), "samples": len(jobs), "passing_samples": sum(res.values())}))
