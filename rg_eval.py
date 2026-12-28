"""Apply KHẢM's found programs (m2search dream results on rg_dream.jsonl) to the held-out Reasoning Gym eval items;
verifier = reasoning_gym score_answer. Run inside bwrap. Usage: rg_eval.py RESULTS.jsonl"""
import collections, json, signal, sys, types
sys.modules.setdefault("pycosat", types.ModuleType("pycosat"))
sys.path.insert(0, "/home/ubuntu/minichat/kham")
import reasoning_gym as rg
from rg_dream import slots


def to(*_):
    raise TimeoutError


signal.signal(signal.SIGALRM, to)
code = {}
for l in open(sys.argv[1]):
    r = json.loads(l); s = r.get("solution", ""); i = s.find("\nimport math")
    if i >= 0 and "def _f(" in s and "return None" not in s:
        code[r["task_id"]] = s[i:]
ev = collections.defaultdict(list)
for l in open("/mnt/data/kham/rg/eval.jsonl"):
    x = json.loads(l); ev[x["task"]].append(x)
ok = collections.Counter(); tot = collections.Counter()
for task, xs in ev.items():
    score = rg.get_score_answer_fn(task)
    for x in xs:
        e = x["entry"]
        s = slots(x["question"]); tot[task] += 1
        c = code.get("rg/%s/%d" % (task, len(s)))
        if not c:
            continue
        try:
            g = {}; exec(c, g); signal.alarm(2); out = g["_f"](*s)
        except BaseException:
            continue
        finally:
            signal.alarm(0)
        ok[task] += score(str(out), e) >= 1.0
print(json.dumps({"programs": sorted(code), "solved": {t: "%d/%d" % (ok[t], tot[t]) for t in sorted(tot) if ok[t]},
                  "total": "%d/%d" % (sum(ok.values()), sum(tot.values()))}))
