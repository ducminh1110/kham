"""Apply KHẢM's found programs (m2search dream results on rg_dream.jsonl) to the held-out Reasoning Gym eval items;
verifier = reasoning_gym score_answer. Run inside bwrap. Usage: rg_eval.py RESULTS.jsonl"""
import collections, json, signal, sys, types
sys.modules.setdefault("pycosat", types.ModuleType("pycosat"))
sys.path.insert(0, "/home/ubuntu/minichat/kham")
import reasoning_gym as rg
from rg_dream import slots
import rg_dream1 as V1
import rg_dream3 as V3
T1 = V1.templates('/mnt/data/kham/rg/train.jsonl')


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
READERS = [("rg", lambda q, t: (slots(q), lambda s: str(len(s)))),
           ("rg2", lambda q, t: (V1.slots_of(q, T1[t]), lambda s: "-".join(V1.kind(v) for v in s))),
           ("rg3", lambda q, t: (V3.slots_of(q, T1[t]), lambda s: "-".join(V1.kind(v) for v in s)))]


def run(fam, task, x):
    s, key = dict(READERS)[fam](x["question"], task); c = code.get("%s/%s/%s" % (fam, task, key(s)))
    if not c:
        return None
    try:
        g = {}; exec(c, g); signal.alarm(2); return str(g["_f"](*s))
    except BaseException:
        return None
    finally:
        signal.alarm(0)


# reader precedence per task is chosen on TRAIN items (never on eval): the family whose programs score best there
trn = collections.defaultdict(list)
for l in open("/mnt/data/kham/rg/train.jsonl"):
    x = json.loads(l)
    if len(trn[x["task"]]) < 100:
        trn[x["task"]].append(x)
order = {}
for task in ev:
    score = rg.get_score_answer_fn(task)
    acc = {}
    for fam, _ in READERS:
        n = 0
        for x in trn[task]:
            o = run(fam, task, x)
            if o is None:
                continue
            e = {"question": x["question"], "answer": x["answer"], "metadata": {}}
            try:
                n += score(o, e) >= 1.0           # train items keep no metadata; fall back to exact match
            except Exception:
                n += o.strip() == str(x["answer"]).strip()
        acc[fam] = n
    order[task] = sorted(acc, key=lambda f: -acc[f])
ok = collections.Counter(); tot = collections.Counter()
for task, xs in ev.items():
    score = rg.get_score_answer_fn(task)
    for x in xs:
        tot[task] += 1
        for fam in order[task]:
            o = run(fam, task, x)
            if o is not None:
                ok[task] += score(o, x["entry"]) >= 1.0
                break
print(json.dumps({"programs": sorted(code), "solved": {t: "%d/%d" % (ok[t], tot[t]) for t in sorted(tot) if ok[t]},
                  "total": "%d/%d" % (sum(ok.values()), sum(tot.values()))}))
