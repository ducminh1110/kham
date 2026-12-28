"""0b plus tests (D-027, EvalPlus-style): for full-MBPP screening tasks, make extra hidden inputs by type-aware
mutation of the task's own test inputs, and compute expected outputs with the task's reference code (from the MBPP
release). Reference code is used only here, for scoring. Run inside bwrap (no network, read-only fs).
usage: ob_plus.py OBM.jsonl MBPP.jsonl OUT.jsonl"""
import json, sys, random, copy, os, signal, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2probe import _variants
REF = {}
for l in open(sys.argv[2]):
    t = json.loads(l); REF[t["task_id"]] = (t["code"], t.get("test_setup_code", ""))
def mutate(v, rnd, d=0):
    if d > 3: return v
    if isinstance(v, bool): return not v
    if isinstance(v, int): return rnd.choice([v + 1, v - 1, v * 2, -v, 0, v + rnd.randint(2, 9), abs(v) + 3])
    if isinstance(v, float): return rnd.choice([v + 0.5, v * 2, -v, 0.0, v + 1.25])
    if isinstance(v, str):
        if not v: return rnd.choice(["a", "ab ", "Z"])
        i = rnd.randrange(len(v)); ops = [v[::-1], v + v[i], v[:i] + v[i + 1:], v.upper(), v.lower(), v[:i] + " " + v[i:]]
        return rnd.choice(ops)
    if isinstance(v, (list, tuple)):
        x = list(v)
        if x and rnd.random() < 0.5:
            i = rnd.randrange(len(x)); x[i] = mutate(x[i], rnd, d + 1)
        elif x and rnd.random() < 0.5:
            rnd.shuffle(x)
        elif x:
            x.append(copy.deepcopy(rnd.choice(x)))
        return type(v)(x) if isinstance(v, tuple) else x
    return v
def run_ref(code, setup, name, args):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid(); resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)); signal.alarm(3)
        try:
            g = {}; exec(setup + "\n" + code, g); v = g[name](*copy.deepcopy(args))
            s = json.dumps(v)
            if json.loads(s) != v and not isinstance(v, tuple): raise ValueError
            os.write(w, json.dumps({"v": v}).encode())
        except BaseException:
            pass
        os._exit(0)
    os.close(w); buf = b""
    while True:
        c = os.read(r, 1 << 16)
        if not c: break
        buf += c
    os.close(r); os.waitpid(pid, 0)
    try: return json.loads(buf)
    except ValueError: return None
out = open(sys.argv[3], "w"); tot = 0
for l in open(sys.argv[1]):
    t = json.loads(l); tid = int(t["task_id"].split("/")[1]); code, setup = REF[tid]
    name = t["words"][-1].split("assert ", 1)[1].split("(", 1)[0].strip()
    base = [c[0] for c in t["examples"] + t["hidden"]]
    seen = {json.dumps(a) for a in base}; rnd = random.Random(tid); extra = []
    cands = []
    for a in base:
        for j, x in enumerate(a):
            for v, _ in _variants(x):
                y = copy.deepcopy(a); y[j] = v; cands.append(y)
    for _ in range(60):
        a = copy.deepcopy(rnd.choice(base)); j = rnd.randrange(len(a)) if a else 0
        if a: a[j] = mutate(a[j], rnd)
        cands.append(a)
    for a in cands:
        k = json.dumps(a)
        if k in seen or len(extra) >= 30: continue
        seen.add(k)
        r = run_ref(code, setup, name, a)
        if r is not None:
            extra.append([a, r["v"]])
    t["hidden"] = t["hidden"] + extra; tot += len(extra)
    out.write(json.dumps(t) + "\n")
print("extra hidden cases", tot)
