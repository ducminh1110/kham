"""P1 (research/kham-planning.md): property-checked tile choice, offline evaluation on labeled fit dumps.
For each task, properties whose trigger words all occur in the description (validated set, precision >= MINP) are
checked on every fitting group's representative tile over 24 mutated example inputs (generic perturbations, never
the hidden pairs). Groups that violate a triggered property are demoted; the hybrid rule picks among the rest.
Runs tile code: call it only inside bubblewrap.
  python m2propchoice.py PROPS.json LABELED.jsonl TASKS.jsonl [MINP]"""
import copy, json, random, re, signal, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2choice import repo


class TO(BaseException):
    pass


def _al(*_):
    raise TO()


def mutate(v, rnd, depth=0):
    if depth > 4:
        return v
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return rnd.choice([v + 1, v - 1, v * 2, -v, 0, v + rnd.randint(2, 9), abs(v) + 3])
    if isinstance(v, float):
        return rnd.choice([v + 0.5, v * 2, -v, 0.0, v + 1.25])
    if isinstance(v, str):
        if not v:
            return rnd.choice(["a", "ab", "Z"])
        return rnd.choice([v[::-1], v + v[-1], v[1:], v.upper(), v.lower(), v + " x", v[: len(v) // 2]])
    if isinstance(v, (list, tuple)):
        l = list(v)
        ops = [l[::-1], l + [copy.deepcopy(l[-1])], l[1:], sorted(l, key=repr), l + l[:1],
               [mutate(x, rnd, depth + 1) for x in l]] if l else [[0], [1, 2], ["a"]]
        out = rnd.choice(ops)
        return tuple(out) if isinstance(v, tuple) else out
    return v


def run(fn, a):
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    try:
        return True, fn(*copy.deepcopy(a))
    except BaseException:
        return False, None
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); break
            except TO:
                continue


def main():
    props_f, lab_f, tasks_f = sys.argv[1:4]
    minp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
    signal.signal(signal.SIGALRM, _al)
    P = []
    for p in json.load(open(props_f))["kept"]:
        if p["precision"] < minp:
            continue
        ns = {}
        try:
            exec(p["check"], ns); P.append((p["words"], ns["prop"]))
        except Exception:
            pass
    T = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks_f)}
    import itertools, string, operator, heapq, bisect, math, collections, functools
    G0 = dict(re=re, itertools=itertools, string=string, operator=operator, heapq=heapq, bisect=bisect, math=math,
              collections=collections, functools=functools)
    n = hyb = pc = trig = changed = 0
    for l in open(lab_f):
        r = json.loads(l)
        if not r["fits"]:
            continue
        t = T[r["task_id"]]; text = " " + " ".join(t["words"]).lower() + " "
        props = [f for ws, f in P if all((" " + w + " ") in text or (" " + w) in text for w in ws)]
        gs = {}
        for f in r["fits"]:
            gs.setdefault(f["sig"], []).append(f)
        G = list(gs.values())
        ag = [len({repo(x["src"]) for x in g}) + sum(x.get("nm", 1) - 1 for x in g) for g in G]
        rk = [min(x["i"] for x in g) for g in G]
        y = [any(x.get("y") for x in g) for g in G]
        bad = [False] * len(G)
        if props and len(G) > 1:
            trig += 1
            rnd = random.Random(1)
            ins = [a for a, _ in t["examples"]]
            probes = [[mutate(v, rnd) for v in rnd.choice(ins)] for _ in range(24)] + ins
            for j, g in enumerate(G):
                code = min(g, key=lambda x: x["i"])["code"]
                ns = dict(G0)
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0.2); exec(code, ns); signal.setitimer(signal.ITIMER_REAL, 0)
                    fn = ns["_tile"]
                except BaseException:
                    signal.setitimer(signal.ITIMER_REAL, 0); continue
                for a in probes:
                    ok, out = run(fn, a)
                    if ok and any(not _safe(pf, a, out) for pf in props):
                        bad[j] = True; break
        n += 1
        h = max(range(len(G)), key=lambda j: (min(ag[j], 3), -rk[j]))
        q = max(range(len(G)), key=lambda j: (not bad[j], min(ag[j], 3), -rk[j]))
        hyb += y[h]; pc += y[q]; changed += h != q
    print(json.dumps({"tasks_with_fits": n, "tasks_with_triggered_props_and_choice": trig, "hybrid": hyb,
                      "hybrid_plus_props": pc, "picks_changed": changed, "min_precision": minp}))


def _safe(pf, a, out):
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    try:
        return bool(pf(tuple(a), out))
    except BaseException:
        return True
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); break
            except TO:
                continue


if __name__ == "__main__":
    main()
