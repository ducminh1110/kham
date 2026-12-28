"""KHAM-KL v0 on Reasoning Gym (D-026): read a question into slots, induce a program from training items, verify.
Reading v0: the numbers in the question, in order, are the arguments (ints, or floats when written with '.').
Learning: for each (task, slot count) group, KHẢM's synthesis routes (m2fold: compositions, shapes, loops) search
for programs that reproduce the answers of 6 training items; a program is kept if it is right on >= 95% of the
next 60 training items. Eval: held-out seed; the verifier is reasoning_gym's score_answer. Generic Python only,
no task-specific code. Run inside bwrap (executes generated programs)."""
import collections, json, math, re, resource, signal, sys, time, types, functools
sys.modules.setdefault("pycosat", types.ModuleType("pycosat"))
sys.path.insert(0, "/home/ubuntu/minichat/kham")
import m2fold as F

NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
G = {"__builtins__": __builtins__, "math": math, "collections": collections, "functools": functools}


def slots(q):
    return tuple(float(x) if "." in x else int(x) for x in NUM.findall(q))


def parse_ans(a):
    a = a.strip()
    try:
        return int(a)
    except ValueError:
        try:
            return float(a)
        except ValueError:
            return a


def main(budget=20.0):
    signal.signal(signal.SIGALRM, F._al)
    resource.setrlimit(resource.RLIMIT_AS, (3_000_000_000, 3_000_000_000))
    tr = collections.defaultdict(list); ev = collections.defaultdict(list)
    for l in open("/mnt/data/kham/rg/train.jsonl"):
        x = json.loads(l); s = slots(x["question"]); tr[(x["task"], len(s))].append((s, parse_ans(x["answer"])))
    for l in open("/mnt/data/kham/rg/eval.jsonl"):
        x = json.loads(l); ev[x["task"]].append(x)
    progs = {}
    for key, items in sorted(tr.items()):
        if len(items) < 20 or key[1] == 0 or key[1] > 4:
            continue
        params = ["a%d" % i for i in range(key[1])]
        ex = items[:6]; val = items[6:66]
        cs = sorted({str(v) for s, _ in ex for v in s if isinstance(v, int) and abs(v) < 10} | {"0", "1", "2"})
        t0 = time.time()
        try:
            cands = F.solve_all(params, ex, budget, G, tuple(cs))
        except BaseException:
            cands = []
        best = None
        for c in cands[:200]:
            ok = sum(F._check(c, params, [v], G) for v in val)
            if ok >= 0.95 * len(val) and (best is None or ok > best[1]):
                best = (c, ok)
        print(json.dumps({"group": key, "n": len(items), "cands": len(cands), "kept": bool(best),
                          "secs": round(time.time() - t0, 1)}), flush=True)
        if best:
            progs[key] = best[0]
    import reasoning_gym as rg
    score = collections.Counter(); tot = collections.Counter()
    for task, xs in ev.items():
        ds = rg.create_dataset(task, size=40, seed=1)
        for x, e in zip(xs, ds):
            s = slots(x["question"]); tot[task] += 1
            c = progs.get((task, len(s)))
            if not c:
                continue
            ns = dict(G)
            try:
                exec(c, ns); signal.setitimer(signal.ITIMER_REAL, 0.2); out = ns["_tile"](*s)
            except BaseException:
                continue
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            score[task] += ds.score_answer(str(out), e) >= 1.0
    res = {t: "%d/%d" % (score[t], tot[t]) for t in sorted(tot)}
    print(json.dumps({"eval": res, "total": "%d/%d" % (sum(score.values()), sum(tot.values()))}), flush=True)
    json.dump({"%s|%d" % k: v for k, v in progs.items()}, open("/mnt/data/kham/rg/progs_v0.json", "w"), indent=1)


if __name__ == "__main__":
    main()
