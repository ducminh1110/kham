"""R-0147: with many examples, chance fits vanish (survey §3), so skip retrieval: test EVERY tile in the store on
each Reasoning Gym family (6 examples), with tiny input/output adapters. Run in bubblewrap.
usage: store_scan.py STORE TASKS SHARD NSHARD OUT"""
import resource; resource.setrlimit(resource.RLIMIT_AS, (2_000_000_000, 2_000_000_000))
import gzip, json, sys, io, os, copy, signal, math, collections, functools, itertools, re, string, operator, heapq, bisect, contextlib
G = dict(math=math, collections=collections, functools=functools, itertools=itertools, re=re, string=string,
         operator=operator, heapq=heapq, bisect=bisect)
store, tasks_f, shard, nsh, out_f = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
START = int(sys.argv[6]) if len(sys.argv) > 6 else 0
HB = out_f + ".hb"; RES = open(out_f + ".jsonl", "a")
class TO(BaseException):
    pass
ARM = [False]
def _h(*_):
    if ARM[0]:
        ARM[0] = False
        raise TO()
signal.signal(signal.SIGALRM, _h)
IN = {"id": lambda s: s, "nospace": lambda s: s.replace(" ", ""),
      "unary": lambda s: re.sub(r"(?<![\d)])\s*-\s*(\d)", r" -\1", s).replace("--", "+"),
      "tokens": lambda s: s.split()}
def outs(v):
    yield v
    if isinstance(v, float) and v == v and abs(v) < 1e15 and v == int(v):
        yield int(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            yield round(v, 12); yield str(v)
        except Exception:
            pass
def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1, abs(b))
    return a == b
tasks = [json.loads(l) for l in open(tasks_f)]
tiles = json.load(gzip.open(store, "rt"))["tiles"]
found = collections.defaultdict(list); n_try = 0
sink = io.StringIO()
for i, t in enumerate(tiles):
    if i % nsh != shard or i < START:
        continue
    open(HB, 'w').write(str(i))
    signal.signal(signal.SIGALRM, _h)
    ns = dict(G)
    try:
        with contextlib.redirect_stdout(sink):
            ARM[0] = True; signal.setitimer(signal.ITIMER_REAL, 0.3); exec(t["c"], ns)
    except BaseException:
        continue
    finally:
        ARM[0] = False; signal.setitimer(signal.ITIMER_REAL, 0)
    f = ns.get("_tile")
    try:
        ar = f.__code__.co_argcount
    except Exception:
        continue
    for task in tasks:
        ex = task["examples"]
        if len(ex[0][0]) != ar:
            continue
        for an, ad in (IN.items() if all(isinstance(x, str) for x in ex[0][0]) else [("id", lambda s: s)]):
            ok = True
            for a, o in ex:
                n_try += 1
                try:
                    with contextlib.redirect_stdout(sink):
                        ARM[0] = True; signal.setitimer(signal.ITIMER_REAL, 0.1)
                        v = f(*[ad(x) for x in copy.deepcopy(a)])
                except BaseException:
                    ok = False
                finally:
                    ARM[0] = False; signal.setitimer(signal.ITIMER_REAL, 0)
                try:
                    good = ok and any(same(w, o) for w in outs(v))
                except BaseException:
                    good = False
                if not good:
                    ok = False; break
            if ok:
                found[task["task_id"]].append([t["src"], an]); RES.write(json.dumps([task["task_id"], t["src"], an]) + "\n"); RES.flush(); break
    sink.seek(0); sink.truncate()
    if i % 5000 < nsh:
        print(i, n_try, {k: len(v) for k, v in found.items()}, flush=True)
open(HB, "w").write("DONE")
print("done", {k: len(v) for k, v in found.items()})
