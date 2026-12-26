"""KHẢM "dream" phase for M2 (D-011 step 2): make self-made tasks by running known function tiles on generated inputs.

For each tile (assets/funcs.json.gz: self-contained licensed functions and standard-library calls) we look for
argument types on which it runs, is deterministic and is not constant, then record input/output pairs. A task is
(text = the tile's words, examples, hidden checks, reference tile). The search can then be run on these tasks and
its matches labelled right/wrong by the hidden checks: training data for ranking that never touches a benchmark.
Every call runs in a forked child that is killed after a wall-clock limit; run the whole script inside the sandbox.

  python m2dream.py --out dream.jsonl [--limit N]
"""
import argparse, copy, gzip, json, math, os, random, select, signal, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="dream.jsonl")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_hidden", type=int, default=20)
args = ap.parse_args()
OUT = Path(os.environ.get("KHAM_M2", "/mnt/data/kham/m2"))
WORDS = ["apple", "banana", "cat", "dog", "hello", "world", "python", "abc", "racecar", "level", "data", "x", "",
         "Hello World", "a b c", "test case", "AbC", "123", "noon", "zebra"]


def gen(kind, r):
    if kind == "int":
        return r.choice([r.randint(-5, 20), r.randint(0, 9), r.randint(1, 100)])
    if kind == "float":
        return round(r.uniform(-10, 10), 2)
    if kind == "str":
        return r.choice(WORDS) if r.random() < 0.6 else "".join(r.choice("abcdeAB xyz") for _ in range(r.randint(0, 8)))
    if kind == "bool":
        return r.random() < 0.5
    if kind == "list_int":
        return [r.randint(-5, 15) for _ in range(r.randint(0, 7))]
    if kind == "list_str":
        return [r.choice(WORDS[:12]) for _ in range(r.randint(0, 5))]
    if kind == "tuple_int":
        return tuple(r.randint(-3, 12) for _ in range(r.randint(1, 5)))
    if kind == "list_list_int":
        return [[r.randint(0, 9) for _ in range(r.randint(1, 3))] for _ in range(r.randint(0, 4))]
    raise ValueError(kind)


KINDS = ["int", "str", "list_int", "float", "list_str", "tuple_int", "bool", "list_list_int"]


def simple(v, depth=0):
    if isinstance(v, (bool, int, str)) or v is None:
        return not isinstance(v, int) or abs(v) < 10 ** 12
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)) and depth < 2:
        return len(v) <= 30 and all(simple(x, depth + 1) for x in v)
    return False


def run_child(code, inputs, limit=1.0):
    """Run the tile on each input in a forked child; return list of (ok, repr-able output) or None if killed."""
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r)
        os.setsid()                      # own process group: everything the tile starts is killed with it
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        res = []
        try:
            ns = {}
            exec(compile(code, "<tile>", "exec"), ns)
            f = ns["_tile"]
            for a in inputs:
                try:
                    o = f(*copy.deepcopy(a))
                    res.append([True, o] if simple(o) else [False, None])
                except BaseException:
                    res.append([False, None])
            data = json.dumps(res).encode()
        except BaseException:
            data = b"null"
        os.write(w, data[: 1 << 20]); os._exit(0)
    os.close(w)
    buf = b""; ok = True
    end = limit
    while True:
        rd, _, _ = select.select([r], [], [], end)
        if not rd:
            ok = False; break
        chunk = os.read(r, 1 << 16)
        if not chunk:
            break
        buf += chunk
    # always kill the whole group (a tile may close the pipe early or leave processes behind), then reap
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    os.close(r); os.waitpid(pid, 0)
    if not ok:
        return None
    try:
        return json.loads(buf or b"null")
    except ValueError:
        return None


def main():
    lib = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / "funcs.json.gz", "rt"))["tiles"]
    rnd = random.Random(args.seed)
    if args.limit:
        rnd.shuffle(lib); lib = lib[: args.limit]
    out = open(OUT / args.out, "w"); n_ok = 0
    for ti, t in enumerate(lib):
        n = t["lo"]
        tried = set(); task = None
        for attempt in range(24):
            kinds = tuple(rnd.choice(KINDS) for _ in range(n))
            if kinds in tried:
                continue
            tried.add(kinds)
            probe = [tuple(gen(k, rnd) for k in kinds) for _ in range(4)]
            res = run_child(t["c"], probe)
            if not res or sum(ok for ok, _ in res) < 3:
                continue
            inputs = [tuple(gen(k, rnd) for k in kinds) for _ in range(args.n_hidden + 6)]
            res = run_child(t["c"], inputs, limit=2.0)
            res2 = run_child(t["c"], inputs, limit=2.0)
            if not res or res != res2:
                continue
            pairs = [(list(a), o) for a, (ok, o) in zip(inputs, res) if ok]
            if len(pairs) < args.n_hidden // 2 + 3 or len({json.dumps(o) for _, o in pairs}) < 3:
                continue
            task = dict(task_id=f"dream/{ti}", src=t["src"], kinds=kinds, words=t["k"], ref=t["c"],
                        examples=pairs[:3], hidden=pairs[3:])
            break
        if task:
            out.write(json.dumps(task) + "\n"); n_ok += 1
        if ti % 100 == 0:
            print(f"{ti}/{len(lib)} tasks {n_ok}", flush=True)
    print(json.dumps(dict(tiles=len(lib), tasks=n_ok)))


if __name__ == "__main__":
    main()
