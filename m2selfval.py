"""Self-made validation set for tile choice (no benchmark data): turn teacher exercises with saved asserts
(corpus_invent*/_tests.jsonl) into dream-format tasks. Shown examples = the asserts' calls (inputs and the verified
solution's outputs); hidden pairs = generic mutations of those inputs, answered by the verified solution. All code
runs in bubblewrap (no network, read-only FS, memory cap).

  python m2selfval.py OUT.jsonl TESTS.jsonl... [--n 400]
The task text is the exercise description; m2search --dataset dream --exclude_own 1 hides the exercise's own tile
(and any tile with the same function name) so the search has to find the behaviour elsewhere in the store.
"""
import argparse, json, os, random, subprocess, sys, tempfile
from pathlib import Path

RUNNER = r'''
import json, sys, copy, random
ex = json.load(open(sys.argv[1])); out = []

def mutate(v, rnd, depth=0):
    if depth > 3: return v
    if isinstance(v, bool): return not v
    if isinstance(v, int): return rnd.choice([v + 1, v - 1, v * 2, -v, 0, v + rnd.randint(2, 9), abs(v) + 3])
    if isinstance(v, float): return rnd.choice([v + 0.5, v * 2, -v, 0.0, v + 1.25])
    if isinstance(v, str):
        if not v: return rnd.choice(["a", "ab", "Z"])
        return rnd.choice([v[::-1], v + v[-1], v[1:], v.upper(), v.lower(), v + " x", v[: len(v) // 2]])
    if isinstance(v, list):
        if not v: return rnd.choice([[0], [1, 2], ["a"]])
        return rnd.choice([v[::-1], v + [copy.deepcopy(v[-1])], v[1:], sorted(v, key=repr), v + v[:1],
                           [mutate(x, rnd, depth + 1) for x in v]])
    return v

def plain(x):
    try:
        return json.loads(json.dumps(x)) == x
    except Exception:
        return False

for e in ex:
    g = {}; calls = []
    try:
        exec(e["code"], g); f = g[e["name"]]
        def rec(*a, _f=f):
            o = _f(*copy.deepcopy(a)); calls.append((list(a), o)); return o
        g2 = dict(g); g2[e["name"]] = rec
        for t in e["tests"]:
            try: exec(t, g2)
            except Exception: pass
    except Exception:
        continue
    calls = [(a, o) for a, o in calls if plain(a) and plain(o)]
    if not calls or len({len(a) for a, _ in calls}) != 1:
        continue
    rnd = random.Random(e["name"]); hidden = []; seen = {json.dumps(a) for a, _ in calls}
    for _ in range(60):
        a, _o = rnd.choice(calls)
        b = [mutate(copy.deepcopy(x), rnd) for x in a] if rnd.random() < 0.5 else \
            [mutate(copy.deepcopy(x), rnd) if i == rnd.randrange(len(a)) else x for i, x in enumerate(a)]
        k = json.dumps(b, sort_keys=True, default=str)
        if k in seen: continue
        seen.add(k)
        try:
            o = f(*copy.deepcopy(b))
        except Exception:
            continue
        if plain(b) and plain(o):
            hidden.append((b, o))
        if len(hidden) >= 20: break
    if len(hidden) >= 5:
        out.append(dict(name=e["name"], file=e["file"], desc=e["desc"], examples=calls, hidden=hidden,
                        kinds=[type(x).__name__ for x in calls[0][0]], ref=e["code"]))
print(json.dumps(out))
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("tests", nargs="+")
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--workers", type=int, default=1); a = ap.parse_args()
    ex = []
    for tf in a.tests:
        corpus = Path(tf).parent
        for line in open(tf):
            t = json.loads(line); fp = corpus / t["file"]
            if fp.exists():
                ex.append(dict(t, code=fp.read_text(), file=f"{corpus.name}/{t['file']}"))
    random.Random(0).shuffle(ex); ex = ex[: a.n * 2]
    tasks = []
    os.makedirs("/mnt/data/kham/sbx", exist_ok=True)
    def chunk(c):
        with tempfile.TemporaryDirectory(dir="/mnt/data/kham/sbx") as d:
            Path(d, "r.py").write_text(RUNNER); json.dump(ex[c:c + 100], open(Path(d, "e.json"), "w"))
            cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", d, d, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--unshare-net", "--unshare-pid", "--die-with-parent", "prlimit", "--as=1073741824", "--",
                   sys.executable, "-I", "-S", d + "/r.py", d + "/e.json"]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=300, start_new_session=True, text=True)
                return json.loads(r.stdout.strip().splitlines()[-1])
            except Exception as e:
                print("chunk failed", c, str(e)[:100], flush=True); return []
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for got in pool.map(chunk, range(0, len(ex), 100)):
            tasks += got
    with open(a.out, "w") as g:
        for i, t in enumerate(tasks[: a.n]):
            import re
            g.write(json.dumps(dict(task_id=f"self/{i}", src=t["file"], own=t["name"], kinds=t["kinds"],
                                    words=re.findall(r"[A-Za-z_]+", t["desc"]), ref=t["ref"],
                                    examples=t["examples"], hidden=t["hidden"])) + "\n")
    print(json.dumps({"exercises": len(ex), "tasks": min(len(tasks), a.n)}))


if __name__ == "__main__":
    main()
