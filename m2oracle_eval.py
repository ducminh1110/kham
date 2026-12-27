"""Analysis on the dev half: run each dumped sample (m2search --oracle) on the base+plus inputs of its task and
compare with the canonical solution's outputs. Each sample runs in its own forked process group with a hard kill.
python m2oracle_eval.py SAMPLES.jsonl DATASET.jsonl  ->  per-task: n samples, n passing"""
import copy, json, math, multiprocessing as mp, os, signal, sys, time, collections

def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) and type(a) == type(b):
        return all(same(x, y) for x, y in zip(a, b))
    return a == b

def run_one(job):
    sol, task = job
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid()
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
        signal.alarm(20)
        ok = 0
        try:
            g1, g2 = {}, {}
            exec(task["prompt"] + "\n" + task["canonical_solution"], g1)
            exec(sol, g2)
            f1, f2 = g1[task["entry_point"]], g2[task["entry_point"]]
            ok = 1
            for inp in task["base_input"] + task["plus_input"]:
                exp = f1(*copy.deepcopy(inp))
                got = f2(*copy.deepcopy(inp))
                if not same(got, exp):
                    ok = 0; break
        except BaseException:
            ok = 0
        os.write(w, str(ok).encode()); os._exit(0)
    os.close(w)
    t_end = time.time() + 25; buf = b""
    import select
    while time.time() < t_end:
        rd, _, _ = select.select([r], [], [], t_end - time.time())
        if not rd: break
        c = os.read(r, 16)
        if not c: break
        buf += c
    try: os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError): pass
    os.close(r); os.waitpid(pid, 0)
    return buf == b"1"

if __name__ == "__main__":
    data = {}
    for l in open(sys.argv[2]):
        t = json.loads(l); data[t["task_id"]] = t
    samples = [json.loads(l) for l in open(sys.argv[1])]
    jobs = [(s["solution"], data[s["task_id"]]) for s in samples]
    with mp.get_context("fork").Pool(4) as p:
        res = p.map(run_one, jobs, chunksize=4)
    per = collections.defaultdict(lambda: [0, 0])
    for s, ok in zip(samples, res):
        per[s["task_id"]][0] += 1; per[s["task_id"]][1] += ok
    json.dump(per, open(sys.argv[1] + ".oracle.json", "w"))
    json.dump([int(x) for x in res], open(sys.argv[1] + ".labels.json", "w"))   # per-sample pass, same order
    print(json.dumps({"tasks_with_fits": len(per), "tasks_with_a_passing_fit": sum(1 for v in per.values() if v[1]),
                      "samples": len(samples), "passing_samples": sum(res)}))
