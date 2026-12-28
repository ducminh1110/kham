"""M-B step 1 (D-026): probe inputs where fitting candidates disagree, and the kind of each disagreement.
Probes are made from the task's own visible example inputs only (never hidden tests). Candidates run in a forked
child per candidate with a memory cap and alarm; the caller must run this file inside bwrap (no network, ro fs).
API: probes(examples) -> [(args, kinds)]; behave(code, params, probes) -> [repr or 'ERR']"""
import copy, json, os, signal, sys, itertools

def _variants(x):
    """(value, kind) single-argument mutations."""
    out = []
    if isinstance(x, bool):
        return [(not x, "flip")]
    if isinstance(x, int):
        out += [(x + 1, "boundary"), (x - 1, "boundary"), (0, "zero"), (-abs(x) - 1, "sign")]
    elif isinstance(x, float):
        out += [(x + 0.5, "boundary"), (-x, "sign"), (0.0, "zero")]
    elif isinstance(x, str):
        if x:
            out += [(x[::-1], "order"), (x.upper() if x != x.upper() else x.lower(), "case"), (x + x[-1], "dup"),
                    (x[0] + " " + x[1:], "space"), ("", "empty")]
        else:
            out += [("a", "nonempty")]
    elif isinstance(x, (list, tuple)):
        t = type(x)
        if x:
            out += [(t(x[::-1]), "order"), (t(list(x) + [x[-1]]), "dup"), (t(list(x)[:1]), "single"), (t([]), "empty")]
            try:
                s = sorted(x)
                if list(s) != list(x):
                    out.append((t(s), "order"))
            except TypeError:
                pass
            if all(isinstance(e, (int, float)) and not isinstance(e, bool) for e in x):
                out += [(t([e + 1 for e in x]), "boundary"), (t([-e for e in x]), "sign")]
        else:
            out += [(t([1]), "nonempty")]
    elif isinstance(x, dict) and x:
        k = next(iter(x)); y = dict(x); y.pop(k); out.append((y, "single"))
    return out

def probes(examples, cap=40):
    seen = {repr(i) for i, _ in examples}; out = []
    for ins, _ in examples:
        for j, a in enumerate(ins):
            for v, kind in _variants(a):
                new = list(copy.deepcopy(ins)); new[j] = v
                r = repr(new)
                if r not in seen:
                    seen.add(r); out.append((new, kind))
        if len(ins) == 2 and type(ins[0]) == type(ins[1]):
            new = [copy.deepcopy(ins[1]), copy.deepcopy(ins[0])]
            if repr(new) not in seen:
                seen.add(repr(new)); out.append((new, "swap"))
    return out[:cap]

def behave(code, params, prs, timeout=2):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid()
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)); signal.alarm(timeout + 1)
        res = []
        try:
            g = {}
            exec("import math, collections, functools, itertools, re, string, operator, heapq, bisect\n" + code, g)
            f = g["_tile"]
        except BaseException:
            f = None
        for args, _ in prs:
            if f is None:
                res.append("ERR"); continue
            def _al(*_):
                raise TimeoutError
            signal.signal(signal.SIGALRM, _al); signal.setitimer(signal.ITIMER_REAL, 0.2)
            try:
                v = f(*copy.deepcopy(args)); res.append(repr(v)[:200])
            except BaseException:
                res.append("ERR")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        os.write(w, json.dumps(res).encode()); os._exit(0)
    os.close(w); buf = b""
    import select, time
    end = time.time() + timeout + 2
    while True:
        rd, _, _ = select.select([r], [], [], max(0, end - time.time()))
        if not rd: break
        c = os.read(r, 65536)
        if not c: break
        buf += c
    try: os.killpg(pid, signal.SIGKILL)
    except Exception: pass
    os.close(r); os.waitpid(pid, 0)
    try:
        return json.loads(buf)
    except ValueError:
        return ["ERR"] * len(prs)

if __name__ == "__main__":
    # offline: behaviour matrix for labelled self-made records -> jsonl (task_id, kinds, per-fit outputs, y)
    lab, sv, out = sys.argv[1:4]
    SV = {json.loads(l)["task_id"]: json.loads(l) for l in open(sv)}
    with open(out, "w") as g:
        for line in open(lab):
            rec = json.loads(line)
            if not (any(f["y"] for f in rec["fits"]) and any(not f["y"] for f in rec["fits"])):
                continue
            ex = SV[rec["task_id"]]["examples"]
            prs = probes(ex)
            rows = [dict(y=f["y"], sig=f["sig"], i=f["i"], out=behave(f["code"], rec["params"], prs)) for f in rec["fits"]]
            g.write(json.dumps(dict(task_id=rec["task_id"], text=rec["text"], probes=[repr(p) for p, _ in prs],
                                    kinds=[k for _, k in prs], fits=rows)) + "\n")
            g.flush()
