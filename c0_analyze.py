"""C0 census analysis (D-026, agent 6 doc 5 columns). Reads oracle labels of the census samples, the default run's
per-task results (B) and the di11 tile oracle (V, R-0113). No code is run here.
usage: c0_analyze.py SAMPLES LABELS DEFAULT_MBPP_EVAL DEFAULT_HE_EVAL OR11_SAMPLES OR11_LABELS EXAMPLES"""
import json, sys, random, collections
samp = [json.loads(l) for l in open(sys.argv[1])]
lab = json.load(open(sys.argv[2]))
B = {}
for f in sys.argv[3:5]:
    for tid, rs in json.load(open(f))["eval"].items():
        B[tid] = rs[0]["base_status"] == "pass" and rs[0]["plus_status"] == "pass"
o11 = [json.loads(l)["task_id"] for l in open(sys.argv[5])]
V = collections.defaultdict(bool)
for t, ok in zip(o11, json.load(open(sys.argv[6]))):
    V[t] |= bool(ok)
DEV = set()
for f in ("/mnt/data/kham/sbx/ex_mbpp_dev.jsonl", "/mnt/data/kham/sbx/ex_humaneval_dev.jsonl"):
    DEV |= {json.loads(l)["task_id"] for l in open(f)}
withex = {json.loads(l)["task_id"] for l in open(sys.argv[7]) if json.loads(l)["examples"]}
fit = collections.defaultdict(set); right = collections.defaultdict(set)
for s, ok in zip(samp, lab):
    fit[s["task_id"]].add(s["src"])
    if ok:
        right[s["task_id"]].add(s["src"])
out = {}
for ds in ("Mbpp", "HumanEval"):
    T = sorted(t for t in B if t.startswith(ds) and t in DEV)
    S = {t for t in T if right.get(t)}
    Bt = {t for t in T if B[t]}
    Vt = {t for t in T if V.get(t)}
    r = dict(tasks=len(T), U_no_examples=len([t for t in T if t not in withex]), B=len(Bt),
             S_fit=len([t for t in T if fit.get(t)]), S_right=len(S), S_and_B=len(S & Bt), B_not_S=len(Bt - S),
             reach_if_perfect_choice=len(S | Bt))
    if ds == "Mbpp":
        r["V_di11_right"] = len(Vt); r["S_not_V"] = len(S - Vt); r["V_not_S"] = len(Vt - S)
        cause = collections.Counter()
        for t in T:
            if B[t]:
                continue
            if t not in withex: cause["unknown_no_examples"] += 1
            elif Vt and t in Vt: cause["right_tile_reached_chooser_di11"] += 1
            elif t in S: cause["right_tile_in_store_not_reached"] += 1
            elif fit.get(t): cause["only_wrong_fits_in_store"] += 1
            else: cause["no_fit_in_store"] += 1
        r["wrong_tasks_by_cause"] = dict(cause)
        # coverage curves: nested random tile samples, and dropping whole source families
        srcs = sorted({s for t in T for s in fit.get(t, ())})
        curve = {}
        for seed in range(3):
            rnd = random.Random(seed); order = srcs[:]; rnd.shuffle(order)
            for frac in (0.25, 0.5, 1.0):
                keep = set(order[: int(len(order) * frac)])
                curve.setdefault(frac, []).append(sum(1 for t in T if right.get(t, set()) & keep))
        r["curve_tiles"] = curve
        fam = lambda s: s.split("/")[0].split(":")[0]
        fams = collections.Counter(fam(s) for t in T for s in right.get(t, ()))
        r["right_tiles_by_family_top"] = fams.most_common(8)
        r["tasks_single_family"] = sum(1 for t in T if right.get(t) and len({fam(s) for s in right[t]}) == 1)
        top = fams.most_common(1)[0][0] if fams else None
        r["S_right_without_top_family"] = sum(1 for t in T if {s for s in right.get(t, ()) if fam(s) != top})
        r["new_right_vs_default"] = len(S - Bt)
        r["fits_per_S_task_median"] = sorted(len(fit[t]) for t in S)[len(S) // 2]
        r["right_share_in_S_tasks_median"] = sorted(len(right[t]) / len(fit[t]) for t in S)[len(S) // 2]
    out[ds] = r
print(json.dumps(out, indent=1))
