"""C0 census (D-026): turn store_scan hits into oracle samples, one per (task, distinct tile code, adapter).
usage: c0_build.py STORE HITS_GLOB DATASET... OUT.jsonl   (no code is run here)"""
import gzip, json, sys, glob
ADAPT = {"id": None, "nospace": "lambda s: s.replace(' ', '')",
         "unary": "lambda s: __import__('re').sub(r'(?<![\\d)])\\s*-\\s*(\\d)', r' -\\1', s).replace('--', '+')",
         "tokens": "lambda s: s.split()"}
store, hits_glob, out = sys.argv[1], sys.argv[2], sys.argv[-1]
entry = {}
for d in sys.argv[3:-1]:
    for l in open(d):
        t = json.loads(l); entry[t["task_id"]] = t["entry_point"]
code = {t["src"]: t["c"] for t in json.load(gzip.open(store, "rt"))["tiles"]}
seen, n = set(), 0
with open(out, "w") as f:
    for h in sorted(glob.glob(hits_glob)):
        for l in open(h):
            tid, src, an = json.loads(l)
            c = code.get(src)
            if c is None or (tid, c, an) in seen:
                continue
            seen.add((tid, c, an))
            hdr = "import math, collections, functools, itertools, re, string, operator, heapq, bisect\n"
            if ADAPT[an] is None:
                wrap = f"def {entry[tid]}(*a):\n    return _tile(*a)\n"
            else:
                wrap = f"_ad = {ADAPT[an]}\ndef {entry[tid]}(*a):\n    return _tile(*[_ad(x) for x in a])\n"
            f.write(json.dumps({"task_id": tid, "src": src, "adapter": an, "solution": hdr + c + "\n" + wrap}) + "\n"); n += 1
print(n, "samples,", len({k[0] for k in seen}), "tasks")
