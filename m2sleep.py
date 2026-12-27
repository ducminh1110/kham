"""KHẢM sleep phase for the function-tile store: merge tiles that behave the same.

Each tile runs on a fixed set of probe inputs (generic values of common types, fixed seed). Tiles whose outputs are
identical on every probe where at least 3 probes succeed are one behaviour: keep the shortest code and give it the
union of the group's words, so the store gets smaller and each kept tile is found by more ways of saying the task.
Tiles that run on fewer than 3 probes are kept as they are (no evidence to merge them). Every call runs in a
forked child with a memory cap and a wall-clock kill; run the whole script inside the sandbox (no network).

  python m2sleep.py --inp funcs_raw.json.gz --out funcs.json.gz
"""
import argparse, collections, gzip, hashlib, itertools, json, math, os, random, sys, time
import multiprocessing as mp
from pathlib import Path

sys.argv_backup = list(sys.argv)
ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--min_ok", type=int, default=3)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
sys.argv = [sys.argv[0], "--out", "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2dream import gen, run_child                      # noqa: E402  (sandboxed runner, generic value generator)
sys.argv = sys.argv_backup

KINDS = ["int", "str", "list_int", "list_str", "float"]


def probes(k):
    r = random.Random(1234 + k)
    combos = list(itertools.product(KINDS, repeat=k))
    r.shuffle(combos)
    out = []
    for c in combos[:12]:
        for _ in range(3):
            out.append(tuple(gen(kind, r) for kind in c))
    return out


PROBES = {k: probes(k) for k in range(0, 5)}


def signature(t):
    try:
        return _signature(t)
    except Exception:
        return None


def _signature(t):
    res = run_child(t["c"], PROBES[t["lo"]], limit=2.0)
    if not res:
        return None
    ok = sum(1 for o in res if o[0])
    if ok < args.min_ok:
        return None
    outs = [json.dumps(o[1], sort_keys=True, default=repr) if o[0] else "E" for o in res]
    if len({x for x in outs if x != "E"}) <= 1:
        return None                                    # constant on every probe: not enough to tell tiles apart
    return hashlib.sha1((str(t["lo"]) + "|" + "|".join(outs)).encode()).hexdigest()


def main():
    t0 = time.time()
    lib = json.load(gzip.open(args.inp, "rt"))
    tiles = lib["tiles"]
    if args.limit:
        tiles = tiles[: args.limit]
    with mp.get_context("fork").Pool(args.workers) as p:
        sigs = p.map(signature, tiles, chunksize=16)
    groups = collections.defaultdict(list)
    for i, s in enumerate(sigs):
        groups[s if s else f"solo{i}"].append(i)
    keep = []; merged = 0
    for g in groups.values():
        best = min(g, key=lambda i: (len(tiles[i]["c"]), i))
        t = dict(tiles[best])
        if len(g) > 1:
            t["k"] = sorted(set().union(*[tiles[i]["k"] for i in g]))
            t["n_merged"] = len(g); merged += len(g) - 1
            # v1 concept (research/kham-v1-proposal.md): how many member descriptions use each word, and the members
            kw = collections.Counter(w for i in g for w in set(tiles[i]["k"]))
            t["kw"] = {w: c for w, c in kw.items() if c > 1}
            t["members"] = [tiles[i]["src"] for i in g][:50]
        keep.append(t)
    # IDF over the kept tiles' words
    df = collections.Counter(w for t in keep for w in set(t["k"]))
    idf = {w: round(math.log(len(keep) / c), 3) for w, c in df.items()}
    json.dump(dict(lib, tiles=keep, idf=idf, n=len(keep)), gzip.open(args.out, "wt"))
    print(json.dumps(dict(tiles_in=len(tiles), with_signature=sum(1 for s in sigs if s), behaviours=len(groups),
                          tiles_out=len(keep), merged=merged, seconds=round(time.time() - t0),
                          bytes=os.path.getsize(args.out))))


if __name__ == "__main__":
    main()
