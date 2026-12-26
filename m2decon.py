"""Benchmark decontamination for function-tile stores (R-0051 lesson).
A tile is dropped when its source file is benchmark material: the path names a code benchmark or stores
benchmark results, or the file text carries benchmark task ids. Used by m2retr.py at build time and as a filter
on existing stores:  python m2decon.py IN.json.gz OUT.json.gz"""
import gzip, json, math, re, sys, collections
from pathlib import Path

PATH_RE = re.compile(r"humaneval|human_eval|mbpp|evalplus|bigcodebench|livecodebench|codecontests|apps_eval|"
                     r"lm[-_]evaluation[-_]harness|benchmarks?/results|leaderboard|ds-?1000|swe[-_]?bench|"
                     r"code_?eval|multipl[-_]e\b", re.I)
TEXT_RE = re.compile(r"HumanEval/\d+|Mbpp/\d+|\b[Ee]val[Pp]lus\b|human_eval\.|from human_eval|\"task_id\"\s*:")
ROOTS = [Path("/mnt/data/kham/corpus_skills"), Path("/mnt/data/kham/corpus_gh"), Path("/mnt/data/kham/corpus")]


_EP = None


def entry_points():
    """Function names of the HumanEval+ and MBPP+ tasks (both halves)."""
    global _EP
    if _EP is None:
        _EP = set()
        for f in Path.home().joinpath(".cache/evalplus").glob("*.jsonl"):
            for line in open(f):
                _EP.add(json.loads(line)["entry_point"])
    return _EP


def is_benchmark(path, text=None):
    if PATH_RE.search(str(path)):
        return True
    if text is None:
        try:
            text = Path(path).read_text(errors="replace")
        except OSError:
            return False
    if TEXT_RE.search(text):
        return True
    # an answer file without ids: defines 3+ functions named like benchmark entry points
    defs = set(re.findall(r"^\s*def\s+(\w+)\s*\(", text, re.M))
    return len(defs & entry_points()) >= 3


def src_file(src):
    rel = src.rsplit(":", 1)[0]
    for r in ROOTS:
        p = r / rel
        if p.exists():
            return p
    return Path(rel)


def main(inp, out):
    d = json.load(gzip.open(inp, "rt"))
    keep, drop, cache = [], collections.Counter(), {}
    for t in d["tiles"]:
        srcs = [t["src"]] + t.get("srcs", [])
        bad = False
        for s in srcs:
            f = src_file(s)
            if f not in cache:
                cache[f] = is_benchmark(f) or bool(PATH_RE.search(s))
            if cache[f]:
                bad = True; drop[s.split("/")[0]] += 1; break
        if not bad:
            keep.append(t)
    df = collections.Counter(w for t in keep for w in set(t["k"]))
    d.update(n=len(keep), tiles=keep, idf={w: round(math.log(len(keep) / c), 3) for w, c in df.items()})
    json.dump(d, gzip.open(out, "wt"))
    print(json.dumps({"in": len(d["tiles"]) + sum(drop.values()), "out": len(keep), "dropped": sum(drop.values()),
                      "by_repo": drop.most_common(12)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
