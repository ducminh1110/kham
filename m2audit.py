"""Source audit of an M2 run (R-0051): which tile file supplied each passing solution.
python m2audit.py EVAL_RESULTS.json [STORE in assets/]  -> flags any source file that supplies 2+ passes."""
import ast, collections, gzip, json, sys
from pathlib import Path

ev = json.load(open(sys.argv[1]))["eval"]
store = sys.argv[2] if len(sys.argv) > 2 else "funcs.json.gz"
tiles = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / store, "rt"))["tiles"]
idx = {}
for t in tiles:
    try:
        idx.setdefault(ast.unparse(ast.parse(t["c"])), t["src"])
    except SyntaxError:
        pass
files, repos, n_tile, n_pass = collections.Counter(), collections.Counter(), 0, 0
for tid, v in ev.items():
    v = v[0]
    if v["plus_status"] != "pass":
        continue
    n_pass += 1
    try:
        fn = [n for n in ast.walk(ast.parse(v["solution"])) if isinstance(n, ast.FunctionDef) and n.name == "_tile"]
    except SyntaxError:
        continue
    if not fn:
        continue
    n_tile += 1
    src = idx.get(ast.unparse(fn[0]), "?")
    files[src.rsplit(":", 1)[0]] += 1; repos[src.split("/")[0]] += 1
flag = [(f, c) for f, c in files.items() if c >= 2]
print(json.dumps({"plus_pass": n_pass, "from_tiles": n_tile, "repos": repos.most_common(8), "flag_files": flag}))
