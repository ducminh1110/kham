"""KHAM-LL harvest: every program that passed the HIDDEN checks of a training task becomes a new tile source file
(a learned skill), docstring = the task's description words. Kinds: 'composed' (search-built: expressions, loops,
templates, two-step plans) or 'relabel' (an existing tile reached through new words).
Usage: ll_harvest.py TASKS.jsonl RESULTS.jsonl PER.json OUTDIR"""
import ast, json, re, sys, textwrap
from pathlib import Path
tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(sys.argv[1])}
per = json.load(open(sys.argv[3])); out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
st = {"composed": 0, "relabel": 0, "skipped": 0}
for l in open(sys.argv[2]):
    r = json.loads(l); t = tasks.get(r["task_id"])
    if not t or not per.get(r["task_id"]):
        continue
    s = r["solution"]; i = s.find("\nimport math")
    if i < 0 or "def _f(" not in s:
        st["skipped"] += 1; continue
    code = s[i + 1:]
    imports, rest = code.split("\n", 1)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        st["skipped"] += 1; continue
    f = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_f"][0]
    params = [a.arg for a in f.args.args]
    body_ret = ast.unparse(f.body[-1]) if len(f.body) == 1 else None
    kind = "relabel" if body_ret == "return _tile(%s)" % ", ".join(params) else "composed"
    name = re.sub(r"\W", "_", t.get("own") or r["task_id"].replace("/", "_")).lower()
    inner = rest.replace("def _f(", "def _main(")
    words = " ".join(t["words"])[:400].replace('"""', "'''").replace("\\", "/")
    text = (f'"""{words}\n\nKHAM-LL {kind}: verified on hidden checks of {r["task_id"]}"""\n\n'
            f"def {name}({', '.join(params)}):\n    {imports}\n" + textwrap.indent(inner, "    ") +
            f"\n    return _main({', '.join(params)})\n")
    try:
        ast.parse(text)
    except SyntaxError:
        st["skipped"] += 1; continue
    (out / f"{name}_{r['task_id'].replace('/', '_')}.py").write_text(text); st[kind] += 1
print(json.dumps(st))
