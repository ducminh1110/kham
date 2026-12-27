"""D-017 step 1: task descriptions for distillation, from docstrings of licensed functions (funcs.txt).
Kept: plain functions (no self/cls), 1-3 parameters, a first docstring sentence of 5-40 words in English.
Dropped: descriptions sharing a 13-token window with, or having word-set Jaccard >= 0.5 against, any
HumanEval+/MBPP+ prompt sentence (benchmark tasks are never paraphrased into training tasks).
python m2distill_tasks.py FUNCS.txt OUT.jsonl"""
import ast, json, re, sys, random
from pathlib import Path

W = re.compile(r"[a-z]+")
bench_sets, bench_grams = [], set()
for f in Path.home().joinpath(".cache/evalplus").glob("*.jsonl"):
    for line in open(f):
        t = json.loads(line)
        for sent in re.split(r"[.\n]", t["prompt"]):
            ws = W.findall(sent.lower())
            if len(ws) >= 4:
                bench_sets.append(set(ws))
            bench_grams.update(tuple(ws[i:i + 13]) for i in range(len(ws) - 12))

out, seen, st = [], set(), dict(funcs=0, kept=0, bench=0)
for code in open(sys.argv[1]).read().split("\n\n\x00\n"):
    try:
        fn = ast.parse(code).body[0]
    except (SyntaxError, IndexError, ValueError):
        continue
    if not isinstance(fn, ast.FunctionDef):
        continue
    st["funcs"] += 1
    args = [a.arg for a in fn.args.args]
    if not 1 <= len(args) <= 3 or args[0] in ("self", "cls") or fn.name.startswith(("test", "_")):
        continue
    doc = (ast.get_docstring(fn) or "").strip().split("\n\n")[0]
    sent = " ".join(re.split(r"(?<=\.)\s", " ".join(doc.split()))[0].split())
    ws = W.findall(sent.lower())
    if not 5 <= len(ws) <= 40 or sum(c.isascii() for c in sent) < 0.95 * len(sent):
        continue
    key = (fn.name, sent.lower())
    if key in seen:
        continue
    seen.add(key)
    s = set(ws)
    if any(tuple(ws[i:i + 13]) in bench_grams for i in range(len(ws) - 12)) or \
       any(len(s & b) / len(s | b) >= 0.5 for b in bench_sets):
        st["bench"] += 1; continue
    out.append({"name": fn.name, "params": args, "desc": sent})
random.Random(1).shuffle(out)
st["kept"] = len(out)
with open(sys.argv[2], "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(json.dumps(st))
