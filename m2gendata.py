"""D-016 data: Python functions with a docstring from the licensed corpora (DATA.md), decontaminated.
Each kept function is written whole (signature, docstring, body), as an HumanEval-style prompt + completion.
Dropped: benchmark files (m2decon.is_benchmark), functions sharing a 13-token window with any HumanEval+/MBPP+
prompt or canonical solution, exact duplicates, > 2,500 characters.
python m2gendata.py OUT.txt ROOT [ROOT ...]"""
import ast, hashlib, io, json, sys, tokenize
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2decon import is_benchmark


def toks(s):
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(s).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return s.split()


bad = set()
for f in Path.home().joinpath(".cache/evalplus").glob("*.jsonl"):
    for line in open(f):
        t = json.loads(line)
        for txt in (t["prompt"], t["canonical_solution"]):
            tt = toks(txt)
            bad.update(tuple(tt[i:i + 13]) for i in range(len(tt) - 12))

out = open(sys.argv[1], "w"); seen = set(); st = dict(files=0, bench=0, funcs=0, kept=0, leak=0, dup=0, long=0)
for root in sys.argv[2:]:
    for f in sorted(Path(root).rglob("*.py")):
        try:
            src = f.read_text(errors="replace")
        except OSError:
            continue
        st["files"] += 1
        if is_benchmark(f, src):
            st["bench"] += 1; continue
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or not ast.get_docstring(fn):
                continue
            st["funcs"] += 1
            try:
                code = ast.unparse(fn)
            except Exception:
                continue
            if len(code) > 2500:
                st["long"] += 1; continue
            h = hashlib.sha1(code.encode()).digest()
            if h in seen:
                st["dup"] += 1; continue
            seen.add(h)
            tt = toks(code)
            if any(tuple(tt[i:i + 13]) in bad for i in range(len(tt) - 12)):
                st["leak"] += 1; continue
            out.write(code + "\n\n\x00\n"); st["kept"] += 1
print(json.dumps(st))
