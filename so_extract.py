"""Stack Overflow (HuggingFaceH4/stack-exchange-preferences, CC BY-SA 4.0) → KHẢM tile source files.
For Python questions, every top-level `def` in an answer with score >= 1 that parses becomes one module whose
docstring is the question text (plain, first 400 chars) + attribution URL. Tiles are retrieved by those words and
checked only by fitting the task's examples (never trusted). Usage: so_extract.py OUT FILE.parquet ..."""
import ast, hashlib, html, re, sys
from pathlib import Path
import pyarrow.parquet as pq

TAG = re.compile(r"<[^>]+>")
CODE = re.compile(r"<pre[^>]*><code>(.*?)</code></pre>", re.S)


def plain(h):
    return " ".join(html.unescape(TAG.sub(" ", re.sub(r"<pre.*?</pre>", " ", h, flags=re.S))).split())


def is_py(q):
    return "lang-py" in q or re.search(r"\bpython\b", q, re.I) is not None


out = Path(sys.argv[1]); n_q = n_f = 0
for f in sys.argv[2:]:
    t = pq.read_table(f, columns=["qid", "question", "answers", "metadata"])
    for qid, q, ans, meta in zip(*(t.column(c).to_pylist() for c in ("qid", "question", "answers", "metadata"))):
        if not is_py(q):
            continue
        n_q += 1; desc = plain(q)[:400].replace('"""', "'''").replace("\\", "/")
        for a in ans or []:
            if (a.get("pm_score") or 0) < 1:
                continue
            for blk in CODE.findall(a["text"]):
                src = html.unescape(blk)
                try:
                    tree = ast.parse(src)
                except Exception:
                    continue
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and 2 <= len(node.body) <= 40 and not node.name.startswith("_"):
                        code = ast.get_source_segment(src, node)
                        if not code or "input(" in code or "open(" in code:
                            continue
                        h = hashlib.sha1(code.encode()).hexdigest()[:12]
                        url = "https://stackoverflow.com/a/%s" % a.get("answer_id")
                        (out / f"{node.name}_{h}.py").write_text(
                            f'"""{desc}\n\nSource: {url} (CC BY-SA 4.0, author {a.get("author","")})"""\n\n{code}\n')
                        n_f += 1
print({"python_questions": n_q, "functions": n_f}, flush=True)
