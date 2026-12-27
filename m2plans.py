"""KHAM-KL part 2 (research/kham-planning.md): teacher-made plans. For a verified teacher exercise (description,
code, its own asserts), the open teacher (DeepSeek, MIT, D-017) rewrites the solution as 2-4 small helper functions,
each with a one-line docstring saying what it returns, plus a main function with the same name and parameters that
only calls the helpers. Kept only if the whole rewrite passes the exercise's own asserts in the sandbox. Output:
one tile-ready module per plan (helpers become step-level tiles with their own descriptions) and plans.jsonl
(task description, ordered step docstrings, glue code) for plan retrieval. Self-made validation sources are
excluded; no benchmark data is read except for the 13-gram / Jaccard filter.
python m2plans.py OUTDIR --exclude selfval.jsonl --calls 1500 --workers 4"""
import argparse, ast, concurrent.futures as cf, hashlib, json, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2distill as D
import m2invent as I

PROMPT = """Here is a small Python function with its description:
Description: {desc}
```python
{code}
```
Rewrite it as a short plan: 2 to 4 small helper functions plus a main function.
Rules: each helper does one clear step and has a one-line docstring that says what it returns in plain generic
words (not mentioning this task); helpers take plain values and return plain values; the main function keeps the
name `{name}` and the same parameters and is a short pipeline with no loops: each line assigns the result of one
helper applied to the parameters or to earlier results, and the last line returns a result. Put every loop inside a
helper.
Standard library only, imports inside functions, no I/O. The rewritten code must behave exactly like the original.
Output only one Python code block containing the helpers followed by the main function."""


def seeds(roots, exclude):
    out = []
    for r in roots:
        tf = Path(r) / "_tests.jsonl"
        if not tf.exists():
            continue
        for line in open(tf):
            try:
                t = json.loads(line)
            except ValueError:
                continue
            src = Path(r).name + "/" + t["file"]
            if src in exclude:
                continue
            f = Path(r) / t["file"]
            if not f.exists():
                continue
            code = f.read_text(errors="replace")
            m = re.search(r"^def " + re.escape(t["name"]) + r"\(.*", code, re.S | re.M)
            if not m:
                continue
            body = m.group(0)
            n = sum(1 for l in body.splitlines() if l.strip() and not l.strip().startswith(("#", '"""')))
            if n < 6 or not re.search(r"\b(for|while)\b", body):        # multi-step functions only
                continue
            out.append(dict(src=src, name=t["name"], desc=t["desc"], code=body, tests=t["tests"]))
    return out


def ask(a, k, s):
    body = json.dumps({"model": a.model, "temperature": 0.3, "max_tokens": 2500, "thinking": {"type": "disabled"},
                       "messages": [{"role": "user", "content": PROMPT.format(desc=s["desc"], code=s["code"], name=s["name"])}]}).encode()
    import urllib.request
    for attempt in range(6):
        try:
            req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", data=body,
                                         headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception:
            time.sleep(15 * 2 ** attempt)
    return ""


def handle(a, k, s, bench):
    reply = ask(a, k, s)
    m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
    if not m:
        return {"format": 1}
    code = m.group(1)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"format": 1}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    main = [f for f in fns if f.name == s["name"]]
    helpers = [f for f in fns if f.name != s["name"]]
    if len(main) != 1 or not 2 <= len(helpers) <= 4 or any(not ast.get_docstring(h) for h in helpers):
        return {"shape": 1}
    called = {n.func.id for n in ast.walk(main[0]) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    if sum(1 for h in helpers if h.name in called) < 2 or any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(main[0])):
        return {"shape": 1}
    for h in helpers:
        ws = I.W.findall(ast.get_docstring(h).lower()); st = set(ws)
        if any(tuple(ws[i:i + 13]) in bench[1] for i in range(len(ws) - 12)) or \
           any(len(st & b) / max(1, len(st | b)) >= 0.5 for b in bench[0] if len(st) >= 4):
            return {"bench_like": 1}
    if not D.sandbox_ok(code.rstrip() + "\n\n" + "\n".join(t for t in s["tests"] if t.strip().startswith("assert")) + "\n"):
        return {"failed": 1}
    h = hashlib.sha1(code.encode()).hexdigest()[:12]
    head = (f"# plan (KHAM-KL) distilled (D-017) from {a.model}; rewrite of {s['src']}; verified by its own asserts "
            f"in the sandbox\n")
    Path(a.out, f"plan_{s['name']}_{h}.py").write_text(head + code)
    order = [f.name for f in helpers]
    rec = dict(file=f"plan_{s['name']}_{h}.py", src=s["src"], name=s["name"], desc=s["desc"],
               steps=[dict(name=f.name, doc=ast.get_docstring(f).splitlines()[0], args=[x.arg for x in f.args.args])
                      for f in helpers], main=ast.unparse(main[0]), helpers_called=sorted(called & set(order)))
    with open(Path(a.out) / "plans.jsonl", "a") as g:
        g.write(json.dumps(rec) + "\n")
    return {"kept": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--exclude", default="")
    ap.add_argument("--roots", default="")
    ap.add_argument("--calls", type=int, default=1500); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash"); ap.add_argument("--base", default="https://api.tokenlab.amd.com/v1")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    exclude = set()
    if a.exclude:
        for line in open(a.exclude):
            exclude.add(json.loads(line)["src"].split(":")[0])
    roots = a.roots.split(":") if a.roots else sorted(str(p) for p in Path("/mnt/data/kham").glob("corpus_*") if (p / "_tests.jsonl").exists())
    S = seeds(roots, exclude)
    random.Random(7).shuffle(S)
    S = S[a.start:a.start + a.calls]
    print(json.dumps({"seeds": len(S), "excluded_sources": len(exclude)}), flush=True)
    k = D.key()
    bench = I.bench_index()
    tot = {}; t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, st in enumerate(ex.map(lambda s: handle(a, k, s, bench), S), 1):
            for x, v in st.items():
                tot[x] = tot.get(x, 0) + v
            if i % 25 == 0:
                print(json.dumps(dict(call=i, sec=int(time.time() - t0), **tot)), flush=True)
    print(json.dumps(dict(done=len(S), **tot)), flush=True)


if __name__ == "__main__":
    main()
