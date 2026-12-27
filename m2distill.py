"""D-017 step 2: distil verified tiles from a permissively licensed open model over an OpenAI-compatible API.
For each task (m2distill_tasks.py): ask for one self-contained stdlib-only function + 3 asserts; run it in the
bubblewrap sandbox (no network, read-only FS, 10 s, 512 MB); keep only functions whose own asserts pass.
Kept functions are written as .py files (docstring = task description, header = provenance) into OUTDIR, which
m2retr.py then reads as an extra root (so m2decon and the 13-gram filter apply again).
Key: TOKENROUTER_API_KEY from ~/.config/kham/tokenrouter.env (never in the repo or logs).
python m2distill.py TASKS.jsonl OUTDIR --model M --base URL --n 2000 --workers 4"""
import argparse, ast, concurrent.futures as cf, hashlib, json, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

PROMPT = """Write one self-contained Python 3 function.
Name: {name}
Parameters: {params}
Task: {desc}
Rules: standard library only; no I/O, no network, no randomness; put any imports inside the function.
After the function, write exactly 3 `assert` lines that call it with concrete inputs and check the result.
Reply with a single ```python code block and nothing else."""


def key():
    # provider is chosen by KHAM_KEYFILE (default tokenrouter); each file holds one "export NAME=value" line
    f = os.environ.get("KHAM_KEYFILE", str(Path.home() / ".config/kham/tokenrouter.env"))
    for line in open(f):
        if line.startswith("export ") and "_API_KEY=" in line:
            return line.split("=", 1)[1].strip()
    raise SystemExit("no key")


def ask(a, k, task):
    body = json.dumps({"model": a.model, "temperature": 0.2, "max_tokens": 900, "thinking": {"type": "disabled"},
                       "messages": [{"role": "user", "content": PROMPT.format(name=task["name"], params=", ".join(task["params"]), desc=task["desc"])}]}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", data=body,
                                         headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception as e:                                   # rate limits / transient errors: back off
            err = str(e)
            time.sleep(5 * 2 ** attempt)
    return "ERROR " + err[:200]


def sandbox_ok(code):
    os.makedirs("/mnt/data/kham/sbx", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/mnt/data/kham/sbx") as d:   # not under /tmp: the sandbox mounts a fresh tmpfs there
        Path(d, "t.py").write_text(code)
        cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", d, d, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--unshare-net", "--unshare-pid", "--die-with-parent", "prlimit", "--as=536870912", "--",
               sys.executable, "-I", "-S", d + "/t.py"]
        try:
            return subprocess.run(cmd, capture_output=True, timeout=10, start_new_session=True).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def one(a, k, task, out):
    reply = ask(a, k, task)
    if reply.startswith("ERROR"):
        return "api_error", reply
    m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
    code = (m.group(1) if m else reply).strip() + "\n"
    if f"def {task['name']}(" not in code or code.count("assert ") < 1:
        return "format", None
    if not sandbox_ok(code):
        return "failed", None
    body = "\n".join(l for l in code.split("\n") if not l.lstrip().startswith("assert ")).rstrip() + "\n"
    try:
        text = as_tile_file(body, task["name"], task["desc"], a.model)
    except (SyntaxError, ValueError):
        return "format", None
    h = hashlib.sha1(text.encode()).hexdigest()[:12]
    Path(out, f"{task['name']}_{h}.py").write_text(text)
    return "kept", None


def as_tile_file(body, name, desc, model):
    """Module text the tile builder accepts: imports hoisted out of the function (builder rejects in-function
    imports), the task description as the function's own docstring, provenance as a comment."""
    tree = ast.parse(body)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not fns:
        raise ValueError("no function")
    fn = fns[0]; hoisted = []
    for n in list(fn.body):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            fn.body.remove(n); hoisted.append(n)
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) \
            and isinstance(fn.body[0].value.value, str):
        fn.body.pop(0)
    fn.body.insert(0, ast.Expr(ast.Constant(desc)))
    if len(fn.body) == 1:
        fn.body.append(ast.Pass())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))] + hoisted
    rest = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    mod = ast.Module(body=top + rest, type_ignores=[])
    return f"# distilled (D-017) from {model}; verified by its own asserts in the sandbox\n" + ast.unparse(mod) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks"); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); k = key(); os.makedirs(a.out, exist_ok=True)
    tasks = [json.loads(l) for l in open(a.tasks)][a.skip:a.skip + a.n]
    st = {}; t0 = time.time(); last_err = None
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, a, k, t, a.out) for t in tasks]
        for i, f in enumerate(cf.as_completed(futs), 1):
            r, e = f.result(); st[r] = st.get(r, 0) + 1
            last_err = e or last_err
            if i % 50 == 0 or i == len(tasks):
                print(json.dumps(dict(done=i, sec=int(time.time() - t0), **st)), flush=True)
                if st.get("api_error", 0) > 0.5 * i and i >= 50:
                    print("too many API errors, last:", (last_err or "")[:200].replace(k, "***"), flush=True); break
    print("DONE", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
