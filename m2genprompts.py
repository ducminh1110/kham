"""D-016: generation prompts for the dev half (HumanEval+: the task prompt; MBPP+: a stub whose docstring is the
task text and its shown assert). Parameters of MBPP stubs are a0, a1, ... as in m2search.
python m2genprompts.py OUT.jsonl"""
import ast, hashlib, json, sys
from pathlib import Path


def half(tid):
    return "dev" if int(hashlib.sha1(tid.encode()).hexdigest(), 16) % 2 == 0 else "test"


out = open(sys.argv[1], "w"); n = 0
for f, ds in (("HumanEvalPlus-v0.1.10.jsonl", "humaneval"), ("MbppPlus-v0.2.0.jsonl", "mbpp")):
    for line in open(Path.home() / ".cache/evalplus" / f):
        t = json.loads(line)
        if half(t["task_id"]) != "dev":
            continue
        if ds == "humaneval":
            p = t["prompt"]
        else:
            text = t["prompt"].strip().strip('"').strip()
            lines = [l for l in text.split("\n") if l.strip()]
            asrt = [l for l in lines if l.strip().startswith("assert")]
            desc = " ".join(l.strip() for l in lines if not l.strip().startswith("assert"))
            k = 1
            if asrt:
                try:
                    tree = ast.parse(asrt[0].strip())
                    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == t["entry_point"]]
                    k = len(calls[0].args) if calls else 1
                except SyntaxError:
                    pass
            params = ", ".join(f"a{i}" for i in range(k))
            p = f'def {t["entry_point"]}({params}):\n    """{desc}\n    {asrt[0].strip() if asrt else ""}\n    """\n'
        out.write(json.dumps({"task_id": t["task_id"], "dataset": ds, "prompt": p}) + "\n"); n += 1
print(n)
