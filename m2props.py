"""N2 (research/survey-labs-2026-12-27.md): a "constitution" of executable properties.

The open teacher (D-017) writes general properties that link words in a task description to a checkable relation
between a function's arguments and its return value ("unique" -> no repeated items in the output). It never sees a
benchmark task: it is asked per programming domain. A property is kept only if, on self-made exercises whose
description contains its trigger words, the verified solution satisfies it on every assert input (precision >= 0.9,
>= 15 triggers). Everything that runs generated code runs in bubblewrap (no network, read-only FS, memory cap).

  python m2props.py ask  OUT.jsonl            # teacher writes properties (network: teacher API only)
  python m2props.py validate PROPS.jsonl TESTS.jsonl... OUT.json   # sandboxed precision check
"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2distill as D

DOMAINS = ["lists and sequences", "strings and characters", "integers and arithmetic", "dictionaries and counting",
           "sets and membership", "sorting and ordering", "searching and indexing", "tuples and pairs",
           "numbers: digits, divisibility, primes", "filtering and selecting elements", "grouping and splitting",
           "min, max and ranges", "boolean checks on collections", "nested lists and matrices",
           "floating point and rounding", "words and sentences"]

PROMPT = """Programming task descriptions often contain words that imply a checkable relation between the
function's inputs and its return value. Domain: {domain}.
Write 10 such properties. For each, one JSON object per line with keys:
"words": list of 1-3 lowercase trigger words or short phrases exactly as they would appear in a description
(e.g. "unique", "in place", "reverse"), all must appear for the property to apply;
"meaning": one short sentence;
"check": a complete Python function `def prop(args, out):` (args is the tuple of positional arguments) that returns
False only when the output clearly violates the property and True otherwise (also True when it cannot judge, e.g.
unexpected types). Standard library only, no I/O, never raise (wrap in try/except returning True).
Properties must be general (true for every correct function whose description uses the words), not task-specific.
Output only the 10 JSON lines."""


def ask(out):
    k = D.key(); base = "https://api.tokenrouter.com/v1"; model = "deepseek/deepseek-v4.1-flash-1214-free"
    with open(out, "a") as g:
        for dom in DOMAINS:
            body = json.dumps({"model": model, "temperature": 0.3, "max_tokens": 3500, "thinking": {"type": "disabled"},
                               "messages": [{"role": "user", "content": PROMPT.format(domain=dom)}]}).encode()
            txt = ""
            for att in range(6):
                try:
                    req = urllib.request.Request(base + "/chat/completions", data=body,
                                                 headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=180) as r:
                        txt = json.load(r)["choices"][0]["message"]["content"] or ""
                    break
                except Exception:
                    time.sleep(15 * 2 ** att)
            n = 0
            for line in txt.splitlines():
                line = line.strip().strip(",")
                if not line.startswith("{"):
                    continue
                try:
                    p = json.loads(line)
                    assert isinstance(p["words"], list) and p["words"] and "def prop(" in p["check"]
                except Exception:
                    continue
                p["words"] = [w.lower().strip() for w in p["words"]]; p["domain"] = dom
                g.write(json.dumps(p) + "\n"); n += 1
            print(dom, n, flush=True)


RUNNER = r'''
import json, sys
props = json.load(open(sys.argv[1])); ex = json.load(open(sys.argv[2]))
res = {}
for e in ex:
    calls = []
    g = {}
    try:
        exec(e["code"], g)
        f = g[e["name"]]
        def rec(*a, _f=f):
            o = _f(*a); calls.append((a, o)); return o
        g2 = dict(g); g2[e["name"]] = rec
        for t in e["tests"]:
            try:
                exec(t, g2)
            except Exception:
                pass
    except Exception:
        continue
    for pi in e["props"]:
        pg = {}
        try:
            exec(props[pi]["check"], pg); pr = pg["prop"]
            ok = all(bool(pr(a, o)) for a, o in calls) if calls else None
        except Exception:
            ok = None
        if ok is not None:
            res.setdefault(str(pi), []).append(ok)
print(json.dumps(res))
'''


def triggers(p, desc):
    d = " " + " ".join(re.findall(r"[a-z]+", desc.lower())) + " "
    return all((" " + " ".join(re.findall(r"[a-z]+", w)) + " ") in d for w in p["words"])


def validate(props_f, tests_fs, out):
    props = [json.loads(l) for l in open(props_f)]
    ex = []
    for tf in tests_fs:
        corpus = Path(tf).parent
        for line in open(tf):
            t = json.loads(line)
            fp = corpus / t["file"]
            if not fp.exists():
                continue
            hit = [i for i, p in enumerate(props) if triggers(p, t["desc"])]
            if hit:
                ex.append({"name": t["name"], "code": fp.read_text(), "tests": t["tests"], "props": hit})
    print("exercises with a triggered property:", len(ex), flush=True)
    os.makedirs("/mnt/data/kham/sbx", exist_ok=True)
    agg = {}
    for c in range(0, len(ex), 200):
        with tempfile.TemporaryDirectory(dir="/mnt/data/kham/sbx") as d:
            Path(d, "r.py").write_text(RUNNER)
            json.dump(props, open(Path(d, "p.json"), "w")); json.dump(ex[c:c + 200], open(Path(d, "e.json"), "w"))
            cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", d, d, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--unshare-net", "--unshare-pid", "--die-with-parent", "prlimit", "--as=1073741824", "--",
                   sys.executable, "-I", "-S", d + "/r.py", d + "/p.json", d + "/e.json"]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=300, start_new_session=True, text=True)
                part = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception as e:
                print("chunk failed", c, str(e)[:100]); continue
        for k, v in part.items():
            agg.setdefault(k, []).extend(v)
    keep = []
    for k, v in agg.items():
        p = props[int(k)]; prec = sum(v) / len(v)
        p.update(n=len(v), precision=round(prec, 3))
        if len(v) >= 15 and prec >= 0.9:
            keep.append(p)
    json.dump({"kept": keep, "all": [dict(props[int(k)], n=len(v), precision=round(sum(v) / len(v), 3))
                                     for k, v in agg.items()]}, open(out, "w"), indent=1)
    print(json.dumps({"properties": len(props), "triggered": len(agg), "kept": len(keep)}))


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask(sys.argv[2])
    else:
        validate(sys.argv[2], sys.argv[3:-1], sys.argv[-1])
