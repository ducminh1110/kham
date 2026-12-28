"""D-017 step 3: distil invented exercise-style functions (not taken from any benchmark) from the open teacher.
Each call asks for 8 small exercises on one topic; each exercise is kept only if (a) its code + its 3 asserts pass in
the sandbox and (b) its description shares no 13-gram and has word-Jaccard < 0.5 with every HumanEval+/MBPP+ prompt
sentence. Kept exercises become tile-ready modules in OUTDIR (m2retr adds the 13-gram code check against canonical
solutions when tiles are built).
python m2invent.py OUTDIR --calls 2000 --workers 12"""
import argparse, concurrent.futures as cf, hashlib, itertools, json, random, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2distill as D

TOPICS = """string reversal and palindromes|counting characters and words|vowels and consonants|string case conversion|
substrings and slicing|string splitting and joining|character frequency|anagrams|run-length encoding|caesar and simple ciphers|
whitespace handling|parsing numbers from strings|string padding and alignment|camel and snake case|removing duplicates from strings|
list sums and products|list maximum and minimum|list filtering by condition|list sorting with keys|list rotation|list chunking|
flattening nested lists|pairwise list operations|list intersection and union|list differences|finding duplicates in lists|
moving elements in lists|second largest or smallest|running totals and prefix sums|sliding windows|sublists and subarrays|
tuples and tuple operations|tuple conversion|dictionaries and counting|dictionary inversion|merging dictionaries|
sorting dictionaries|nested dictionaries|sets and set algebra|frequency of elements|grouping items by key|
prime numbers|divisors and factors|greatest common divisor and least common multiple|fibonacci and sequences|factorials and combinatorics|
digit manipulation|sum of digits|perfect, armstrong and special numbers|number bases and binary|bit manipulation|
even and odd numbers|integer division and remainders|rounding and floating point|powers and roots|geometric formulas|
area and perimeter|volume and surface area|unit conversion|temperature conversion|time and date arithmetic|
triangular and polygonal numbers|arithmetic and geometric series|matrix operations|matrix transposition|2D grids|
searching (linear and binary)|sorting algorithms|stacks and queues|heaps and priority queues|recursion|
dynamic programming on sequences|longest common subsequence and substrings|coin change and counting ways|
path counting in grids|greedy algorithms|intervals and ranges|brackets and balanced parentheses|regular expressions|
validating strings (emails, numbers, patterns)|text statistics|sorting strings|lexicographic order|
character codes and ASCII|counting with conditions|checking monotonic sequences|comparing lists|zip and enumerate patterns|
list comprehensions on numbers|mapping functions over lists|lambdas and higher order functions|
nth element and indexing|removing elements by condition|inserting elements|kth smallest or largest|
median, mean and mode|variance and simple statistics|percentages and ratios|money and interest calculations|
coordinates and distances|angles and trigonometry|complex numbers|fractions|polynomial evaluation|
counting inversions|permutations and combinations of lists|subsets and power sets|graph basics with adjacency lists|
trees as nested tuples|linked-list style operations on lists|string compression|word frequency|sentence manipulation|
checking types and values|boolean logic puzzles|leap years and calendars|clock and time strings|roman numerals|
sequence generation with rules|collatz and iterated functions|harmonic and special sums|number patterns|
array equilibrium and balance points|pairs with given sum|maximum subarray|two-pointer techniques|
character classes in strings|removing characters|replacing substrings|nested list sums|depth of nesting|
dictionary from two lists|list of tuples sorting|zipping and unzipping|cumulative operations on tuples""".replace("\n", "").split("|")
TOPICS = [t.strip() for t in TOPICS if t.strip()]

PROMPT = """Invent 8 different small Python exercises about: {topic}.
Variant {v}: make them different from the most common textbook examples; vary difficulty from easy to medium.
For each exercise give a JSON object on its own line with keys:
"name" (snake_case function name), "params" (list of 1-3 parameter names), "description" (one or two sentences, what the
function returns), "code" (complete function definition, standard library only, no I/O, imports inside the function),
"tests" (list of 3 assert statements calling the function with concrete inputs).
Output only the 8 JSON lines, nothing else."""

SNIPPET_PROMPT = """Here is a Python function from a licensed open-source project:
```python
{topic}
```
Inspired by the kind of data and logic in it (not by its exact purpose), invent 8 different small, self-contained
Python exercises that a programmer might be asked to write; vary difficulty from easy to medium.
For each exercise give a JSON object on its own line with keys:
"name" (snake_case function name), "params" (list of 1-3 parameter names), "description" (one or two sentences, what the
function returns), "code" (complete function definition, standard library only, no I/O, imports inside the function),
"tests" (list of 3 assert statements calling the function with concrete inputs).
Output only the 8 JSON lines, nothing else."""

W = re.compile(r"[a-z]+")


def bench_index():
    sets, grams = [], set()
    for f in Path.home().joinpath(".cache/evalplus").glob("*.jsonl"):
        for line in open(f):
            t = json.loads(line)
            for sent in re.split(r"[.\n]", t["prompt"]):
                ws = W.findall(sent.lower())
                if len(ws) >= 4:
                    sets.append(set(ws))
                grams.update(tuple(ws[i:i + 13]) for i in range(len(ws) - 12))
    return sets, grams


def call(a, k, topic, v):
    task = {"name": "x", "params": [], "desc": ""}
    a2 = argparse.Namespace(**vars(a))
    D.PROMPT_OVERRIDE = None
    body = json.dumps({"model": a.model, "temperature": 0.9, "max_tokens": 3500, "thinking": {"type": "disabled"},
                       "messages": [{"role": "user", "content": (SNIPPET_PROMPT.format(topic=topic[9:]) if topic.startswith("SNIPPET::")
                                                          else PROMPT.format(topic=topic, v=v))}]}).encode()
    import urllib.request
    for attempt in range(6):
        try:
            req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", data=body,
                                         headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception:
            time.sleep(15 * 2 ** attempt)              # free tier: back off longer on 429
    return ""


def handle(a, k, topic, v, bench):
    st = {"calls": 1}
    reply = call(a, k, topic, v)
    if not reply:
        st["api_error"] = 1; return st
    for line in reply.splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            ex = json.loads(line)
            name, desc, code, tests = ex["name"], " ".join(ex["description"].split()), ex["code"], ex["tests"]
            assert re.fullmatch(r"[a-z_][a-z0-9_]*", name) and isinstance(tests, list) and tests
            assert isinstance(code, str) and isinstance(desc, str) and all(isinstance(t, str) for t in tests)
        except Exception:
            st["format"] = st.get("format", 0) + 1; continue
        ws = W.findall(desc.lower()); s = set(ws)
        if any(tuple(ws[i:i + 13]) in bench[1] for i in range(len(ws) - 12)) or \
           any(len(s & b) / max(1, len(s | b)) >= 0.5 for b in bench[0]):
            st["bench_like"] = st.get("bench_like", 0) + 1; continue
        if not D.sandbox_ok(code.rstrip() + "\n\n" + "\n".join(t for t in tests if t.strip().startswith("assert")) + "\n"):
            st["failed"] = st.get("failed", 0) + 1; continue
        try:
            text = D.as_tile_file(code, name, desc, a.model).replace("; verified by", "; invented (" + ("snippet-seeded" if topic.startswith("SNIPPET::") else topic) + "); verified by")
        except Exception:
            st["format"] = st.get("format", 0) + 1; continue
        h = hashlib.sha1(text.encode()).hexdigest()[:12]
        Path(a.out, f"{name}_{h}.py").write_text(text)
        with open(Path(a.out) / "_tests.jsonl", "a") as g:      # N2: keep the verified asserts for property validation
            g.write(json.dumps({"file": f"{name}_{h}.py", "name": name, "desc": desc, "tests": tests}) + "\n")
        st["kept"] = st.get("kept", 0) + 1
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--calls", type=int, default=2000); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214-free")
    ap.add_argument("--base", default="https://api.tokenrouter.com/v1")
    ap.add_argument("--snippets", default="", help="jsonl of licensed functions ({'code': ...}) used as seeds")
    ap.add_argument("--topics", default="", help="file with one topic per line (default: built-in list)")
    a = ap.parse_args(); k = D.key(); Path(a.out).mkdir(parents=True, exist_ok=True)
    global TOPICS
    if a.topics:
        TOPICS = [l.strip() for l in open(a.topics) if l.strip()]
    if a.snippets:
        # OSS-Instruct style (survey 2026-12-27): seed each call with one licensed function for diversity
        TOPICS = ["SNIPPET::" + json.loads(l)["code"] for l in open(a.snippets)]
    bench = bench_index()
    jobs = list(itertools.islice(((t, v) for v in itertools.count(1) for t in TOPICS), a.start, a.start + a.calls))
    tot = {}; t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, st in enumerate(ex.map(lambda tv: handle(a, k, tv[0], tv[1], bench), jobs), 1):
            for kk, vv in st.items():
                tot[kk] = tot.get(kk, 0) + vv
            if i % 25 == 0 or i == len(jobs):
                print(json.dumps(dict(call=a.start + i, sec=int(time.time() - t0), **tot)), flush=True)
    print("DONE", json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
