"""M2 option B (D-006): example-guided program search (R0, no learned weights).

For each task: parse input/output examples written in the prompt (doctest lines, 'f(x) ➞ y', 'f(x) == y',
'assert f(x) == y'); enumerate typed expressions bottom-up over the parameters, constants and a small library
(len, sum, sorted, min, max, abs, str/int, string methods, arithmetic, comparisons, comprehensions with a filter);
merge expressions that give the same outputs on the examples (observational equivalence); stop at the first
expression whose outputs equal every expected output; prefer the shortest (MDL). The answer is 'return EXPR'.
Tasks without parseable examples get no attempt ('pass').

The whole search runs inside a bubblewrap sandbox (no network, read-only FS) because it evaluates expressions.
  bwrap ... python kham/m2search.py --dataset humaneval --tag m2_he_search
"""
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")   # one BLAS thread: small address space under RLIMIT_AS
import argparse, ast, json, os, re, resource, signal, sys, time, textwrap, copy
# hard memory cap: a runaway expression ('s' * 10**9) raises MemoryError instead of reaching the OOM killer
try:
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
except (ValueError, OSError):            # macOS does not enforce RLIMIT_AS; the runner VM is the bound there
    pass
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="humaneval", choices=["humaneval", "mbpp", "dream"])
ap.add_argument("--dream_file", default="dream.jsonl", help="dream tasks in $KHAM_M2 (m2dream.py)")
ap.add_argument("--n_ex", type=int, default=1, help="dream: examples shown to the search")
ap.add_argument("--verifier", default="verifier.json", help="assets file for --select learned")
ap.add_argument("--tag", required=True)
ap.add_argument("--budget", type=float, default=20.0, help="seconds per task")
ap.add_argument("--max_exprs", type=int, default=300_000)
ap.add_argument("--evals", type=int, default=0, help="deterministic budget: max candidate evaluations per task (0: off)")
ap.add_argument("--assert_forms", type=int, default=0, help="1: also read 'assert f(x)', 'assert not f(x)', '(f(x)) == y'")
ap.add_argument("--tile_checks", type=int, default=0, help="1: drop constant-predicate tiles and prefer fewer boundary crashes; 2: boundary preference only")
ap.add_argument("--funcs", default="funcs.json.gz", help="tile store in assets/")
ap.add_argument("--profile", type=int, default=0, help="v1: weight words by how many merged descriptions use them")
ap.add_argument("--scan_file", default="", help="R-0148: precomputed whole-store fits {task_id: [src,...]} used only when nothing else was found")
ap.add_argument("--dump_ex", default="", help="write {task_id, examples} per task and stop (input for store_scan.py)")
ap.add_argument("--exclude_own", type=int, default=0, help="self-made validation: hide the exercise's own tiles")
ap.add_argument("--split_bank", type=int, default=0, help="A6 #8: keep an extra representative per merged value (1 probe-split, 2 random control)")
ap.add_argument("--forked", type=int, default=1, help="one forked process per task (hard kill); 0 = old Pool")
ap.add_argument("--mc", type=int, default=0, help="M-C spec-anchored one-site repair of the chosen tile")
ap.add_argument("--ma", type=int, default=0, help="M-A element-level map/filter deduction: 1 when no tile fits, 2 before tiles")
ap.add_argument("--exclude_src", default="", help="validation sets (0b): hide tiles whose source matches this regex")
ap.add_argument("--dump_fits", type=int, default=0, help="write every fitting tile per task (choice-model data)")
ap.add_argument("--choice_w", default="choice_w.json", help="weights for --tile_pick learned (assets/)")
ap.add_argument("--bool_rank", type=int, default=0, help="yes/no tasks: only tiles with word rank below this")
ap.add_argument("--min_cov", type=float, default=0.0, help="yes/no tasks: minimum task-word coverage of a fitting tile")
ap.add_argument("--min_cov_other", type=float, default=0.0)
ap.add_argument("--stem", type=float, default=0, help="light stemming in word retrieval")
ap.add_argument("--max_fit", type=int, default=8, help="stop after this many fitting tiles (choice sees only these)")
ap.add_argument("--agree_files", type=int, default=0, help="count each distilled file as its own source")
ap.add_argument("--guide", type=int, default=0, help="E1: order and prune search operators by a per-task grammar from the top-20 retrieved tiles; value = operators kept per list")
ap.add_argument("--depth", type=int, default=2, help="expression search depth (levels above L0)")
ap.add_argument("--funcs_fb", default="", help="R-0125: fallback tile store, searched only when all routes fail")
ap.add_argument("--tcompose", type=int, default=0, help="KHAM-S2b: two-step template plans T2(T1(..)) when one step fails")
ap.add_argument("--tfill_ops", type=float, default=0, help="R-0167: seconds for one-operator-hole templates (last route)")
ap.add_argument("--tfill_ops_ctrl", type=int, default=0, help="R-0167 control: same seconds on constant-only templates")
ap.add_argument("--tfill", type=float, default=0, help="KHAM-S2: seconds for template filling with abstracted constants")
ap.add_argument("--vote", type=int, default=0, help="R-0133: behaviour voting over all synthesized programs")
ap.add_argument("--fold_split", type=int, default=0, help="KHAM-S1c: comprehension shape + tuple sub-goal splitting")
ap.add_argument("--fold", type=float, default=0, help="KHAM-S1: seconds for accumulator-loop synthesis (m2fold.py) when tiles and expressions fail")
ap.add_argument("--text_consts", type=int, default=0, help="R-0118: integers named in the task description become search constants")
ap.add_argument("--const_first", type=int, default=0, help="R-0118: yes/no tasks with <= 2 examples: an expression using a text constant beats tiles")
ap.add_argument("--plans", default="", help="KHAM-KL P2: plans json.gz in assets; when no tile fits, assemble retrieved plans step by step")
ap.add_argument("--plan_top", type=int, default=8)
ap.add_argument("--step_top", type=int, default=6)
ap.add_argument("--repair", type=int, default=0, help="no tile fits: try single AST edits of the top-N word-ranked tiles (R-0101)")
ap.add_argument("--agree_cap", type=int, default=2, help="hybrid: agreement above this does not outrank word match")
ap.add_argument("--gen", default="", help="D-016: jsonl of generated completions per task (m2gru.py sample)")
ap.add_argument("--compose", type=int, default=0, help="D-015: top-K tiles per arity as search primitives")
ap.add_argument("--oracle", type=int, default=0, help="analysis: dump up to N fitting tiles per task as samples")
ap.add_argument("--seq_ex", type=int, default=0, help="add examples from sequences listed in the task text")
ap.add_argument("--tile_pick", default="agree", choices=["agree", "text", "hybrid", "learned", "mdl"])
ap.add_argument("--sem", type=float, default=0.0, help="weight of sentence-meaning cosine in tile retrieval")
ap.add_argument("--expand", type=int, default=3, help="add up to N near words per task word (lang_en.npz)")
ap.add_argument("--expand_min", type=float, default=0.45)
ap.add_argument("--recalias", type=int, default=0, help="R-0143: bind a self-recursive tile's original name to _tile")
ap.add_argument("--langfile", default="lang_en.npz", help="word-meaning asset for --expand/--sem (R-0140: lang_en_big.npz)")
ap.add_argument("--retr", type=int, default=0, help="N > 0: if search finds nothing, test the top-N function tiles (D-010); N < 0: test the top-|N| tiles first and use a fitting tile before the search")
ap.add_argument("--select", default="rank", choices=["rank", "cluster", "spec", "learned"],
                help="cluster: run all matches on mutated inputs, pick the largest group of equal behaviour (D-007 F)")
ap.add_argument("--rank", default="short", choices=["short", "prior"],
                help="short: first (shortest) match; prior: collect up to K matches, rank by the docstring-code PMI prior")
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--dump", action="store_true", help="also write every match per task (diagnostics: oracle@k)")
ap.add_argument("--sketch", type=int, default=0, help="1: hand-written sketches (R-0024); 2: mined sketches before the search (R-0025); 3: mined sketches after it, own budget; 4: mined subset; 5: hand-written + mined subset")
ap.add_argument("--mined_budget", type=float, default=0.5, help="sketch 3: extra budget share for mined templates")
ap.add_argument("--workers", type=int, default=1, help="processes; each task keeps its own full time budget")
ap.add_argument("--shard", default="0/1", help="i/n: this job takes every n-th task starting at i")
ap.add_argument("--prior", default="prior.json", help="file in $KHAM_M2 (default /mnt/data/kham/m2) made by m2prior.py")
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"],
                help="sha1(task_id) %% 2: 0 = dev, 1 = test (confirmation only, see TEST_LOG.md)")
args = ap.parse_args()
OUT = Path(os.environ.get("KHAM_M2", "/mnt/data/kham/m2"))

SEP = re.compile(r"\s*(?:➞|==>|#\s*=>|==|->|=>|⇒|→|should return|returns|=)\s*")


def call_span(s, name):
    """(args_text, end) for the first 'name(' ... ')' with balanced brackets, or None."""
    m = re.search(r"(?<![\w.])" + re.escape(name) + r"\s*\(", s)
    if not m:
        return None
    i = m.start(); j = m.end() - 1; depth = 0
    for k in range(j, len(s)):
        c = s[k]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k], k + 1
    return None


def lit(t):
    try:
        return True, ast.literal_eval(t.strip().rstrip(".,;"))
    except Exception:
        return False, None


def parse_examples(prompt, name):
    ex = []
    lines = prompt.split("\n")
    for i, l in enumerate(lines):
        s = l.strip().lstrip(">").strip()
        if s.startswith("assert "):
            s = s[7:]
        cs = call_span(s, name)
        if not cs:
            continue
        a_txt, end = cs
        ok, a = lit("(" + a_txt + ",)") if a_txt.strip() else (True, ())
        if not ok:
            continue
        rest = s[end:]
        pre = s[:s.find(a_txt) if a_txt else 0]
        # standard assert idioms: "assert f(x)" -> True, "assert not f(x)" -> False, "(f(x)) == y"
        if args.assert_forms:
            head = re.sub(r"\s*" + re.escape(name) + r"\s*\($", "", pre).strip()
            if l.strip().startswith("assert") and not rest.strip().lstrip(")").strip():
                if head in ("", "("):
                    ex.append((tuple(a), True)); continue
                if head in ("not", "not ("):
                    ex.append((tuple(a), False)); continue
            if head == "(" and rest.lstrip().startswith(")"):
                rest = rest.lstrip()[1:]
        m = SEP.match(rest)
        out_txt = rest[m.end():] if m and m.end() > 0 and rest[m.end():].strip() else None
        if out_txt is None and l.strip().startswith(">>>") and i + 1 < len(lines):
            out_txt = lines[i + 1].strip()
        if not out_txt:
            continue
        ok, o = lit(out_txt)
        if not ok and args.assert_forms and "=" in out_txt:
            ok, o = lit(out_txt.rsplit("=", 1)[1])           # "-> 19 - 5 - 6 = 8": the value after the last '='
        if not ok and args.assert_forms:
            ok, o = lit(re.split(r"\s+(?:\(|#|because|since)", out_txt)[0])   # trailing remark after the value
        if ok:
            ex.append((tuple(a), o))
    seen = set(); uniq = []
    for a, o in ex:
        k = repr((a, o))
        if k not in seen:
            seen.add(k); uniq.append((a, o))
    return uniq


GEN = None


def gen_tiles(tid, params):
    """Generated completions (m2gru.py sample) for this task as tiles `_tile(params)` (docstring-free bodies)."""
    global GEN
    if GEN is None:
        GEN = {}
        import gzip
        for line in (gzip.open(args.gen, "rt") if args.gen.endswith(".gz") else open(args.gen)):
            r = json.loads(line); GEN[r["task_id"]] = r["completions"]
    out, seen = [], set()
    for c in GEN.get(tid, []):
        body = c.rstrip()
        if not body.strip():
            continue
        code = f"def _tile({', '.join(params)}):\n" + body + "\n"
        try:
            ast.parse(code)
        except (SyntaxError, ValueError):
            continue
        if code not in seen:
            seen.add(code); out.append(code)
    return out


def factory(name, code):
    """A tile as a closed definition `name` (its helpers and imports stay local), for composing pieces."""
    return f"def _mk_{name}():\n" + textwrap.indent(code, "    ") + f"\n    return _tile\n{name} = _mk_{name}()\n"


def compose_pieces(prompt, n_params):
    """Top-K retrieved tiles of arity 1 (T0..) and 2 (B0..) as callables for the search (D-015)."""
    comp, defs = {}, {}
    for ar, pre in ((1, "T"), (2, "B")):
        if ar == 2 and n_params < 2:
            continue
        codes, _, _ = retrieve(prompt, ar, args.compose)
        for i, code in enumerate(codes):
            nm = f"{pre}{i}"; src = factory(nm, code); ns = dict(GLOBS)
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            try:
                exec(src, ns)
                comp[nm] = ns[nm]; defs[nm] = src
            except (Exception, TO):
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    return comp, defs


def seq_examples(prompt, ex):
    """Task text that lists a sequence ('the nth X number: 0, 1, 1, 3, 5, 11, ...') gives f(i) = seq[i] for a
    one-integer function. The index offset (0 or 1) must agree with every given example; else nothing is added."""
    if not ex or any(len(a) != 1 or type(a[0]) is not int or type(o) is not int for a, o in ex):
        return []
    text = "\n".join(l for l in prompt.split("\n") if "assert" not in l and ">>>" not in l)
    out = []
    for m in re.finditer(r"(-?\d+(?:\s*,\s*-?\d+){4,})", text):
        seq = [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
        for off in (0, 1):
            if all(0 <= a[0] - off < len(seq) and seq[a[0] - off] == o for a, o in ex):
                have = {a[0] for a, _ in ex}
                out += [((i + off,), v) for i, v in enumerate(seq) if i + off not in have]
                break
        if out:
            break
    return out[:12]


def nl_examples(prompt, params):
    """Examples written in words (task-text understanding, generic forms):
    'For p = v[, q = w][,] ... the output/result should be V' and 'Input: p : v ... Output: V' blocks."""
    ex = []
    if not params:
        return ex
    for l in prompt.split("\n"):
        m = re.search(r"\bFor\s+(.*?)\s*,?\s+the\s+(?:output|result|answer)\s+(?:should|will)\s+be\s+(.+?)\.?\s*$", l.strip())
        if not m:
            continue
        vals = {}
        for p in params:
            mm = re.search(r"(?<![\w])" + re.escape(p) + r"\s*=\s*", m.group(1))
            if not mm:
                break
            rest = m.group(1)[mm.end():]
            # longest prefix of rest that is a literal
            got = None
            for k in range(len(rest), 0, -1):
                ok, v = lit(rest[:k])
                if ok:
                    got = v; break
            if got is None and not (ok and rest[:1]):
                break
            vals[p] = got
        if len(vals) != len(params):
            continue
        ok, o = lit(m.group(2))
        if ok:
            ex.append((tuple(vals[p] for p in params), o))
    # Input / Output blocks
    blocks = re.split(r"\n\s*(?:Example\s*\d*:?)?\s*\n", prompt)
    for b in re.finditer(r"Input:\s*(.*?)\n?\s*Output:\s*([^\n]+)", prompt, re.S):
        inp, out = b.group(1), b.group(2).strip()
        vals = []
        if len(params) == 1 and lit(inp.strip())[0] and inp.strip():
            vals = [lit(inp.strip())[1]]
        else:
            for p in params:
                mm = re.search(r"(?<![\w])" + re.escape(p) + r"\s*[:=]\s*([^\n]+)", inp)
                ok, v = lit(mm.group(1)) if mm else (False, None)
                if not ok:
                    vals = []; break
                vals.append(v)
        ok, o = lit(out)
        if vals and ok:
            ex.append((tuple(vals), o))
    seen = set(); uniq = []
    for a, o in ex:
        k = repr((a, o))
        if k not in seen:
            seen.add(k); uniq.append((a, o))
    return uniq


class TO(BaseException):          # not an Exception: tile code with `except Exception` cannot swallow it
    pass


def _alarm(*_):
    raise TO()


signal.signal(signal.SIGALRM, _alarm)

UN = [("len({})", None), ("sum({})", None), ("sorted({})", None), ("sorted({}, reverse=True)", None),
      ("min({})", None), ("max({})", None), ("abs({})", None), ("str({})", None), ("int({})", None),
      ("list(reversed({}))", None), ("{}[::-1]", None), ("{}.lower()", None), ("{}.upper()", None),
      ("{}.split()", None), ("' '.join({})", None), ("''.join({})", None), ("set({})", None),
      ("sorted(set({}))", None), ("len(set({}))", None), ("not {}", None), ("{} % 2 == 0", None),
      ("{} % 2 == 1", None), ("{}[0]", None), ("{}[-1]", None), ("{}[1:]", None), ("{}[:-1]", None),
      ("{}.strip()", None), ("{}.swapcase()", None), ("bin({})[2:]", None), ("{} ** 2", None),
      ("list({})", None), ("float({})", None), ("round({})", None), ("any({})", None), ("all({})", None)]
BIN = ["({} + {})", "({} - {})", "({} * {})", "({} // {})", "({} % {})", "({} == {})", "({} < {})", "({} > {})",
       "({} <= {})", "({} >= {})", "({} in {})", "({} and {})", "({} or {})", "{}.count({})", "{}[{}]",
       "{}[:{}]", "{}[{}:]", "max({}, {})", "min({}, {})", "({} / {})", "{}.split({})", "{}.join({})",
       "{}.startswith({})", "{}.endswith({})", "({} != {})", "{}.index({})", "{}.find({})", "pow({}, {})"]
ELEM_UN = ["x", "x * x", "-x", "abs(x)", "x + 1", "x - 1", "x * 2", "str(x)", "int(x)", "len(x)", "x.lower()",
           "x.upper()", "x[::-1]", "ord(x)", "x % 2"]
ELEM_PRED = ["x > 0", "x < 0", "x % 2 == 0", "x % 2 == 1", "x != 0", "x.isdigit()", "x.isalpha()", "x.isupper()",
             "x.islower()", "x in 'aeiouAEIOU'", "len(x) % 2 == 0", "x >= 0", "x"]


class Done(Exception):
    pass


import math, collections, functools
GLOBS = {"__builtins__": __builtins__, "math": math, "collections": collections, "functools": functools}


def sketches(params, envs):
    """Program sketches written as expressions (D-007, option E): loops over richer iterables, pair loops, digit and
    math helpers, order-2 recurrences, membership tests with a second parameter. Generic Python idioms, not
    benchmark-specific (rule 7.3)."""
    out = []
    ints = [p for p in params if all(isinstance(e[p], int) and not isinstance(e[p], bool) for e in envs)]
    seqs = [p for p in params if all(isinstance(e[p], (list, tuple, str)) for e in envs)]
    others = lambda p: [q for q in params if q != p]
    for n in ints:
        out += [f"sum(int(d) for d in str(abs({n})))", f"int(str({n})[::-1])", f"bin({n}).count('1')",
                f"math.factorial({n})", f"math.isqrt({n})", f"({n} > 1 and all({n} % d for d in range(2, math.isqrt({n}) + 1)))",
                f"[d for d in range(1, {n} + 1) if {n} % d == 0]", f"len(str(abs({n})))", f"str(abs({n}))",
                f"[i for i in range(2, {n}) if all(i % d for d in range(2, math.isqrt(i) + 1))]"]
        for a0, b0 in ((0, 1), (1, 1), (2, 1), (1, 2)):
            out.append(f"functools.reduce(lambda s, _: (s[1], s[0] + s[1]), range({n}), ({a0}, {b0}))[0]")
        for f in ("i", "i * i", "i ** 3", "2 * i - 1", "i * (i + 1) // 2", "2 ** i"):
            out += [f"sum({f} for i in range(1, {n} + 1))", f"[{f} for i in range({n})]", f"[{f} for i in range(1, {n} + 1)]"]
        for q in others(n):
            out += [f"math.gcd({n}, {q})", f"{n} * {q} // math.gcd({n}, {q})", f"math.comb({n}, {q})",
                    f"list(range({n}, {q} + 1))", f"sum(range({n}, {q} + 1))", f"[i for i in range({n}, {q} + 1) if i % 2 == 0]"]
    for p in seqs:
        its = {"pair": f"zip({p}, {p}[1:])", "enum": f"enumerate({p})"}
        for f in ("b - a", "a - b", "abs(a - b)", "a + b", "a * b", "(a, b)"):
            out.append(f"[{f} for a, b in {its['pair']}]")
        for c in ("a <= b", "a < b", "a >= b", "a > b", "a == b", "a != b"):
            out += [f"all({c} for a, b in {its['pair']})", f"any({c} for a, b in {its['pair']})",
                    f"sum(1 for a, b in {its['pair']} if {c})"]
        for f in ("x", "x * i", "i"):
            for c in ("i % 2 == 0", "i % 2 == 1", "True"):
                out += [f"[{f} for i, x in {its['enum']} if {c}]", f"sum({f} for i, x in {its['enum']} if {c})"]
        out += [f"max(set({p}), key={p}.count)", f"[x for x in {p} if {p}.count(x) == 1]", f"[x for x in {p} if {p}.count(x) > 1]",
                f"sorted(set({p}), key={p}.index)", f"dict(collections.Counter({p}))", f"len({p}) - len(set({p}))",
                f"[{p}[i:] + {p}[:i] for i in range(len({p}))]", f"[{p}[:i] for i in range(1, len({p}) + 1)]",
                f"[(a, b) for i, a in enumerate({p}) for b in {p}[i + 1:]]", f"{p} == {p}[::-1]",
                f"sorted({p}, key=len)", f"sorted({p}, key=lambda x: (len(x), x))", f"max({p}, key=len)", f"min({p}, key=len)",
                f"sum(1 for c in {p} if c in 'aeiouAEIOU')", f"''.join(c for c in {p} if c not in 'aeiouAEIOU')",
                f"' '.join(w[::-1] for w in {p}.split())", f"' '.join(reversed({p}.split()))", f"{p}.split(',')",
                f"[w for w in {p}.split() if len(w) % 2 == 0]", f"''.join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate({p}))"]
        for q in others(p):
            for c in ("x > {q}", "x < {q}", "x == {q}", "x != {q}", "x % {q} == 0", "{q} in x", "x.startswith({q})"):
                cc = c.format(q=q)
                out += [f"[x for x in {p} if {cc}]", f"sum(1 for x in {p} if {cc})", f"any({cc} for x in {p})", f"all({cc} for x in {p})"]
            out += [f"any(abs(a - b) < {q} for i, a in enumerate({p}) for b in {p}[i + 1:])",
                    f"any(a + b == {q} for i, a in enumerate({p}) for b in {p}[i + 1:])", f"[x * {q} for x in {p}]",
                    f"[x + {q} for x in {p}]", f"{p}.count({q})", f"{p}[{q}:] + {p}[:{q}]", f"{p}[-{q}:] + {p}[:-{q}]",
                    f"sorted({p})[{q} - 1]", f"sorted({p}, reverse=True)[:{q}]", f"sorted({p})[:{q}]",
                    f"[x for x in {p} if x not in {q}]", f"[x for x in {p} if x in {q}]", f"sorted(set({p}) & set({q}))",
                    f"[a * b for a, b in zip({p}, {q})]", f"[a + b for a, b in zip({p}, {q})]", f"[a - b for a, b in zip({p}, {q})]",
                    f"{p}.replace({q}, '')", f"{p}.find({q})"]
    return out


MINED = []
MINED_N = {}
if args.sketch in (2, 3, 4, 5):
    import gzip
    _f = "sketches_sub.json.gz" if args.sketch in (4, 5) else "sketches.json.gz"
    MINED = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / _f, "rt"))["lib"]
    if args.sketch in (4, 5):
        # holes are filled with parameters (data), so a template that calls a hole or reads a library-specific
        # attribute of one cannot apply; keep the 3,000 most frequent of the rest
        _bad = re.compile(r"__H\d__\(|__H\d__\.[A-Z_]|\*\*?__H")
        MINED = [x for x in MINED if not _bad.search(x["t"])][:3000]
    MINED_N = {x["t"]: x["n"] for x in MINED}


def _sig(tpl):
    toks = re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d(),{}]+", tpl.replace("{}", " "))
    return [t for t in toks if t not in ("x",)]


def guide_lists(prompt, n_args, k):
    """E1 (research/reasoning-2026-12-27.md): a per-task grammar from the code of the top-20 word-retrieved tiles.
    Each operator's weight is the share of those tiles whose tokens contain all of the operator's own tokens
    (add-0.5 smoothing); lists are reordered by weight and cut to the k best (comprehension lists to k // 2 + 2).
    Counting only; no task knowledge beyond the retrieved tiles."""
    cands, _, _ = retrieve(prompt, n_args, 20)
    toks = []
    for c in cands:
        toks.append(set(re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d(),{}]+", c)))
    def w(tpl):
        sg = _sig(tpl)
        return (sum(1 for t in toks if all(x in t for x in sg)) + 0.5) / (len(toks) + 1) if sg else 0.5 / (len(toks) + 1)
    order = lambda L, key, m: sorted(L, key=lambda e: -w(key(e)))[:m]
    return (order(UN, lambda e: e[0], k), order(BIN, lambda e: e, k),
            order(ELEM_UN, lambda e: e, k // 2 + 2), order(ELEM_PRED, lambda e: e, k // 2 + 2))


def search(params, ex, budget, max_exprs, k=1, comp=None, lists=None):
    """Bottom-up enumeration with observational equivalence; returns the list of matching expressions found
    (shortest first, at most k)."""
    matches = []
    # D-015 composing pieces: retrieved tiles become primitives (T0.. for one argument, B0.. for two)
    comp = comp or {}
    G = dict(GLOBS); G.update(comp)
    un1 = sorted(n for n in comp if n.startswith("T")); bin2 = sorted(n for n in comp if n.startswith("B"))
    _UN, _BIN, _EU, _EP = lists if lists else (UN, BIN, ELEM_UN, ELEM_PRED)
    UNx = _UN + [(n + "({})", None) for n in un1]
    EUN = _EU + [n + "(x)" for n in un1]
    EPR = _EP + [n + "(x)" for n in un1]
    target = tuple(repr(o) for _, o in ex)
    envs = [dict(zip(params, a)) for a, _ in ex]
    bank = {}            # outputs-repr tuple -> expression (shortest first)
    extra = {}           # --split_bank: one more representative per merged value
    penvs = []
    if args.split_bank == 1:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import m2probe as _mp
            penvs = [dict(zip(params, pa)) for pa, _k in _mp.probes([(list(a), o) for a, o in ex])[:3]]
        except Exception:
            penvs = []
    levels = []
    deadline = [time.time() + budget]
    ev_cap = [args.evals]
    n_ev = [0]   # deterministic budget (--evals): count candidate evaluations instead of wall-clock seconds
    global LAST_N_EV
    LAST_N_EV = n_ev

    import copy as _cpy
    MUT = re.compile(r"\.(pop|sort|reverse|append|extend|insert|remove|clear|update|add|discard|setdefault|popitem)\(|"
                     r"heappop|heappush|heapify|heapreplace|shuffle|\bdel\b")

    def ev(expr):
        n_ev[0] += 1
        outs = []
        mut = bool(MUT.search(expr))     # R-0130: a mutating candidate must not change the examples for the rest
        for env in envs:
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                v = eval(expr, G, _cpy.deepcopy(env) if mut else dict(env))
            except TO:
                return None
            except (Exception, MemoryError):
                return None
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            outs.append(v)
        return outs

    def add(expr, lvl):
        if time.time() > deadline[0] or len(bank) > max_exprs or (args.evals and n_ev[0] > ev_cap[0]):
            raise TO()
        outs = ev(expr)
        if outs is None:
            return None
        try:
            key = tuple(repr(o) for o in outs)
        except Exception:
            return None
        if key == target:
            matches.append(expr)
            if len(matches) >= k:
                raise Done()
            return None
        if key not in bank and len(key[0]) < 2000:
            bank[key] = expr; lvl.append(expr)
        elif args.split_bank and key in bank and key not in extra and len(key[0]) < 2000:
            # A6 #8: observational equivalence on 1-3 examples may merge away the right sub-program. Keep one
            # extra representative per merged value: 1 = only if it differs from the kept one on probe inputs,
            # 2 = control, the first duplicate whatever it does.
            if args.split_bank == 2 or probe_differs(bank[key], expr):
                extra[key] = expr; lvl.append(expr)
        return None

    def probe_differs(e1, e2):
        if not penvs:
            return False
        for env in penvs:
            o = []
            for e in (e1, e2):
                n_ev[0] += 1
                signal.setitimer(signal.ITIMER_REAL, 0.05)
                try:
                    o.append(repr(eval(e, G, _cpy.deepcopy(env))))
                except BaseException:
                    o.append("ERR")
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            if o[0] != o[1]:
                return True
        return False

    try:
        L0 = []
        consts = ["0", "1", "2", "-1", "''", "' '", "[]", "True", "False", "10"]
        consts += [c for c in TEXT_CONSTS if c not in consts]
        for e in list(params) + consts:
            r = add(e, L0)
            if r:
                return r
        if args.sketch:
            if args.sketch in (1, 5):          # 5 = hand-written sketches + mined (R-0141)
                pool = sketches(params, envs)
            elif args.sketch in (3, 4):
                pool = []                # mined templates run after the plain search (below)
            else:
                import itertools
                pool = []
                for x in MINED:
                    for perm in itertools.permutations(params, x["arity"]):
                        e = x["t"]
                        for i, p in enumerate(perm):
                            e = e.replace(f"__H{i}__", p)
                        pool.append(e)
            for e in pool:
                add(e, L0)
            # conditionals: (A if C else B) over small pools of boolean and plain L0 expressions
            bools = [e for e in L0 if all(isinstance(v, bool) for v in (ev(e) or [None]))][:12]
            plain = L0[:14]
            for c in bools:
                for a in plain:
                    for b in plain:
                        if a != b:
                            add(f"({a} if {c} else {b})", L0)
        import itertools as _it
        for n in un1:
            for p in params:
                add(f"{n}({p})", L0)
        for n in bin2:
            for p, q in _it.permutations(params, 2):
                add(f"{n}({p}, {q})", L0)
        for p in params:          # comprehensions over each parameter
            for f in EUN:
                r = add(f"[{f} for x in {p}]", L0)
                if r:
                    return r
                for g in EPR:
                    r = add(f"[{f} for x in {p} if {g}]", L0)
                    if r:
                        return r
            for g in EPR:
                for agg in ("sum", "len", "any", "all", "max", "min"):
                    r = add(f"{agg}([1 for x in {p} if {g}])" if agg == "len" else f"{agg}([x for x in {p} if {g}])", L0)
                    if r:
                        return r
        levels.append(L0)
        for depth in range(1, 1 + args.depth):
            Ln = []
            prev = [e for L in levels for e in L]
            for e in levels[-1]:
                for u, _ in UNx:
                    r = add(u.format(e), Ln)
                    if r:
                        return r
            for a in prev:
                for b in levels[-1]:
                    for op in _BIN:
                        for x, y in ((a, b), (b, a)):
                            r = add(op.format(x, y), Ln)
                            if r:
                                return r
            levels.append(Ln)
    except (TO, Done):
        pass
    if args.sketch in (3, 4, 5) and len(matches) < k:
        # D-008 v2: mined templates get their own extra budget after the plain search, so they cannot displace it
        import itertools
        deadline[0] = time.time() + budget * args.mined_budget
        ev_cap[0] = n_ev[0] + int(args.evals * args.mined_budget)
        try:
            for x in MINED:
                for perm in itertools.permutations(params, x["arity"]):
                    e = x["t"]
                    for i, p in enumerate(perm):
                        e = e.replace(f"__H{i}__", p)
                    add(e, [])
        except (TO, Done):
            pass
    return matches


import io, math, tokenize
PRIOR = json.load(open(OUT / args.prior))["pmi"] if args.rank == "prior" else {}
WORD = re.compile(r"[a-z]{3,}")


def prior_score(expr, doc):
    words = set(WORD.findall(doc.lower()))
    toks = [t.string for t in tokenize.generate_tokens(io.StringIO(expr).readline) if t.type in (tokenize.NAME, tokenize.OP)]
    sc = [max((PRIOR.get(t, {}).get(w, 0.0) for w in words), default=0.0) for t in toks]
    return (sum(sc) / max(len(sc), 1)) - 0.02 * len(expr)


from evalplus.data import get_human_eval_plus, get_mbpp_plus
if args.dataset == "dream":
    data = {}
    for _l in open(OUT / args.dream_file):
        _t = json.loads(_l); _t["prompt"] = " ".join(_t["words"]); _t["entry_point"] = "_f"; data[_t["task_id"]] = _t
else:
    data = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
import hashlib
def half(tid):
    return "dev" if int(hashlib.sha1(tid.encode()).hexdigest(), 16) % 2 == 0 else "test"


import copy, random


def mutate(v, rnd, depth=0):
    if depth > 4:
        return v
    """A nearby input of the same type (no benchmark knowledge: generic perturbations)."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return rnd.choice([v + 1, v - 1, v * 2, -v, 0, v + rnd.randint(2, 9), abs(v) + 3])
    if isinstance(v, float):
        return rnd.choice([v + 0.5, v * 2, -v, 0.0, v + 1.25])
    if isinstance(v, str):
        if not v:
            return rnd.choice(["a", "ab", "Z"])
        ops = [v[::-1], v + v[-1], v[1:], v.upper(), v.lower(), v + " x", v[: len(v) // 2]]
        return rnd.choice(ops)
    if isinstance(v, (list, tuple)):
        l = list(v)
        if l:
            ops = [l[::-1], l + [copy.deepcopy(l[-1])], l[1:], sorted(l, key=repr), l + l[:1],
                   [mutate(x, rnd, depth + 1) for x in l]]
        else:
            ops = [[0], [1, 2], ["a"]]
        out = rnd.choice(ops)
        return tuple(out) if isinstance(v, tuple) else out
    return v


def cluster_pick(found, params, ex, rk, n_inputs=24):
    """Behavioural clustering (as in AlphaCode/CodeT): candidates that agree on many new inputs are more likely right."""
    rnd = random.Random(0)
    inputs = []
    for j in range(n_inputs):
        a, _ = ex[j % len(ex)]
        inputs.append(tuple(mutate(copy.deepcopy(x), rnd) for x in a))
    sig = {}
    for e in found:
        outs = []
        for a in inputs:
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                o = repr(eval(e, GLOBS, dict(zip(params, copy.deepcopy(a)))))[:200]
            except TO:
                o = "<timeout>"
            except (Exception, MemoryError):
                o = "<error>"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            outs.append(o)
        sig.setdefault(tuple(outs), []).append(e)
    best = max(sig.values(), key=lambda g: (len(g), max(rk(e) for e in g)))
    return max(best, key=rk)


TRIVIAL = {0, 1, -1, 2, "", True, False, None}


def spec_pick(found, params, ex, rk, n_inputs=24):
    """D-011 step 1 (R0): reject matches that break generic specification checks, then rank the rest by the prior.
    Checks (no benchmark-specific rules): every parameter is used; no literal copied from an expected output;
    on mutated inputs it must not crash on most of them, must keep the example output type, and must not be
    constant when the example outputs differ."""
    rnd = random.Random(0)
    inputs = []
    for j in range(n_inputs):
        a, _ = ex[j % len(ex)]
        inputs.append(tuple(mutate(copy.deepcopy(x), rnd) for x in a))
    want_types = {type(o) for _, o in ex}
    outs_vary = len({repr(o) for _, o in ex}) > 1
    out_lits = {repr(o) for _, o in ex if not isinstance(o, bool)}
    keep = []
    for e in found:
        try:
            tree = ast.parse(e, mode="eval")
        except SyntaxError:
            continue
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        if any(p not in names for p in params):
            continue
        lits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        if any(repr(v) in out_lits and v not in TRIVIAL for v in lits if isinstance(v, (int, float, str))):
            continue
        res, crash = [], 0
        for a in inputs:
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                res.append(eval(e, GLOBS, dict(zip(params, copy.deepcopy(a)))))
            except TO:
                crash += 1
            except (Exception, MemoryError):
                crash += 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        if crash > len(inputs) // 2:
            continue
        if res and sum(type(r) not in want_types for r in res) > len(res) // 4:
            continue
        if outs_vary and len(res) > 3 and len({repr(r)[:200] for r in res}) == 1:
            continue
        keep.append(e)
    pool = keep or found
    return max(pool, key=rk), len(found) - len(keep)


def _norm(v):
    return list(v) if isinstance(v, tuple) else v


def expr_correct(e, params, pairs):
    for a, want in pairs:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        try:
            got = eval(e, GLOBS, dict(zip(params, copy.deepcopy(a))))
        except TO:
            return False
        except (Exception, MemoryError):
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            if isinstance(want, float) or isinstance(got, float):
                if not (isinstance(got, (int, float)) and abs(got - want) <= 1e-6 * max(1, abs(want))):
                    return False
            elif json.loads(json.dumps(_norm(got), default=str)) != json.loads(json.dumps(_norm(want), default=str)):
                return False
        except (TypeError, ValueError):
            return False
    return True


_W = None


def verifier_weights():
    global _W
    if _W is None:
        _W = json.load(open(Path(__file__).resolve().parent / "assets" / args.verifier))["w"]
    return _W


def cand_features(found, params, ex, prompt, n_inputs=24):
    """Generic features of each match for ranking (D-011 step 4). No benchmark-specific content."""
    rnd = random.Random(0)
    inputs = [tuple(mutate(copy.deepcopy(x), rnd) for x in ex[j % len(ex)][0]) for j in range(n_inputs)]
    want_types = {type(o) for _, o in ex}
    out_lits = {repr(o) for _, o in ex if not isinstance(o, bool)}
    sigs, feats = {}, {}
    for e in found:
        try:
            tree = ast.parse(e, mode="eval")
        except SyntaxError:
            tree = None
        nodes = list(ast.walk(tree)) if tree else []
        names = {n.id for n in nodes if isinstance(n, ast.Name)}
        lits = [n.value for n in nodes if isinstance(n, ast.Constant)]
        outs, crash, tchg = [], 0, 0
        for a in inputs:
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                o = eval(e, GLOBS, dict(zip(params, copy.deepcopy(a))))
                outs.append(repr(o)[:200]); tchg += type(o) not in want_types
            except TO:
                crash += 1; outs.append("<to>")
            except (Exception, MemoryError):
                crash += 1; outs.append("<err>")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        sig = tuple(outs); sigs[sig] = sigs.get(sig, 0) + 1
        ok_outs = [o for o in outs if o not in ("<to>", "<err>")]
        f = {
            "bias": 1.0,
            "prior": prior_score(e, prompt) if PRIOR else 0.0,
            "len": len(e) / 50,
            "nodes": len(nodes) / 20,
            "uses_all": float(all(p in names for p in params)),
            "unused_frac": sum(p not in names for p in params) / max(len(params), 1),
            "copies_output": float(any(repr(v) in out_lits and v not in TRIVIAL for v in lits
                                       if isinstance(v, (int, float, str)))),
            "n_consts": sum(not isinstance(v, bool) for v in lits) / 3,
            "crash": crash / n_inputs,
            "type_change": tchg / n_inputs,
            "constant": float(len(set(ok_outs)) <= 1),
            "distinct_outs": len(set(ok_outs)) / n_inputs,
            "comprehension": float(any(isinstance(n, (ast.ListComp, ast.GeneratorExp)) for n in nodes)),
            "conditional": float(any(isinstance(n, ast.IfExp) for n in nodes)),
            "rank_pos": found.index(e) / max(len(found), 1),
            "_sig": sig,
        }
        feats[e] = f
    for e, f in feats.items():
        f["family"] = sigs[f.pop("_sig")] / len(found)
        f["n_found"] = math.log1p(len(found)) / 4
    return feats


TILES = None


def retrieve(prompt, n_args, top):
    """IDF-weighted word overlap between the task text and each function tile (D-010)."""
    global TILES
    if TILES is None:
        import gzip
        TILES = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / args.funcs, "rt"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m2retr import words
    q = set(words(prompt)); idf = TILES["idf"]
    if args.stem:
        # morphology: "sorting"/"sorted"/"sorts" and "maximum"/"max" meet on one stem, on both sides (task and tile)
        if "ks" not in TILES:
            sidf = {}
            for w, v in idf.items():
                sidf[stem(w)] = max(sidf.get(stem(w), 0.0), v)
            for t in TILES["tiles"]:
                t["ks"] = sorted({stem(w) for w in t["k"]})
            TILES["sidf"] = sidf
        if args.stem < 1:
            qs = {stem(w) for w in q}; sidf = TILES["sidf"]
            STEMSC[:] = [sum(sidf.get(w, 0) for w in t["ks"] if w in qs) for t in TILES["tiles"]]
        else:
            q = {stem(w) for w in q}; idf = TILES["sidf"]
    qw = {w: 1.0 for w in q}
    if args.expand:
        # word-meaning tiles (lang.py): add near words of each task word, weighted by similarity
        for w in q:
            for v, sim in lang_near(w, args.expand):
                if sim >= args.expand_min and v not in q:
                    qw[v] = max(qw.get(v, 0.0), sim)
    if args.profile:
        # v1 meaning profile: a word used by several independent descriptions of the same behaviour counts more
        sc = [(sum(idf.get(w, 0) * qw[w] * (1 + math.log(t.get("kw", {}).get(w, 1))) for w in t["k"] if w in qw), i)
              for i, t in enumerate(TILES["tiles"]) if t["lo"] <= n_args <= t["hi"]]
    else:
        sc = [(sum(idf.get(w, 0) * qw[w] for w in t["ks" if args.stem else "k"] if w in qw), i) for i, t in enumerate(TILES["tiles"])
              if t["lo"] <= n_args <= t["hi"]]
    if args.sem:
        # sentence meaning (L1): IDF-weighted sum of word vectors for the whole task text and for each tile's words;
        # cosine adds to the normalised keyword score, so a tile described with other words can still rank high
        import numpy as np
        T, qv = sem_vectors(prompt, words, idf)
        if qv is not None:
            kmax = max((x[0] for x in sc), default=0) or 1.0
            cos = T @ qv
            sc = [(k / kmax + args.sem * float(cos[i]), i) for k, i in sc]
    if args.stem and args.stem < 1:
        # blend: exact-word score dominates, stem matches add a fraction (R-0092: full stemming reshuffled MBPP)
        sc = [(k + args.stem * STEMSC[i], i) for k, i in sc]
    sc = [x for x in sc if x[0] > 0]
    if args.exclude_src:
        sc = [x for x in sc if not re.search(args.exclude_src, TILES["tiles"][x[1]]["src"], re.I)]
    if args.exclude_own and CUR_OWN[0]:
        # self-made validation (m2selfval.py): hide tiles with the exercise's own function name
        sc = [x for x in sc if not TILES["tiles"][x[1]]["src"].endswith(":" + CUR_OWN[0])]
    sc.sort(reverse=True)
    # coverage of the task's words by each retrieved tile's own words (IDF mass), for the --min_cov gate
    tot = sum(idf.get(w, 0) for w in q) or 1.0
    LAST_COV[:] = [sum(idf.get(w, 0) for w in set(TILES["tiles"][i]["ks" if args.stem else "k"]) & q) / tot
                   for _, i in sc[:top]]
    return ([recalias(TILES["tiles"][i]) for _, i in sc[:top]], [TILES["tiles"][i]["src"] for _, i in sc[:top]],
            [TILES["tiles"][i].get("n_merged", 1) for _, i in sc[:top]])


RGLOBS = None
LAST_COV = []


def recalias(t):
    """A tile is renamed to _tile, so a recursive call to its original name breaks. With --recalias, bind the
    original name to _tile after the definition (only for plain identifiers that are not builtins)."""
    c = t["c"]
    if not args.recalias:
        return c
    import builtins
    name = t["src"].rsplit(":", 1)[-1].split(".")[-1]
    body = c.split("\n", 1)[1] if "\n" in c else ""
    if name.isidentifier() and not hasattr(builtins, name) and name != "_tile" and \
            re.search(r"(?<![\w.])%s\(" % re.escape(name), body):
        return c.rstrip("\n") + "\n%s = _tile\n" % name
    return c
STEMSC = []
SPECIAL = {"maximum": "max", "minimum": "min", "maximal": "max", "minimal": "min", "largest": "max", "smallest": "min",
           "biggest": "max", "greatest": "max", "lowest": "min", "highest": "max", "multiply": "mul", "multiplication": "mul",
           "product": "mul", "addition": "add", "subtract": "sub", "subtraction": "sub", "division": "div", "divide": "div"}


def stem(w):
    """Light suffix stripping (no dictionary): enough for sort/sorted/sorting, count/counts/counting, max/maximum."""
    if w in SPECIAL:
        return SPECIAL[w]
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "ly", "s"):
        if suf == "es" and not w.endswith(("ses", "xes", "zes", "ches", "shes")):
            continue                                   # values -> value (via "s"), boxes -> box
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            b = w[: -len(suf)]
            if suf in ("ies", "ied"):
                b += "y"
            if len(b) > 3 and b[-1] == b[-2] and b[-1] not in "ls":   # running -> run, sorted stays sort
                b = b[:-1]
            return b
    return w
CUR_OWN = [None, None]
LAST_N_EV = [0]
LAST_FITS = []
LANG = None
SEM = None


def sem_vectors(prompt, words, idf):
    """(tile matrix, task vector), unit length, from lang_en.npz dense vectors; built once per process."""
    global SEM
    import numpy as np
    if SEM is None:
        z = np.load(Path(__file__).resolve().parent / "assets" / args.langfile)
        E = z["emb"].astype(np.float32) * (z["emb_scale"][:, None] / 127.0)
        vid = {w: i for i, w in enumerate(z["vocab"])}
        def vec(ws):
            v = np.zeros(E.shape[1], np.float32)
            for w in ws:
                if w in vid:
                    v += idf.get(w, 1.0) * E[vid[w]]
            n = np.linalg.norm(v)
            return v / n if n > 0 else v
        T = np.stack([vec(set(t["k"])) for t in TILES["tiles"]])
        SEM = (T, vec)
    T, vec = SEM
    q = vec(set(words(prompt)))
    return T, (q if q.any() else None)


def lang_near(w, n):
    """Nearest words by Hamming distance of the sign vectors in assets/lang_en.npz (no gradient, see lang.py)."""
    global LANG
    if LANG is None:
        import numpy as np
        z = np.load(Path(__file__).resolve().parent / "assets" / args.langfile)
        LANG = (list(z["vocab"]), np.unpackbits(z["bits"], axis=1).astype(bool), {})
        LANG[2].update({v: i for i, v in enumerate(LANG[0])})
    import numpy as np
    vocab, bits, idx = LANG
    if w not in idx:
        return []
    s = 1.0 - 2.0 * np.count_nonzero(bits ^ bits[idx[w]], axis=1) / bits.shape[1]
    order = np.argpartition(-s, n + 1)[: n + 1]
    return sorted(((vocab[i], float(s[i])) for i in order if vocab[i] != w), key=lambda x: -x[1])[:n]


class TileTO(BaseException):      # not an Exception, so `except Exception` inside a tile cannot swallow it
    pass


def _tile_alarm(*_):
    raise TileTO()


def tile_fits(code, ex):
    global RGLOBS
    if RGLOBS is None:
        import itertools, string, operator, heapq, bisect
        RGLOBS = dict(GLOBS, re=re, itertools=itertools, string=string, operator=operator, heapq=heapq, bisect=bisect)
    if re.search(r"except\s*:|except\s+BaseException", code):
        return False
    ns = dict(RGLOBS); old = signal.signal(signal.SIGALRM, _tile_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        exec(compile(code, "<tile>", "exec"), ns)
        f = ns["_tile"]
        ok = all(f(*[copy.deepcopy(x) for x in a]) == want for a, want in ex)
    except BaseException:
        ok = False
    finally:
        while True:                      # the alarm can fire inside this cleanup; retry until the timer is off
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)
                break
            except TileTO:
                continue
    return ok


def edge_variants(v):
    """Generic boundary values of the same type (empty, zero, negative, single item): no task knowledge."""
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [0, -abs(v) - 1, 1]
    if isinstance(v, float):
        return [0.0, -abs(v) - 0.5]
    if isinstance(v, str):
        return ["", v[:1]] if v else ["a"]
    if isinstance(v, (list, tuple)):
        out = [[], list(v[:1])] if v else [[0]]
        return [tuple(o) for o in out] if isinstance(v, tuple) else out
    if isinstance(v, dict):
        return [{}]
    return []


def tile_robust(code, ex, n_inputs=24):
    """Crash and type-change rates of a tile on mutated inputs (same generic checks as spec_pick)."""
    ns = dict(RGLOBS); old = signal.signal(signal.SIGALRM, _tile_alarm)
    rnd = random.Random(0); want = {type(o) for _, o in ex}; crash = tchg = 0; outs = []
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        exec(compile(code, "<tile>", "exec"), ns)
        signal.setitimer(signal.ITIMER_REAL, 0)
        f = ns["_tile"]
        for j in range(n_inputs):
            a = tuple(mutate(copy.deepcopy(x), rnd) for x in ex[j % len(ex)][0])
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                o = f(*a); tchg += type(o) not in want; outs.append(repr(o)[:100])
            except BaseException:
                crash += 1; outs.append("<err>")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        # boundary inputs: one argument at a time set to an edge value of its type
        edge_crash = edge_n = 0
        for xs, _ in ex[:2]:
            for k, x in enumerate(xs):
                for e in edge_variants(x):
                    a = tuple(copy.deepcopy(xs[:k])) + (e,) + tuple(copy.deepcopy(xs[k + 1:]))
                    edge_n += 1
                    signal.setitimer(signal.ITIMER_REAL, 0.05)
                    try:
                        f(*a)
                    except BaseException:
                        edge_crash += 1
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException:
        return 1.0, 1.0, "", True, 1.0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)
    import hashlib as _h
    ok = [o for o in outs if o != "<err>"]
    # a predicate that answers the same on almost every new input fitted the examples by chance
    const_bool = bool(ok) and want <= {bool} and max(ok.count(o) for o in set(ok)) >= 0.95 * len(ok)
    return (crash / n_inputs, tchg / n_inputs, _h.sha1("|".join(outs).encode()).hexdigest()[:16], const_bool,
            edge_crash / max(edge_n, 1))


_SWAP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt, ast.GtE], ast.Gt: [ast.GtE, ast.Lt], ast.GtE: [ast.Gt, ast.LtE],
         ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq], ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.FloorDiv],
         ast.FloorDiv: [ast.Mult, ast.Mod], ast.Mod: [ast.FloorDiv], ast.And: [ast.Or], ast.Or: [ast.And],
         ast.In: [ast.NotIn], ast.NotIn: [ast.In]}
_NSWAP = {"min": "max", "max": "min", "any": "all", "all": "any", "sum": "len", "len": "sum", "True": "False",
          "False": "True", "lower": "upper", "upper": "lower", "startswith": "endswith", "endswith": "startswith",
          "append": "insert0", "pop": "pop0"}


def tile_mutants(code, cap=80):
    """Single-site edits of a tile (R-0101 'repair'): comparison/arith/bool operator swaps, int constant +-1,
    0 <-> -1 index, min/max-style name swaps, toggling sorted(reverse=True) and wrapping a returned value in not.
    Generic program edits only; no task knowledge."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for k, op in enumerate(node.ops):
                for alt in _SWAP.get(type(op), []):
                    sites.append(("cmp", node, k, alt))
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in _SWAP:
            for alt in _SWAP[type(node.op)]:
                sites.append(("op", node, None, alt))
        elif isinstance(node, ast.BoolOp):
            sites.append(("bool", node, None, _SWAP[type(node.op)][0]))
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            for d in (1, -1):
                sites.append(("const", node, None, node.value + d))
            if node.value == 0:
                sites.append(("const", node, None, -1))
        elif isinstance(node, ast.Name) and node.id in _NSWAP and "0" not in _NSWAP[node.id]:
            sites.append(("name", node, None, _NSWAP[node.id]))
        elif isinstance(node, ast.Attribute) and node.attr in ("lower", "upper", "startswith", "endswith"):
            sites.append(("attr", node, None, _NSWAP[node.attr]))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sorted":
            sites.append(("rev", node, None, None))
        elif isinstance(node, ast.Return) and node.value is not None:
            sites.append(("not", node, None, None))
    out = []
    for kind, node, k, alt in sites[: cap * 2]:
        saved = None
        if kind == "cmp":
            saved = node.ops[k]; node.ops[k] = alt()
        elif kind in ("op", "bool"):
            saved = node.op; node.op = alt()
        elif kind == "const":
            saved = node.value; node.value = alt
        elif kind == "name":
            saved = node.id; node.id = alt
        elif kind == "attr":
            saved = node.attr; node.attr = alt
        elif kind == "rev":
            saved = list(node.keywords)
            kw = [w for w in node.keywords if w.arg == "reverse"]
            node.keywords = [w for w in node.keywords if w.arg != "reverse"] if kw else \
                node.keywords + [ast.keyword(arg="reverse", value=ast.Constant(True))]
        elif kind == "not":
            saved = node.value; node.value = ast.UnaryOp(op=ast.Not(), operand=node.value)
        try:
            out.append(ast.unparse(tree))
        except Exception:
            pass
        if kind == "cmp":
            node.ops[k] = saved
        elif kind in ("op", "bool"):
            node.op = saved
        elif kind == "const":
            node.value = saved
        elif kind == "name":
            node.id = saved
        elif kind == "attr":
            node.attr = saved
        elif kind == "rev":
            node.keywords = saved
        elif kind == "not":
            node.value = saved
        if len(out) >= cap:
            break
    return list(dict.fromkeys(o for o in out if o != code))


PLANS = None


def plan_programs(prompt, n_args, cap=400):
    """KHAM-KL part 2 (research/kham-planning.md): retrieve teacher plans by IDF word overlap of their task
    descriptions, keep those whose main function takes n_args parameters, and for each plan yield programs that
    keep the plan's glue and fill every step with either the plan's own helper or one of the top tiles retrieved
    by the step's one-line description (same arity). Yields (code defining _tile, plan index, n_replaced)."""
    global PLANS
    if PLANS is None:
        import gzip
        PLANS = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / args.plans, "rt"))
    from m2retr import words
    import itertools
    q = set(words(prompt)); idf = TILES["idf"] if TILES else {}
    own = CUR_OWN[0] if (args.exclude_own and CUR_OWN[0]) else None
    sc = sorted(((sum(idf.get(w, 0) for w in set(p["k"]) & q), i) for i, p in enumerate(PLANS["plans"])
                 if p["n_args"] == n_args and p["name"] != own), reverse=True)
    for _, pi in [x for x in sc if x[0] > 0][: args.plan_top]:
        p = PLANS["plans"][pi]
        opts = []
        for st in p["steps"]:
            alts = [(0, st["code"])]
            cands, _, _ = retrieve(st["doc"] + " " + st["name"].replace("_", " "), len(st["args"]), args.step_top)
            alts += [(r + 1, c) for r, c in enumerate(cands)]
            opts.append(alts)
        combos = sorted(itertools.product(*[range(len(o)) for o in opts]), key=lambda c: (sum(1 for x in c if x), sum(c)))
        for combo in combos[: cap // max(1, args.plan_top)]:
            parts = []
            for st, o, j in zip(p["steps"], opts, combo):
                code = o[j][1]
                if j:
                    code = re.sub(r"\b_tile\(", st["name"] + "(", code)
                parts.append(code)
            main = re.sub(r"^def\s+" + re.escape(p["name"]) + r"\(", "def _tile(", p["main"], flags=re.M)
            yield "\n\n".join(parts + [main]) + "\n", pi, sum(1 for x in combo if x)


def tiles_in_child(prompt, params, ex, max_fit=8, given=None):
    """Test tiles in a forked child with a hard wall-clock kill: a tile can loop inside C code (big ints, regex)
    where SIGALRM never fires, so the parent kills the child after 2 x budget. Among up to max_fit tiles that fit
    the examples (in word-score order), the first robust one (crash <= 50%, type change <= 25% on mutated
    inputs) is used; else the first fitting one."""
    if given is not None:                # D-016: generated candidates; each sample is its own source (vote = count)
        cands, srcs, nmerged = given, [f"gen{i}" for i in range(len(given))], [1] * len(given)
    else:
        cands, srcs, nmerged = retrieve(prompt, len(params), abs(args.retr))
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); fits = []
        os.setsid()                      # own process group, killed as a whole below
        for i, code in enumerate(cands):
            if tile_fits(code, ex):
                c, t, sig, cb, ec = tile_robust(code, ex)
                fits.append([i, c, t, sig, cb, ec])
                os.write(w, (json.dumps(fits[-1]) + "\n").encode())
                if len(fits) >= max_fit:
                    break
        if not fits and args.plans and given is None:
          try:
            for code, pi, nrep in plan_programs(prompt, len(params)):
                if tile_fits(code, ex):
                    c, t, sig, cb, ec = tile_robust(code, ex)
                    print("PLANFIT", CUR_OWN[1], nrep, PLANS["plans"][pi]["file"], file=sys.stderr, flush=True)
                    os.write(w, (json.dumps([0, c, t, sig, cb, ec, code, "plan%d:%d:%s" % (nrep, pi, PLANS["plans"][pi]["file"])]) + "\n").encode())
                    fits.append(1)
                    if len(fits) >= 4:
                        break
          except BaseException:
            pass
        if not fits and args.repair and given is None:
            for i, code in enumerate(cands[: args.repair]):
                for m in tile_mutants(code):
                    if tile_fits(m, ex):
                        c, t, sig, cb, ec = tile_robust(m, ex)
                        os.write(w, (json.dumps([i, c, t, sig, cb, ec, m]) + "\n").encode())
                        fits.append(1)
                        break
                if len(fits) >= max_fit:
                    break
        os._exit(0)
    os.close(w)
    import select
    buf = b""; t_end = time.time() + 2 * args.budget + 1; killed = False
    while True:
        rem = t_end - time.time()
        ready, _, _ = select.select([r], [], [], max(rem, 0))
        if not ready:
            killed = True; break
        chunk = os.read(r, 4096)
        if not chunk:
            break
        buf += chunk
    try:
        os.killpg(pid, signal.SIGKILL)   # also anything a tile started; the child itself is done or overran
    except (ProcessLookupError, PermissionError):
        pass
    os.close(r); os.waitpid(pid, 0)
    fits = []
    for line in buf.decode(errors="replace").split("\n"):
        try:
            f = json.loads(line)
        except ValueError:
            continue
        if len(f) == 8:                   # assembled plan program: appended as a new candidate with its own source
            cands = list(cands) + [f[6]]; srcs = list(srcs) + [f[7]]; nmerged = list(nmerged) + [1]
            f = [len(cands) - 1] + f[1:6]
        elif len(f) == 7:                   # repaired tile (only when nothing fitted): replaces its original in place,
            cands = list(cands); srcs = list(srcs); nmerged = list(nmerged)   # keeping its word rank
            cands[f[0]] = f[6]; srcs[f[0]] = "repair:" + srcs[f[0]]; nmerged[f[0]] = 1
            f = f[:6]
        fits.append(f)
    global LAST_FITS
    LAST_FITS = [cands[f[0]] for f in fits]
    if args.dump_fits and fits:
        # choice-model data: every fitting tile with its rank, robustness, behaviour key and source
        with open(OUT / f"{args.tag}_fits.jsonl", "a") as g:
            g.write(json.dumps({"task_id": CUR_OWN[1], "params": params, "fits": [
                dict(i=f[0], c=f[1], t=f[2], sig=f[3], cb=f[4], ec=f[5], src=srcs[f[0]], nm=nmerged[f[0]],
                     code=cands[f[0]]) for f in fits]}) + "\n")
    if not fits:
        return None
    if args.tile_checks == 1:
        fits = [f for f in fits if not f[4]]          # chance-fitting constant predicates are not evidence
        if not fits:
            return None
    if args.bool_rank and ex and all(isinstance(o, bool) for _, o in ex):
        # chance fits: a yes/no answer on 1-3 examples is matched by many unrelated tiles; on self-made data fits
        # ranked >= 600 by words are right 6% of the time (R-0085), so only word-relevant tiles may answer
        fits = [f for f in fits if f[0] < args.bool_rank]
        if not fits:
            return None
    if args.min_cov and given is None and LAST_COV:
        # R-0087: on self-made data, yes/no fits whose words cover < 10% of the task's IDF mass are right 11% of the
        # time (other outputs 37%); drop them so the expression search gets the task instead
        isb = ex and all(isinstance(o, bool) for _, o in ex)
        thr = args.min_cov if isb else args.min_cov_other
        fits = [f for f in fits if f[0] >= len(LAST_COV) or LAST_COV[f[0]] >= thr]
        if not fits:
            return None
    robust = [f for f in fits if f[1] <= 0.5 and f[2] <= 0.25] or fits
    # agreement across independent sources (different corpora), not across rewrites (research/verification-ranking)
    def repo(i):
        r = srcs[i].split("/")[0].split(":")[0]
        # D-017: each distilled file is a separate teacher sample (own task, own verification), so it counts as its own
        # source when --agree_files 1; library corpora still count once per repository
        if args.agree_files and r.startswith(("corpus_invent", "corpus_distill")):
            return srcs[i].split(":")[0]
        return r
    groups = {}
    for f in robust:
        groups.setdefault(f[3], []).append(f)
    if args.tile_pick == "hybrid":
        # behaviour backed by 2+ independent sources wins (robust versions); otherwise the best word match (meaning)
        agree = lambda g: len({repo(f[0]) for f in g}) + sum(nmerged[f[0]] - 1 for f in g)
        best = max(groups.values(), key=lambda g: (min(agree(g), args.agree_cap), -min(f[0] for f in g)))
        return cands[min(f[0] for f in best)]
    if args.tile_pick == "mdl":
        # R-0124: agreement, then a description-length prior (MDL, design principle 3): short tiles without
        # domain-specific literals generalise; long tiles full of special strings/numbers fit 1-3 examples by chance
        import io as _io, tokenize as _tk
        def _ntok(c):
            try:
                return sum(1 for x in _tk.generate_tokens(_io.StringIO(c).readline) if x.type in (1, 2, 3, 54))
            except Exception:
                return len(c.split())
        def _lits(c):
            return len(re.findall(r"'[^']{2,}'|\"[^\"]{2,}\"", c)) + \
                len(re.findall(r"(?<![\w.])(?:\d+\.\d+|1[3-9]|[2-9]\d+|\d{3,})(?![\w.])", c))
        agree = lambda g: min(len({repo(f[0]) for f in g}) + sum(nmerged[f[0]] - 1 for f in g), args.agree_cap)
        def sc(g):
            r = min(f[0] for f in g)
            return agree(g) - 0.5 * math.log(max(1, min(_ntok(cands[f[0]]) for f in g))) \
                - 0.5 * min(_lits(cands[f[0]]) for f in g) - 0.15 * math.log1p(r)
        best = max(groups.values(), key=sc)
        return cands[min(f[0] for f in best)]
    if args.tile_pick == "learned":
        # N1 / survey idea 1: listwise choice model trained on self-made exercises only (m2choice.py, assets/choice_w.json)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import m2choice
        W = json.load(open(Path(__file__).resolve().parent / "assets" / args.choice_w))["w"]
        rec = {"text": prompt, "fits": [dict(i=f[0], c=f[1], t=f[2], sig=f[3], cb=f[4], ec=f[5], src=srcs[f[0]],
                                             nm=nmerged[f[0]], code=cands[f[0]]) for f in robust]}
        gs = m2choice.groups_of(rec)
        j = max(range(len(gs)), key=lambda j: sum(a * b for a, b in zip(W, gs[j][0])))
        return cands[gs[j][3]]
    if args.tile_pick == "text":
        # task understanding first: the fitting robust tile whose words match the task best (retrieval order)
        return cands[min(f[0] for f in robust)]
    if args.tile_checks:
        best = max(groups.values(), key=lambda g: (len({repo(f[0]) for f in g}) + sum(nmerged[f[0]] - 1 for f in g),
                                                       -min(f[5] for f in g), -g[0][0]))
        best = sorted(best, key=lambda f: (f[5], f[0]))
    else:
        # a merged tile stands for several sources with the same behaviour (sleep phase, m2sleep.py)
        best = max(groups.values(), key=lambda g: (len({repo(f[0]) for f in g}) + sum(nmerged[f[0]] - 1 for f in g),
                                                   -g[0][0]))
    return cands[best[0][0]]


TEXT_CONSTS = []


def ma_pre(params, ex, tid):
    """M-A (m2ma.py): element-level map/filter candidates, checked on the visible examples."""
    import copy as _c
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from m2ma import candidates
    try:
        cs = candidates(params, _c.deepcopy(ex), search, args.budget / 3, args.max_exprs, GLOBS)
    except BaseException:
        cs = []
    if cs:
        print("MAFIT", tid, cs[0][0], cs[0][1][:120], file=sys.stderr)
    return [cs[0][1]] if cs else []


def text_consts(prompt):
    """Integers written in the description (not in example lines), e.g. "divisible by 11" -> 11."""
    keep = [l for l in prompt.split("\n") if not re.search(r"assert|>>>|==|=>|->|\bExample|\bexample|\binput|\boutput", l)]
    out = []
    for m in re.finditer(r"(?<![\w.])(\d{1,4})(?!\w|\.\d)", " ".join(keep)):
        v = m.group(1)
        if v not in out and v not in ("0", "1", "2", "10"):
            out.append(v)
    return out[:4]



def in_child(fn, wall):
    """Run fn() in a forked child and return its JSON-able result, or [] after a hard wall-clock kill.
    Template fill and loop search run candidate code in-process; C-level work (big ints, huge repeats) ignores
    SIGALRM, so a timer alone cannot stop it (APPS hang, 2026-12-28)."""
    import select as _sel
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid()
        try:
            out = fn()
            data = json.dumps(out).encode()
        except BaseException:
            data = b"[]"
        try:
            os.write(w, data)
        finally:
            os._exit(0)
    os.close(w); buf = b""; end = time.time() + wall
    while True:
        left = end - time.time()
        if left <= 0:
            break
        rd, _, _ = _sel.select([r], [], [], left)
        if not rd:
            break
        c = os.read(r, 1 << 16)
        if not c:
            break
        buf += c
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass
    os.close(r); os.waitpid(pid, 0)
    try:
        out = json.loads(buf) if buf else []
    except ValueError:
        out = []
    return [tuple(x) if isinstance(x, list) else x for x in out]


SCAN = None


def solve(item):
    """One task -> (task_id, solution, n_examples, attempted, found_expr, seconds). Runs in a worker process."""
    tid, t = item
    CUR_OWN[0] = t.get("own"); CUR_OWN[1] = tid
    TEXT_CONSTS[:] = text_consts(t["prompt"]) if args.text_consts else []
    prompt, name = t["prompt"], t["entry_point"]
    if args.dataset == "dream":
        ex = [(tuple(a), o) for a, o in t["examples"][: args.n_ex]]
    else:
        ex = parse_examples(prompt, name)
    head = prompt.rstrip("\n")
    sol = None; attempted = False; tile = None
    if args.dump_ex:
        with open(args.dump_ex, "a") as g:
            g.write(json.dumps({"task_id": tid, "examples": [[list(x), o] for x, o in ex]}, default=repr) + "\n")
        return tid, "", len(ex), False, None, 0.0
    if args.dataset == "dream":
        params = [f"a{i}" for i in range(len(t["kinds"]))]
    elif args.dataset == "humaneval":
        m = re.search(r"def\s+" + re.escape(name) + r"\s*\((.*?)\)\s*(->[^:]*)?:", prompt, re.S)
        params = [p.split(":")[0].split("=")[0].strip() for p in m.group(1).split(",") if p.strip()] if m else []
        params = [p for p in params if p and not p.startswith("*")]
    else:
        params = [f"a{i}" for i in range(len(ex[0][0]))] if ex else []
    if not ex and args.assert_forms and args.dataset == "humaneval":
        ex = nl_examples(prompt, params)
    if args.seq_ex and args.dataset != "dream":
        ex = ex + seq_examples(prompt, ex)
    t0 = time.time()
    import copy as _copy
    EX0 = _copy.deepcopy(ex)             # R-0129: candidates run in-process can mutate inputs; later routes get a clean copy
    if ex and params and all(len(a) == len(params) for a, _ in ex):
        attempted = True; found = []
        pre = None
        if args.const_first and TEXT_CONSTS and len(ex) <= 2 and all(isinstance(o, bool) for _, o in ex):
            try:
                pre = [e for e in search(params, ex, args.budget / 2, args.max_exprs, k=400)
                       if any(re.search(r"(?<![\w.])" + c + r"(?![\w.])", e) for c in TEXT_CONSTS)]
            except Exception:
                pre = None
        if args.ma == 2 and not pre and ex:
            pre = ma_pre(params, ex, tid) or None
        if pre:
            pass
        elif args.retr < 0 and (args.dataset != "dream" or args.exclude_own):
            tile = tiles_in_child(prompt, params, ex, max_fit=args.oracle or args.max_fit)
            if args.mc and tile:
                try:
                    sys.path.insert(0, str(Path(__file__).resolve().parent))
                    import m2mc, m2probe
                    _pr = [tuple(a) for a, _ in m2probe.probes([(list(a), o) for a, o in ex])]
                    _r = m2mc.repair(tile, prompt, _copy.deepcopy(ex), _pr)
                    if _r:
                        print("MCFIX", tid, _r[0], file=sys.stderr)
                        tile = _r[1]
                except BaseException:
                    pass
            if args.oracle and LAST_FITS:
                # analysis only (dev half): every fitting tile as a separate sample, to see if the right one was there
                with open(OUT / f"{args.tag}_oracle.jsonl", "a") as g:
                    for tc in LAST_FITS:
                        cl = f"_tile({', '.join(params)})"
                        if args.dataset == "humaneval":
                            sl = head + "\n" + textwrap.indent("import math, collections, functools, itertools, re, string, operator, heapq, bisect\n" + tc, "    ") + f"\n    return {cl}\n"
                        else:
                            sl = prompt + "\nimport math, collections, functools, itertools, re, string, operator, heapq, bisect\n" + tc + f"\ndef {name}({', '.join(params)}):\n    return {cl}\n"
                        g.write(json.dumps({"task_id": tid, "solution": sl}) + "\n")
        try:
            if tile:
                raise StopIteration
            if args.ma == 1 and not pre and ex:
                pre = ma_pre(params, ex, tid) or None
            comp, cdefs = compose_pieces(prompt, len(params)) if args.compose else ({}, {})
            GLOBS.update(comp)
            lists = guide_lists(prompt, len(params), args.guide) if args.guide else None
            found = pre[:1] if pre else search(params, ex, args.budget, args.max_exprs, k=1 if args.rank == "short" else args.k,
                                               comp=comp, lists=lists)
            if os.environ.get("KHAM_EVLOG"):
                print("EVLOG", name, LAST_N_EV[0], file=sys.stderr)
            expr = None
            if found:
                rk = (lambda e: 0) if args.rank == "short" else (lambda e: prior_score(e, prompt))
                if args.select == "cluster" and len(found) > 1:
                    expr = cluster_pick(found, params, ex, rk)
                elif args.select == "spec":
                    expr, _rej = spec_pick(found, params, ex, rk)
                elif args.select == "learned":
                    feats = cand_features(found, params, ex, prompt)
                    W = verifier_weights()
                    expr = max(found, key=lambda e: sum(W.get(k, 0.0) * v for k, v in feats[e].items()))
                else:
                    expr = found[0] if args.rank == "short" else max(found, key=rk)
        except TO:                       # a timer that fired outside the guarded region
            expr = None
        except StopIteration:            # a tile fitted first (--retr < 0)
            expr = None
        signal.setitimer(signal.ITIMER_REAL, 0)
        sol = expr or None
        used = [n for n in (cdefs if args.compose and not tile else {}) if sol and re.search(r"\b" + n + r"\(", sol)]
        pre_defs = "".join(cdefs[n] for n in used)
        for n in list(GLOBS):
            if re.fullmatch(r"[TB]\d+", n):
                GLOBS.pop(n)
        if not sol and not tile and args.retr > 0 and args.dataset != "dream":
            tile = tiles_in_child(prompt, params, ex)
        ex = _copy.deepcopy(EX0)
        if not sol and not tile and args.tfill and ex:
            try:
                from m2tfill import fill_search
                import m2tfill as _tf
                _tf.COMPOSE[0] = args.tcompose
                _w = re.findall(r"[a-z]{3,}", prompt.lower()); _own = t.get("src") if args.exclude_own else None
                fl = in_child(lambda: fill_search(params, ex, _w, args.tfill, GLOBS, consts=TEXT_CONSTS, own=_own),
                              args.tfill * 2 + 3)
            except BaseException:
                fl = []
            signal.setitimer(signal.ITIMER_REAL, 0)
            if fl:
                tile = fl[0]
                print("TFILLFIT", tid, file=sys.stderr)
        ex = _copy.deepcopy(EX0)
        if not sol and not tile and args.fold and ex:
            def _fold():
                from m2fold import fold_search
                from m2fold import split_search, solve_one
                cs = ["0", "1", "2"] + TEXT_CONSTS
                if os.environ.get("KHAM_DEBUG"):
                    print("FOLDTRY", tid, ex[:2], cs, file=sys.stderr)
                fl = split_search(params, ex, args.fold * 1.5, GLOBS, consts=cs) if args.fold_split else []
                if not fl:
                    if args.vote:      # R-0133 KHAM-V1: all routes, then behaviour voting on perturbed inputs
                        from m2fold import solve_all, vote
                        fl = vote(solve_all(params, ex, args.fold * 1.5, GLOBS, cs), _copy.deepcopy(EX0), GLOBS)
                    else:
                        one = solve_one(params, ex, args.fold * 1.5, GLOBS, cs) if args.fold_split else None
                        fl = [one] if one else []
                if not fl and not args.fold_split:
                    from m2fold import shapes_search
                    fl = shapes_search(params, ex, args.fold / 2, GLOBS, consts=cs)
                    fl = fl or fold_search(params, ex, args.fold, GLOBS, consts=cs)
                return fl
            try:
                fl = in_child(_fold, args.fold * 4 + 5)
            except BaseException as e:
                if os.environ.get("KHAM_DEBUG"):
                    import traceback; traceback.print_exc()
                fl = []
            signal.setitimer(signal.ITIMER_REAL, 0)
            if fl:
                tile = fl[0]
                print("FOLDFIT", tid, file=sys.stderr)
        ex = _copy.deepcopy(EX0)
        if not sol and not tile and args.tfill_ops and ex:
            try:
                from m2tfill import ops_search
                _w = re.findall(r"[a-z]{3,}", prompt.lower()); _own = t.get("src") if args.exclude_own else None
                fl = in_child(lambda: ops_search(params, ex, _w, args.tfill_ops, GLOBS, consts=TEXT_CONSTS, own=_own,
                                                 control=bool(args.tfill_ops_ctrl)), args.tfill_ops * 2 + 3)
            except BaseException:
                fl = []
            signal.setitimer(signal.ITIMER_REAL, 0)
            if fl:
                tile = fl[0]
                print("OPSFIT" if not args.tfill_ops_ctrl else "OPSCTRLFIT", tid, file=sys.stderr)
        if not sol and not tile and args.funcs_fb and args.retr < 0:
            # R-0125: a second, newer store used only when everything else failed, so new tiles fill gaps and
            # can never displace a tile from the main store (R-0114/R-0116 losses came from such displacement)
            global TILES
            keep, keepf = TILES, args.funcs
            TILES, args.funcs = None, args.funcs_fb
            try:
                tile = tiles_in_child(prompt, params, ex, max_fit=args.max_fit)
            finally:
                TILES, args.funcs = keep, keepf
            if tile:
                print("FBFIT", tid, file=sys.stderr)
        if not sol and not tile and args.scan_file and ex:
            # R-0148: whole-store fallback (fits precomputed by store_scan.py, which runs each tile once for all
            # tasks); only where nothing else was found, so it never displaces an answer
            global SCAN
            if SCAN is None:
                import gzip
                SCAN = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / args.scan_file, "rt"))
            own = CUR_OWN[0] if args.exclude_own else None
            pool = [recalias({"c": code, "src": src}) for src, code in SCAN.get(tid, [])
                    if not (own and src.endswith(":" + own))]
            if pool:
                tile = tiles_in_child(prompt, params, ex, max_fit=args.max_fit, given=pool)
            if tile:
                print("SCANFIT", tid, file=sys.stderr)
        if not sol and not tile and args.gen:
            gt = gen_tiles(tid, params)
            if gt:
                tile = tiles_in_child(prompt, params, ex, max_fit=len(gt), given=gt)
    secs = time.time() - t0
    if tile:
        call = f"_tile({', '.join(params)})"
        if args.dataset == "humaneval":
            body = textwrap.indent("import math, collections, functools, itertools, re, string, operator, heapq, bisect\n"
                                   + tile, "    ")
            solution = head + "\n" + body + f"\n    return {call}\n"
        else:
            solution = (prompt + "\nimport math, collections, functools, itertools, re, string, operator, heapq, bisect\n"
                        + tile + f"\ndef {name}({', '.join(params)}):\n    return {call}\n")
        return tid, solution, len(ex), attempted, "TILE " + tile.split("\n")[1].strip()[:60], secs
    pre_defs = locals().get("pre_defs", "")
    if args.dataset == "humaneval":
        imp = "\n    import math, collections, functools" if sol else ""
        pd = ("\n" + textwrap.indent(pre_defs, "    ")) if pre_defs else ""
        solution = head + (f"{imp}{pd}\n    return {sol}\n" if sol else "\n    pass\n")
    else:
        sig = ", ".join(params) if params else "*args"
        solution = prompt + f"\nimport math, collections, functools\n{pre_defs}def {name}({sig}):\n    return {sol if sol else 'None'}\n"
    if args.dump and attempted:
        rec = {"task_id": tid, "params": params, "found": found if found else [], "picked": sol}
        if args.dataset == "dream" and found:
            feats = cand_features(found, params, ex, prompt)
            hid = [(tuple(a), o) for a, o in (t["examples"][args.n_ex:] + t["hidden"])]
            rec["cands"] = [dict(e=e, f=feats[e], y=int(expr_correct(e, params, hid))) for e in found]
        with open(OUT / f"{args.tag}_all.jsonl", "a") as g:
            g.write(json.dumps(rec) + "\n")
    return tid, solution, len(ex), attempted, sol, secs


items = [(tid, t) for tid, t in data.items() if args.split == "all" or args.dataset == "dream" or half(tid) == args.split]
si, sn = (int(x) for x in args.shard.split("/"))
items = [it for j, it in enumerate(items) if j % sn == si]
if os.environ.get("KHAM_ONLY"):
    items = [it for it in items if it[0] in os.environ["KHAM_ONLY"].split(",")]
out = open(OUT / f"{args.tag}.jsonl", "w")
st = dict(tasks=0, with_examples=0, found=0, seconds=0.0, workers=args.workers, shard=args.shard)
t_wall = time.time()
def run_forked(items, workers):
    """One forked process group per task, at most `workers` at once, hard wall-clock kill (used with --compose:
    tile code inside the search can hang, swallow timers or take a pool worker down)."""
    import select
    pending = list(items); live = {}          # read fd -> [pid, item, buf, deadline]
    limit = 6 * args.budget + 4 * args.fold + 2 * args.tfill + 2 * args.tfill_ops + 60
    while pending or live:
        while pending and len(live) < workers:
            item = pending.pop(0)
            r, w = os.pipe(); pid = os.fork()
            if pid == 0:
                os.close(r); os.setsid()
                # tile code may read stdin (input()), print, or write to inherited descriptors: give it nothing
                dn = os.open(os.devnull, os.O_RDWR)
                for fd in (0, 1):           # stderr kept: route markers (TFILLFIT, FOLDFIT, ...) are diagnostics
                    os.dup2(dn, fd)
                try:
                    os.close(out.fileno())
                except OSError:
                    pass
                try:
                    os.write(w, json.dumps(solve(item)).encode())
                except BaseException:
                    pass
                os._exit(0)
            os.close(w); live[r] = [pid, item, b"", time.time() + limit]
        now = time.time()
        rd, _, _ = select.select(list(live), [], [], max(0.0, min(v[3] for v in live.values()) - now))
        done = []
        for r in rd:
            c = os.read(r, 1 << 16)
            if c:
                live[r][2] += c
            else:
                done.append(r)
        done += [r for r, v in live.items() if time.time() > v[3] and r not in done]
        for r in done:
            pid, item, buf, _ = live.pop(r)
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            os.close(r); os.waitpid(pid, 0)
            try:
                yield tuple(json.loads(buf))
            except ValueError:
                tid, t = item
                p = t.get("prompt", "")
                yield (tid, p + "\n    pass\n" if args.dataset == "humaneval" else p + "\ndef _none():\n    pass\n",
                       0, True, None, limit)


pool = None
if args.compose or (args.workers > 1 and args.forked):
    # load the large shared stores once in the parent so each per-task fork shares them copy-on-write
    if TILES is None and not args.funcs_fb:
        import gzip as _gz
        TILES = json.load(_gz.open(Path(__file__).resolve().parent / "assets" / args.funcs, "rt"))
    if args.tfill:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import m2tfill as _tfw
            _tfw.lib()
            if args.tfill_ops:
                _tfw.subs()
        except Exception:
            pass
    # 2026-12-28: Pool(maxtasksperchild) re-forks workers from its handler thread; a fork taken while another
    # thread holds a lock deadlocks the new worker (seen on APPS). One fork per task from the main thread instead.
    results = run_forked(items, max(1, args.workers))
elif args.workers > 1:
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(args.workers, maxtasksperchild=8)
    results = pool.imap_unordered(solve, items)
else:
    results = map(solve, items)
for tid, solution, nex, attempted, sol, secs in results:
    out.write(json.dumps({"task_id": tid, "solution": solution}) + "\n"); out.flush()
    st["tasks"] += 1; st["with_examples"] += attempted; st["found"] += bool(sol); st["seconds"] += secs
    print(f"[{st['tasks']}/{len(items)}] {tid}: examples {nex} found {sol!r:.80}", flush=True)
if pool is not None:
    pool.close(); pool.join()
st["wall_seconds"] = round(time.time() - t_wall, 1)
json.dump(st, open(OUT / f"{args.tag}_meta.json", "w"), indent=1)
print(json.dumps(st))
