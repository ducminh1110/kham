"""Causal syntactic state for every BPE token of the M0 code data (M0 attempt 3, option C).

For token t starting at character offset o, the features come only from text[:o]:
  a Python token (from tokenize on the whole file) counts as complete if it ends before o, or ends exactly at o and
  its end cannot move (NEWLINE/NL, string end, ( ) [ ] { } , ; ~). Otherwise it is the "partial" token: only its
  class is used. A unit test (--check N) re-tokenizes text[:o] for random positions and compares.

Writes /mnt/data/kham/data/pystd/{train,dev}_syn.npy: int32 (n_tokens, NF), aligned with train.bin / dev.bin
(row of -1 at <|doc|> positions), and syn_vocab.json.
"""
import argparse, bisect, builtins, io, json, keyword, sys, tokenize, zlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

P = Path("/mnt/data/kham/data/pystd")
SRC = Path("/usr/lib/python3.14")
COLS = ["head", "ntok", "br1", "br2", "depth", "blk1", "blk2", "prev1", "prev2", "partial", "bind", "linepos", "indent"]
NF = len(COLS)
FIXED_OPS = set("()[]{},;~")
STR_T = {tokenize.STRING, getattr(tokenize, "FSTRING_START", -1), getattr(tokenize, "FSTRING_MIDDLE", -2),
         getattr(tokenize, "FSTRING_END", -3), getattr(tokenize, "TSTRING_START", -4),
         getattr(tokenize, "TSTRING_MIDDLE", -5), getattr(tokenize, "TSTRING_END", -6)}
END_STR = {tokenize.STRING, getattr(tokenize, "FSTRING_END", -3), getattr(tokenize, "TSTRING_END", -6)}
BUILTINS = set(dir(builtins))
BLOCK_KW = {"def", "class", "if", "elif", "else", "for", "while", "try", "except", "finally", "with", "async", "match", "case"}


NNAMES = 8


class Scope(set):
    """A set of bound names that also remembers the order of the latest binding (most recent last)."""
    def __init__(self, items=()):
        super().__init__(); self.order = []
        for x in items:
            self.add(x)

    def add(self, x):
        if x in self:
            self.order.remove(x)
        super().add(x); self.order.append(x)

    def recent(self):
        return self.order[-NNAMES:][::-1]


class Vocab:
    def __init__(self):
        self.d = [dict() for _ in range(NF)]

    def __call__(self, c, v):
        d = self.d[c]
        if v not in d:
            d[v] = len(d)
        return d[v]


def py_tokens(text):
    """List of (type, string, start_off, end_off) from tokenize; stops quietly at a tokenizer error."""
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    out = []
    try:
        for tk in tokenize.generate_tokens(io.StringIO(text).readline):
            if tk.type == tokenize.ENDMARKER:
                break
            if tk.start[0] - 1 >= len(starts) or starts[tk.start[0] - 1] + tk.start[1] >= len(text):
                break   # tokens the tokenizer adds at end of input (NEWLINE '', DEDENT) are not text
            (r1, c1), (r2, c2) = tk.start, tk.end
            s = starts[r1 - 1] + c1 if r1 - 1 < len(starts) else len(text)
            e = starts[r2 - 1] + c2 if r2 - 1 < len(starts) else len(text)
            out.append((tk.type, tk.string, s, e))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return out, False
    return out, True


def tclass(tp, s):
    if tp == tokenize.NAME:
        return "KW_" + s if keyword.iskeyword(s) else "NAME"
    if tp in STR_T:
        return "STRING"
    if tp == tokenize.NUMBER:
        return "NUMBER"
    if tp == tokenize.OP:
        return "OP_" + s
    return tokenize.tok_name.get(tp, "?")


def partial_class(tp, seen):
    """Class of a token that started before o, judged only from its characters already seen (text[a:o]).
    'f' or 'rb' may still become a string; '.' may still become a number: those count as NAME / OP."""
    c0 = seen[0]
    if c0 in "\"'":
        return "STRING"
    if c0 == "#":
        return "COMMENT"
    if c0.isdigit() or (c0 == "." and len(seen) > 1 and seen[1].isdigit()):
        return "NUMBER"
    if c0.isidentifier():
        return "STRING" if any(q in seen for q in "\"'") else "NAME"
    if c0 in " \t\f\n\r":
        return None   # leading whitespace: whether it becomes an INDENT depends on what follows (future)
    return "OP"


def snapshots(toks, V):
    """State after consuming 0..len(toks) complete tokens: array (len+1, 9) of the token-derived columns
    head, ntok, br1, br2, depth, blk1, blk2, prev1, prev2, plus bind (index 9 here, column 'bind')."""
    n = len(toks)
    S = np.zeros((n + 1, 10), np.int32)
    NM = np.zeros((n + 1, NNAMES), np.int64)   # crc32+1 of the latest bound names in the innermost scope
    head, ntok, brs, blocks, prevs = "start", 0, [], [], ["BOF", "BOF"]
    last_head_line = "start"
    scopes = [Scope()]        # module scope at the bottom; one per def
    params = [set()]
    scope_is_def = [False]
    pending_scope = None      # params collected for a def whose INDENT has not come yet
    lhs_names, stmt_names, bind = [], [], "none"
    def_param_mode = False; expect_param = False
    in_for_target = False; after_as = False; in_import = False
    prev_sig = ("BOF", "")

    def snap(i):
        S[i] = [V(0, head), V(1, min(ntok, 6)), V(2, brs[-1] if brs else "-"), V(3, brs[-2] if len(brs) > 1 else "-"),
                V(4, min(len(brs), 3)), V(5, blocks[-1] if blocks else "-"), V(6, blocks[-2] if len(blocks) > 1 else "-"),
                V(7, prevs[-1]), V(8, prevs[-2]), V(10, bind)]
        sc = next(x for x in reversed(scopes) if x is not None)
        for j, nm in enumerate(sc.recent()):
            NM[i, j] = zlib.crc32(nm.encode()) + 1
    snap(0)
    for i, (tp, s, a, b) in enumerate(toks):
        c = tclass(tp, s)
        if tp in (tokenize.NL, tokenize.COMMENT):
            snap(i + 1); continue
        if tp == tokenize.NEWLINE:
            last_head_line = head if head not in ("start",) else last_head_line
            if head == "KW_def" and pending_scope is None:
                pass
            head, ntok, lhs_names = "start", 0, []
            in_for_target = after_as = in_import = False
            prevs = [prevs[-1], "NEWLINE"]
            snap(i + 1); continue
        if tp == tokenize.INDENT:
            blocks.append(last_head_line)
            if last_head_line == "KW_def" and pending_scope is not None:
                scopes.append(Scope(pending_scope.order)); params.append(set(pending_scope)); scope_is_def.append(True)
            else:
                scopes.append(None); params.append(None); scope_is_def.append(False)
            pending_scope = None
            prevs = [prevs[-1], "INDENT"]
            snap(i + 1); continue
        if tp == tokenize.DEDENT:
            if blocks:
                blocks.pop()
            if len(scopes) > 1:
                scopes.pop(); params.pop(); scope_is_def.pop()
            prevs = [prevs[-1], "DEDENT"]
            snap(i + 1); continue
        # a significant token
        cur_scope = next(sc for sc in reversed(scopes) if sc is not None)
        cur_params = next((pp for pp in reversed(params) if pp is not None), set())
        if ntok == 0:
            if c.startswith("KW_"):
                head = c
            elif c == "OP_@":
                head = "deco"
            else:
                head = "expr"
            if head == "KW_for":
                in_for_target = True
            if head in ("KW_import", "KW_from"):
                in_import = True
            if head == "KW_def":
                pending_scope = Scope()
        ntok += 1
        if tp == tokenize.NAME and not keyword.iskeyword(s):
            if prev_sig == ("OP", "."):
                bind = "attr"
            elif s == "self":
                bind = "self"
            elif s in cur_params:
                bind = "param"
            elif s in cur_scope:
                bind = "local" if len(scopes) > 1 and scope_is_def[-1] else "global"
            elif s in scopes[0]:
                bind = "global"
            elif s in BUILTINS:
                bind = "builtin"
            else:
                bind = "new"
            # bindings made by this name
            if head == "KW_def" and prev_sig == ("NAME", "def"):
                cur_scope.add(s)
            elif head == "KW_class" and prev_sig == ("NAME", "class"):
                cur_scope.add(s)
            elif head == "KW_def" and brs and brs[-1] == "(def" and len(brs) == 1 and expect_param:
                if pending_scope is not None:
                    pending_scope.add(s)
            elif in_for_target and not brs or (in_for_target and brs and brs[-1].startswith("(grp")):
                cur_scope.add(s)
            elif in_import and prev_sig[1] in ("import", "as", ","):
                cur_scope.add(s)
            elif after_as:
                cur_scope.add(s); after_as = False
            elif head == "expr" and not brs and prev_sig[1] not in (".",):
                lhs_names.append(s)
        if tp == tokenize.NAME and s == "in" and in_for_target and not brs:
            in_for_target = False
        if tp == tokenize.NAME and s == "as":
            after_as = True
        if tp == tokenize.OP:
            if s in "([{":
                pk, ps = prev_sig
                if s == "(":
                    if head == "KW_def" and pk == "NAME" and not brs:
                        ctx = "(def"
                    elif head == "KW_class" and not brs:
                        ctx = "(cls"
                    elif pk == "NAME" and not keyword.iskeyword(ps) or ps in (")", "]"):
                        ctx = "(call"
                    else:
                        ctx = "(grp"
                elif s == "[":
                    ctx = "[sub" if (pk == "NAME" and not keyword.iskeyword(ps)) or ps in (")", "]", "}") or pk == "STRING" else "[lst"
                else:
                    ctx = "{"
                brs.append(ctx)
            elif s in ")]}":
                if brs:
                    brs.pop()
            if s in ("=", "+=", "-=", "*=", "/=", "//=", "%=", "|=", "&=", "^=", ">>=", "<<=", "**=", "@=", ":=") and not brs and head == "expr":
                for nm in lhs_names:
                    cur_scope.add(nm)
                lhs_names = []
                head = "assign"
        if head == "KW_def" and brs == ["(def"]:
            expect_param = (tp == tokenize.OP and s in ("(", ",")) or (tp == tokenize.OP and s in ("*", "**"))
        prev_sig = ("NAME", s) if tp == tokenize.NAME else ("OP", s) if tp == tokenize.OP else (c, "")
        prevs = [prevs[-1], c if c != "NAME" else "NAME"]
        snap(i + 1)
    return S, NM


def complete_keys(toks):
    """Monotone key per token: complete at offset o iff key <= 2*o."""
    keys = []
    m = -1
    for tp, s, a, b in toks:
        fixed = tp in (tokenize.NEWLINE, tokenize.NL) or tp in END_STR or (tp == tokenize.OP and s in FIXED_OPS)
        k = 2 * b if fixed else 2 * b + 1
        m = max(m, k)
        keys.append(m)
    return keys


def file_features(text, offsets, V):
    """offsets: start char offset of each BPE token of the file. Returns (n, NF) int32."""
    toks, ok = py_tokens(text)
    S, NM = snapshots(toks, V)
    keys = complete_keys(toks)
    out = np.zeros((len(offsets), NF), np.int32)
    names = np.zeros((len(offsets), NNAMES), np.int64)
    piece = 0; last_partial = -1
    for j, o in enumerate(offsets):
        K = bisect.bisect_right(keys, 2 * o)
        row = S[K]
        names[j] = NM[K]
        pc = partial_class(toks[K][0], text[toks[K][2]:o]) if K < len(toks) and toks[K][2] < o else None
        if pc is not None:
            piece = piece + 1 if last_partial == K else 1
            last_partial = K
            part = f"{pc}{min(piece, 3)}"
        else:
            part = "none"; last_partial = -1; piece = 0
        ls = text.rfind("\n", 0, o) + 1
        pre = text[ls:o]                      # the current line up to o: prefix only
        at_start = pre.strip() == ""
        ind = min((len(pre) - len(pre.lstrip(" \t"))) // 4, 5)
        out[j, :9] = row[:9]
        out[j, 9] = V(9, part)
        out[j, 10] = row[9]
        out[j, 11] = V(11, "start" if o == ls else ("ws" if at_start else "mid"))
        out[j, 12] = V(12, ind)
    return out, ok, names


def encode_file(tok, text):
    ids, offs = [], []
    base = 0
    for line in text.splitlines(keepends=True):
        e = tok.encode(line)
        ids.extend(e.ids)
        offs.extend(base + a for a, b in e.offsets)
        base += len(line)
    return ids, offs


def build(split_name, files, stream, tok, V):
    DOC = 0
    docs = np.split(stream, np.where(stream == DOC)[0])[1:]
    assert len(docs) == len(files), (len(docs), len(files))
    rows = []; nrows = []; bad = 0; misaligned = 0
    for f, d in zip(files, docs):
        text = (SRC / f).read_text(errors="replace")
        body = d[1:]
        lines = text.splitlines(keepends=True)
        ids, offs = [], []
        base = 0; p = 0
        for line in lines:
            e = tok.encode(line)
            L = e.ids
            if list(body[p:p + len(L)]) == L:
                ids.extend(L); offs.extend(base + a for a, b in e.offsets); p += len(L)
            base += len(line)
        if p != len(body):
            misaligned += 1
            offs = offs + [offs[-1] if offs else 0] * (len(body) - len(offs))
            offs = offs[:len(body)]
        F, ok, NMf = file_features(text, offs, V)
        bad += not ok
        rows.append(np.full((1, NF), -1, np.int32))
        rows.append(F)
        nrows.append(np.zeros((1, NNAMES), np.int64)); nrows.append(NMf)
    out = np.concatenate(rows); build.names = np.concatenate(nrows)
    assert len(out) == len(stream)
    return out, bad, misaligned


def check(n, seed=0):
    """Causality unit test: features computed with the whole file must equal features computed on text[:o] + a
    sentinel-free truncation, for random dev positions (columns derived from complete tokens + partial class)."""
    tok = Tokenizer.from_file(str(P / "tok.json"))
    files = json.load(open(P / "split.json"))["files"]["dev"]
    rng = np.random.default_rng(seed)
    V = Vocab(); bad = 0; tested = 0; skipped_partial = 0
    for _ in range(n):
        f = files[rng.integers(len(files))]
        text = (SRC / f).read_text(errors="replace")
        ids, offs = encode_file(tok, text)
        if len(offs) < 3:
            continue
        j = int(rng.integers(1, len(offs)))
        o = offs[j]
        full, _, fn = file_features(text, [o], V)
        trunc, ok_t, tn = file_features(text[:o], [o], V)
        if not np.array_equal(fn, tn):
            bad += 1
            print("NAMES MISMATCH", f, o, repr(text[max(0, o - 40):o]))
            continue
        tested += 1
        cols = [c for c in range(NF) if ok_t or COLS[c] != "partial"]   # a cut inside a string stops the tokenizer
        skipped_partial += not ok_t
        if not np.array_equal(full[:, cols], trunc[:, cols]):
            bad += 1
            if bad <= 5:
                diff = [COLS[c] for c in range(NF) if full[0, c] != trunc[0, c]]
                print("MISMATCH", f, o, repr(text[max(0, o - 40):o]), "|", repr(text[o:o + 10]), diff)
    print(f"causality check: {tested} positions, {bad} mismatches "
          f"('partial' not compared at {skipped_partial} cuts inside a string; it is computed from text[a:o] only)")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--with-test", action="store_true", help="also the test split (only for a milestone confirmation)")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if check(a.check) else 0)
    tok = Tokenizer.from_file(str(P / "tok.json"))
    split = json.load(open(P / "split.json"))["files"]
    V = Vocab()
    info = {}
    for name in ("train", "dev") + (("test",) if "--with-test" in sys.argv else ()):
        stream = np.fromfile(P / f"{name}.bin", dtype=np.uint16).astype(np.int64)
        F, bad, mis = build(name, split[name], stream, tok, V)
        np.save(P / f"{name}_syn.npy", F)
        np.save(P / f"{name}_scope.npy", build.names)
        info[name] = dict(tokens=len(F), tokenize_errors=bad, misaligned_files=mis)
        print(name, info[name], flush=True)
    info["vocab_sizes"] = {COLS[c]: len(V.d[c]) for c in range(NF)}
    json.dump(dict(info=info, vocab=[{str(k): v for k, v in d.items()} for d in V.d]), open(P / "syn_vocab.json", "w"))
    print(info["vocab_sizes"])
