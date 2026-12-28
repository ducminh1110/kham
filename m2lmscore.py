"""KHAM-R1 (owner: "train it to understand the task"): the from-scratch minGRU language model (m2gru.py, no
transformer, no borrowed weights) is used as a reader, not as a writer. For a task description and a candidate
program that already fits the examples, score = mean log-probability of the program body given
`def name(params):\n    \"\"\"description\"\"\"\n`. A program that the text "predicts" scores higher. This is the
reranking idea of coder-reviewer / likelihood reranking, done with KHẢM's own small model."""
import json, math, re, sys
import torch

_M = {}


def load(ckpt, tok):
    if "m" not in _M:
        sys.path.insert(0, __file__.rsplit("/", 1)[0])
        from m2gru import LM
        from tokenizers import Tokenizer
        ck = torch.load(ckpt, map_location="cpu")
        m = LM(**ck["cfg"]); m.load_state_dict(ck["model"]); m.eval()
        torch.set_num_threads(4)
        _M.update(m=m, tok=Tokenizer.from_file(tok))
    return _M["m"], _M["tok"]


def split_tile(code):
    """'def _tile(a, b):\n    body' -> (['a','b'], body)"""
    m = re.match(r"\s*def _tile\((.*?)\):\n", code)
    if not m:
        return None, None
    return [p.strip() for p in m.group(1).split(",") if p.strip()], code[m.end():]


@torch.no_grad()
def score(name, desc, code, ckpt, tok, ctx=512):
    m, T = load(ckpt, tok)
    params, body = split_tile(code)
    if body is None:
        return -99.0
    head = f"def {name}({', '.join(params)}):\n    \"\"\"{desc.strip()}\"\"\"\n"
    a = T.encode(head).ids
    b = T.encode(body).ids
    ids = (a + b)[:ctx]
    if len(ids) <= len(a):
        return -99.0
    x = torch.tensor([ids])
    lp = torch.log_softmax(m(x[:, :-1]).float(), -1)
    tgt = x[:, 1:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
    body_lp = tok_lp[len(a) - 1:]
    return float(body_lp.mean())
