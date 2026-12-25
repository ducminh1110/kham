"""X1: does the wake phase learn fast and well enough? One config per run.

  python kham/x1.py --mode xor --bits 24 --minutes 30 --tag A     (design as written)
  python kham/x1.py --mode maj --bits 12 --minutes 30 --tag B     (majority keys, wider LSH, from E0)

Reads data/train.bin in order (same tokenizer and data as the CPU transformer), evaluates frozen on the
first --val tokens of data/val.bin, loss on the assistant's tokens only (same mask the transformer used).
Writes logs/kham_x1_<tag>.json.
"""
import argparse, json, math, sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core import codebook, tiebreak, Store
import wake

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["xor", "maj"], default="xor")
ap.add_argument("--tables", type=int, default=16)
ap.add_argument("--bits", type=int, default=24)
ap.add_argument("--per-table", type=int, default=64)
ap.add_argument("--probes", type=int, default=0)
ap.add_argument("--cap", type=int, default=300_000)
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--max-tokens", type=float, default=30e6)
ap.add_argument("--val", type=int, default=100_000)
ap.add_argument("--tag", default="A")
ap.add_argument("--share", type=float, default=0.0)
ap.add_argument("--hit-ctx", type=int, default=0)
args = ap.parse_args()

V = 8192
tr = np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64)
trm = np.fromfile("data/train.mask", dtype=np.uint8)
va = np.fromfile("data/val.bin", dtype=np.uint16).astype(np.int64)[: args.val]
vam = np.fromfile("data/val.mask", dtype=np.uint8)[: args.val]

# context type for Hedge weights: kind of the previous token
vocab = json.load(open("data/tok.json"))["model"]["vocab"]
ctype = np.zeros(V, np.int64)
for tokstr, i in vocab.items():
    if tokstr.startswith("<|"):
        ctype[i] = 0
    elif tokstr.startswith("Ġ"):
        ctype[i] = 1
    elif not any(ch.isalpha() for ch in tokstr):
        ctype[i] = 2
    else:
        ctype[i] = 3

packed, bits = codebook(V, seed=1)
tb = tiebreak(1)
st = Store(wake.L, args.cap, tables=args.tables, bits=args.bits, bucket_bits=20)
logw = np.zeros((16, wake.L))
uni = np.ones(V)
# m, per_table, probes, theta_near, tau_low, tau_high, eta, beta   (design appendix B where it gives one)
params = np.array([8, args.per_table, args.probes, 3500, 1.0, 6.0, 0.1, 0.1, args.share, args.hit_ctx])
mode = 0 if args.mode == "xor" else 1


def go(tokens, mask, a, b, learn):
    stats = np.zeros(8)
    wake.run(tokens, mask, a, b, learn, mode, packed, bits, tb,
             st.keys, st.sym, st.cnt, st.right, st.wrong, st.uses, st.last, st.src, st.ldst, st.lw, st.n, args.cap,
             st.heads, st.nxt, st.pos, st.stamp, st.qid, ctype, logw, uni, params, stats)
    return stats


go(tr, trm, 0, 200, 0)  # compile
marks = [250e3, 500e3, 1e6, 2e6, 4e6, 8e6, 16e6, 30e6]
done, wake_sec, hist = 0, 0.0, []
tot = np.zeros(8)
chunk = 50_000
while True:
    t0 = time.time()
    s = go(tr, trm, done, min(done + chunk, len(tr)), 1)
    wake_sec += time.time() - t0
    tot += s
    done += chunk
    stop = wake_sec > args.minutes * 60 or done >= args.max_tokens or s[7] > 0
    if (marks and done >= marks[0]) or stop:
        while marks and done >= marks[0]:
            marks.pop(0)
        t0 = time.time()
        ev = go(va, vam, 0, len(va), 0)
        h = dict(tokens=done, wake_min=round(wake_sec / 60, 2), us_per_token=round(wake_sec / done * 1e6, 1),
                 tiles=[int(x) for x in st.n], train_online_bits=round(tot[0] / tot[1], 3),
                 val_bits=round(ev[2] / ev[3], 3), val_nats=round(ev[2] / ev[3] * math.log(2), 3),
                 new=int(tot[4]), hebbian=int(tot[5]), rewards=int(tot[6]), eval_min=round((time.time() - t0) / 60, 2),
                 hedge_w=[[round(float(2 ** x), 2) for x in row] for row in logw[::4] if row.any()])
        hist.append(h)
        print(json.dumps(h), flush=True)
        json.dump(dict(args=vars(args), hist=hist), open(f"/mnt/data/kham/logs/kham_x1_{args.tag}.json", "w"), indent=1)
    if stop:
        print("stopped:", "store full" if s[7] > 0 else "budget", flush=True)
        break
