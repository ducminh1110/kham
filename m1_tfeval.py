"""Bits per byte of a train.py transformer checkpoint on the M1 eval sets (same tokens as m1eval.py).
Sliding window: context = model ctx, stride ctx/2; each target token is scored once, with at least ctx/2 tokens
of context except at the start of the stream. <|doc|> targets are not scored (as in m1eval.py).
  python kham/m1_tfeval.py ckpt/m1_tf_60.pt --tag m1_tf_60_dev
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/ubuntu/minichat")
from model import GPT

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--split", default="dev"); ap.add_argument("--tag", required=True)
a = ap.parse_args()
torch.set_num_threads(8)
P = "/mnt/data/kham/data/m1/"
meta = json.load(open(P + "meta.json")); tokj = json.load(open(P + "tok.json"))
tokbytes = np.zeros(len(tokj["model"]["vocab"]), np.int64)
for s, i in tokj["model"]["vocab"].items():
    tokbytes[i] = len(s)
tokbytes[0] = 0
ck = torch.load(a.ckpt, map_location="cpu"); A = ck["args"]
model = GPT(A["vocab"], A["d"], A["layers"], A["heads"], A["ctx"], ours=A["arch"] == "ours")
model.load_state_dict(ck["model"]); model.eval()
C = A["ctx"]; S = C // 2
res = dict(ckpt=a.ckpt, args=A, domains={})
t0 = time.time()
for d in [d for d in meta["domain_order"] if meta["eval"].get(f"{d}_{args.split}", {}).get("tokens", 0) > 0]:
    key = f"{d}_{a.split}"
    if key not in meta["eval"]:
        continue
    ev = np.fromfile(P + key + ".bin", dtype=np.uint16).astype(np.int64)
    nll = np.zeros(len(ev)); done = np.zeros(len(ev), bool)
    starts = list(range(0, max(len(ev) - C - 1, 0) + 1, S))
    if starts[-1] + C + 1 < len(ev):
        starts.append(len(ev) - C - 1)
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            ss = starts[b:b + 32]
            x = torch.from_numpy(np.stack([ev[s:s + C] for s in ss]))
            y = np.stack([ev[s + 1:s + C + 1] for s in ss])
            lp = torch.log_softmax(model(x).float(), -1)
            l = -lp.gather(-1, torch.from_numpy(y)[..., None])[..., 0].numpy()
            for j, s in enumerate(ss):
                first = 0 if s == 0 else C - S
                for i in range(first, C):
                    t = s + 1 + i
                    if not done[t]:
                        nll[t] = l[j, i]; done[t] = True
    m = (ev != 0) & (np.arange(len(ev)) >= 1)
    assert done[m].all()
    nb = int(tokbytes[ev[m]].sum())
    assert nb == meta["eval"][key]["bytes"]
    res["domains"][d] = dict(bpb=round(float(nll[m].sum() / np.log(2) / nb), 4), nats_per_token=round(float(nll[m].mean()), 4))
    print(d, res["domains"][d], flush=True)
res["eval_min"] = round((time.time() - t0) / 60, 1)
json.dump(res, open(f"/mnt/data/kham/logs/{a.tag}.json", "w"), indent=1)
