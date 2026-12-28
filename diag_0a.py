"""D-026 0a (diagnostic only): can a strong reader pick the right program among fitting candidates from the text?
Outputs go to /mnt/data/kham/diag only; never into KHAM's stores, corpora or training data.
usage: diag_0a.py LABELED SELFVAL OUT --mode text|noex --workers 4"""
import json, sys, random, re, argparse, concurrent.futures as cf, urllib.request
sys.path.insert(0, "."); import m2distill as D
ap = argparse.ArgumentParser(); ap.add_argument("lab"); ap.add_argument("sv"); ap.add_argument("out")
ap.add_argument("--mode", default="text"); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214-free"); ap.add_argument("--base", default="https://api.tokenrouter.com/v1")
a = ap.parse_args()
SV = {json.loads(l)["task_id"]: json.loads(l) for l in open(a.sv)}
L = [json.loads(l) for l in open(a.lab)]
L = [r for r in L if any(f["y"] for f in r["fits"]) and any(not f["y"] for f in r["fits"])]
k = D.key()
def ask(r):
    rnd = random.Random(r["task_id"])
    right = [f for f in r["fits"] if f["y"]]; wrong = [f for f in r["fits"] if not f["y"]]
    rnd.shuffle(right); rnd.shuffle(wrong)
    shown = right[:1] + (right[1:] + wrong)[:7] if len(r["fits"]) > 8 else r["fits"][:]
    rnd.shuffle(shown)
    letters = "ABCDEFGH"
    sv = SV[r["task_id"]]
    desc = (r.get("text") or " ".join(sv["words"])) if a.mode == "text" else "(no description given)"
    ex = "\n".join(f"  f{tuple(i)!r} == {o!r}" for i, o in sv["examples"])
    cands = "\n\n".join(f"Candidate {letters[i]}:\n{f['code']}" for i, f in enumerate(shown))
    msg = (f"Task description: {desc}\nExamples (all candidates pass these):\n{ex}\n\n{cands}\n\n"
           "Which candidate is the intended function for this task? Answer with one letter only.")
    body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": msg}], "max_tokens": 4000, "temperature": 0}).encode()
    import time
    for t_ in range(6):
        try:
            req = urllib.request.Request(a.base + "/chat/completions", body, {"Authorization": "Bearer " + k, "Content-Type": "application/json"})
            txt = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"] or ""
            m = re.findall(r"\b([A-H])\b", txt.strip().split("\n")[-1]) or re.findall(r"\b([A-H])\b", txt)
            pick = letters.index(m[-1]) if m and letters.index(m[-1]) < len(shown) else None
            return dict(task_id=r["task_id"], n=len(shown), n_right=sum(f["y"] for f in shown),
                        ok=(pick is not None and shown[pick]["y"]), answered=pick is not None, tail=txt[-80:])
        except Exception as e:
            err = type(e).__name__ + str(getattr(e, 'code', ''))
            time.sleep(15 * (t_ + 1))
    return dict(task_id=r["task_id"], n=len(shown), n_right=sum(f["y"] for f in shown), ok=False, answered=False, err=err)
with cf.ThreadPoolExecutor(a.workers) as ex:
    R = list(ex.map(ask, L))
with open(a.out, "w") as g:
    for x in R: g.write(json.dumps(x) + "\n")
n = len(R); print(json.dumps(dict(mode=a.mode, tasks=n, right=sum(x["ok"] for x in R), answered=sum(x["answered"] for x in R),
    random_baseline=round(sum(x["n_right"] / x["n"] for x in R), 1))))
