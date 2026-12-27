"""Build the plan index for m2search --plans from teacher plan modules (m2plans.py).
python m2planidx.py assets/plans_N.json.gz DIR [DIR ...]"""
import ast, gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2retr import words


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    plans = []
    for d in dirs:
        pf = Path(d) / "plans.jsonl"
        if not pf.exists():
            continue
        for line in open(pf):
            r = json.loads(line)
            src = (Path(d) / r["file"]).read_text(errors="replace")
            tree = ast.parse(src)
            fns = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
            if r["name"] not in fns:
                continue
            steps = []
            for st in r["steps"]:
                f = fns.get(st["name"])
                if f is None:
                    break
                steps.append(dict(name=st["name"], doc=st["doc"], args=st["args"], code=ast.get_source_segment(src, f)))
            else:
                main = fns[r["name"]]
                plans.append(dict(file=Path(d).name + "/" + r["file"], src=r["src"], name=r["name"],
                                  n_args=len(main.args.args), k=sorted(set(words(r["desc"]))), steps=steps,
                                  main=ast.get_source_segment(src, main)))
    json.dump({"plans": plans}, gzip.open(out, "wt"))
    print(json.dumps({"plans": len(plans)}))


if __name__ == "__main__":
    main()
