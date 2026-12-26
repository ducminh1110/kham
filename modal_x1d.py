"""Run x1d.py (M0 HDC experiments) on a serverless Modal GPU, one container per seed, in parallel.

One-time login (by the owner, in a terminal):  /home/ubuntu/minichat/.venv/bin/modal setup
GPU functions need a payment method on the Modal account (owner, in Modal's web settings).
Run:   cd /home/ubuntu/minichat && .venv/bin/modal run kham/modal_x1d.py --key v2 --seeds 2,3 --tag-prefix x1e_py
       (--limit 8000 for a quick check)
Data goes to a Modal Volume "kham-data" mounted at /mnt/data/kham, the same paths x1d.py uses here. Result JSON and
probability files are copied back to /mnt/data/kham/logs/. GPU: T4 (cheapest); timeout 1 h per seed.
"""
import os, subprocess, time
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")   # the workspace default (2024.10) is refused
from pathlib import Path
import modal

LOCAL = Path("/mnt/data/kham")
FILES = [f"data/pystd/{n}" for n in ("train.bin", "dev.bin", "train_syn.npy", "dev_syn.npy", "train_scope.npy",
                                     "dev_scope.npy")] + [f"logs/x1c_py_s{s}_probs.npz" for s in (1, 2, 3)]
vol = modal.Volume.from_name("kham-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy<2.3", "numba", "torch")
         .add_local_dir(str(Path(__file__).parent), "/root/kham", ignore=["__pycache__", "*.pyc"]))
app = modal.App("kham-x1d", image=image)


@app.function(gpu="T4", volumes={"/mnt/data/kham": vol}, timeout=3600, cpu=4, memory=16384)
def run_seed(key: str, seed: int, tag: str, limit: int = 0):
    t0 = time.time()
    env = dict(os.environ, X1D_LIMIT=str(limit))
    p = subprocess.run(["python", "/root/kham/x1d.py", "--device", "cuda", "--key", key, "--seed", str(seed),
                        "--probs", f"x1c_py_s{seed}", "--tag", tag, "--recall", "50"], env=env, capture_output=True, text=True)
    vol.commit()
    out = (p.stdout + p.stderr)[-6000:]
    return dict(tag=tag, rc=p.returncode, minutes=round((time.time() - t0) / 60, 1), log=out)


@app.local_entrypoint()
def main(key: str = "v2", seeds: str = "1", tag_prefix: str = "x1e_py", limit: int = 0):
    have = {e.path for e in vol.listdir("/", recursive=True)}
    todo = [f for f in FILES if f not in have]
    if todo:
        with vol.batch_upload() as b:
            for f in todo:
                b.put_file(str(LOCAL / f), "/" + f)
        print("uploaded", todo)
    tags = [f"{tag_prefix}_s{s}{'_gpu' if not limit else '_gpu_smoke'}" for s in seeds.split(",")]
    args = [(key, int(s), t, limit) for s, t in zip(seeds.split(","), tags)]
    for r in run_seed.starmap(args):
        print(f"== {r['tag']} rc={r['rc']} {r['minutes']} min\n{r['log'][-2500:]}")
        for name in (f"logs/kham_{r['tag']}.json", f"logs/{r['tag']}_probs.npz"):
            try:
                data = b"".join(vol.read_file(name))
                (LOCAL / name).write_bytes(data)
                print("saved", LOCAL / name)
            except Exception as e:
                print("not found", name, e)
