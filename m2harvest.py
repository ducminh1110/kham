"""Harvest permissively licensed Python repositories from GitHub for the tile store (D-013).

Search: GitHub search API, language:python, one licence at a time (MIT, Apache-2.0, BSD-2/3-Clause, ISC, Unlicense),
star bands to get past the 1,000-result cap. Each repository is shallow-cloned, its licence is checked again from
the API, everything but .py/.md/.ipynb files under 300 KB is deleted, and a line goes to the manifest
(owner/repo, licence SPDX id, commit, stars, bytes kept). Repositories larger than --max_mb are skipped.
Nothing is executed. Runs from this machine with the owner's token (env GH_TOKEN); the token is never printed.

  python m2harvest.py --want 500
"""
import argparse, json, os, shutil, subprocess, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--want", type=int, default=500)
ap.add_argument("--max_mb", type=int, default=60)
ap.add_argument("--root", default="/mnt/data/kham/corpus_gh")
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
ROOT = Path(args.root); ROOT.mkdir(parents=True, exist_ok=True)
MAN = ROOT / "manifest.jsonl"
LICENSES = ["mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense"]
BANDS = ["stars:>5000", "stars:2000..5000", "stars:1000..1999", "stars:500..999", "stars:300..499", "stars:200..299",
         "stars:120..199", "stars:80..119", "stars:50..79"]
OK_SPDX = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC", "Unlicense"}
KEEP = {".py", ".md", ".ipynb"}
TOKEN = os.environ["GH_TOKEN"]


def api(url):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
                                               "User-Agent": "kham-research"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                time.sleep(30 * (attempt + 1)); continue
            raise
    raise RuntimeError("rate limited")


def candidates():
    seen = set()
    for band in BANDS:
        for lic in LICENSES:
            for page in range(1, 11):
                q = f"language:python license:{lic} {band} size:<{args.max_mb * 1024} fork:false archived:false"
                url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
                    dict(q=q, sort="stars", order="desc", per_page=100, page=page))
                res = api(url); time.sleep(2.2)            # search API: 30 requests per minute
                items = res.get("items", [])
                for it in items:
                    if it["full_name"] not in seen and (it.get("license") or {}).get("spdx_id", "") in OK_SPDX:
                        seen.add(it["full_name"]); yield it
                if len(items) < 100:
                    break


def fetch(it):
    name = it["full_name"]; d = ROOT / name.replace("/", "__")
    if d.exists():
        return None
    try:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--single-branch", f"https://github.com/{name}.git", str(d)],
                       check=True, timeout=600, stdin=subprocess.DEVNULL, capture_output=True,
                       env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
        commit = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        shutil.rmtree(d, ignore_errors=True); return None
    shutil.rmtree(d / ".git", ignore_errors=True)
    kept = 0
    for p in sorted(d.rglob("*"), reverse=True):
        if p.is_symlink():
            p.unlink(); continue
        if p.is_file():
            if p.suffix not in KEEP or p.stat().st_size > 300_000:
                p.unlink()
            else:
                kept += p.stat().st_size
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    lic = it["license"]["spdx_id"]
    return dict(repo=name, license=lic, commit=commit, stars=it["stargazers_count"], bytes=kept, dir=d.name)


def main():
    done = {json.loads(l)["repo"] for l in open(MAN)} if MAN.exists() else set()
    n = len(done); t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex, open(MAN, "a") as man:
        batch = []
        for it in candidates():
            if it["full_name"] in done:
                continue
            batch.append(it)
            if len(batch) >= args.workers * 4:
                for r in ex.map(fetch, batch):
                    if r and r["bytes"]:
                        man.write(json.dumps(r) + "\n"); man.flush(); n += 1
                batch = []
                print(json.dumps(dict(repos=n, minutes=round((time.time() - t0) / 60, 1))), flush=True)
                if n >= args.want:
                    break
    print(json.dumps(dict(repos=n, done=True)))


if __name__ == "__main__":
    main()
