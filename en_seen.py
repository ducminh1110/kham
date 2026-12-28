"""Cross-corpus dedup list: add document fingerprints from count files (local paths or a wake run's artifacts)
to assets/seen_fp.npy, so the next corpus skips documents already read. Usage:
  en_seen.py local FILE.npz...     |   en_seen.py run RUN_ID   (needs GH_TOKEN; also keeps the counts)"""
import io, json, os, sys, urllib.error, urllib.request, zipfile
import numpy as np

SEEN = "/home/ubuntu/minichat/kham/assets/seen_fp.npy"
CNT = "/mnt/data/kham/en/counts"


def add(fps):
    old = np.load(SEEN) if os.path.exists(SEEN) else np.zeros(0, np.uint64)
    new = np.unique(np.concatenate([old] + fps).astype(np.uint64))
    np.save(SEEN, new); print(json.dumps({"seen_before": len(old), "seen_after": len(new)}))


if sys.argv[1] == "local":
    add([np.load(f)["fps"] for f in sys.argv[2:] if "fps" in np.load(f).files])
else:
    rid = sys.argv[2]; H = {"Authorization": "Bearer " + os.environ["GH_TOKEN"]}
    api = "https://api.github.com/repos/ducminh1110/kham/actions/runs/%s/artifacts?per_page=100" % rid
    arts = json.load(urllib.request.urlopen(urllib.request.Request(api, headers=H)))["artifacts"]
    fps = []
    for a in arts:
        class NoRedir(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            urllib.request.build_opener(NoRedir).open(urllib.request.Request(a["archive_download_url"], headers=H))
            raise RuntimeError("expected a redirect")
        except urllib.error.HTTPError as e:
            loc = e.headers["Location"]            # signed blob URL: fetch it without the GitHub token
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(loc, timeout=600).read()))
        for n in z.namelist():
            p = os.path.join(CNT, a["name"] + "_" + os.path.basename(n))
            open(p, "wb").write(z.read(n))
            f = np.load(p)
            if "fps" in f.files:
                fps.append(f["fps"])
    print(len(arts), "artifacts")
    add(fps)
