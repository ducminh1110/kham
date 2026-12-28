"""Watchdog for store_scan.py: restart past any tile that hangs in C code (signals cannot interrupt it)."""
import subprocess, sys, time, os
store, tasks, shard, nsh, out = sys.argv[1:6]
hb = out + ".hb"; start = 0; skipped = []
while True:
    if os.path.exists(hb): os.remove(hb)
    p = subprocess.Popen([sys.executable, "-I", "-W", "ignore", "/mnt/data/kham/sbx/store_scan.py", store, tasks, shard, nsh, out, str(start)],
                         stdout=open(out + ".log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    last, t = None, time.time()
    while p.poll() is None:
        time.sleep(1)
        cur = open(hb).read() if os.path.exists(hb) else None
        if cur != last:
            last, t = cur, time.time()
        elif time.time() - t > 8:
            p.kill(); p.wait(); break
    cur = open(hb).read() if os.path.exists(hb) else None
    if cur == "DONE" or (p.returncode == 0 and cur is None):
        break
    i = int(cur) if cur and cur.isdigit() else start
    skipped.append(i); start = i + 1
    print("skip", i, flush=True)
print("done, skipped", len(skipped), flush=True)
