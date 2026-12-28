"""Merge tile stores: base store + new store (built from extra corpora only), dedup by tile code, recompute IDF
exactly as m2retr.py does. Usage: store_merge.py BASE.json.gz NEW.json.gz OUT.json.gz"""
import collections, gzip, json, math, sys
base = json.load(gzip.open(sys.argv[1], "rt")); new = json.load(gzip.open(sys.argv[2], "rt"))
seen = {t["c"] for t in base["tiles"]}; tiles = list(base["tiles"]); add = 0
for t in new["tiles"]:
    if t["c"] not in seen:
        seen.add(t["c"]); tiles.append(t); add += 1
df = collections.Counter(w for t in tiles for w in t["k"])
out = dict(n=len(tiles), idf={w: round(math.log(len(tiles) / c), 3) for w, c in df.items()}, tiles=tiles)
with gzip.open(sys.argv[3], "wt") as g:
    json.dump(out, g)
print(json.dumps({"base": len(base["tiles"]), "new_store": len(new["tiles"]), "added": add, "total": len(tiles)}))
