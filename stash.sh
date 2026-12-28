#!/bin/bash
# Spill a file to the private repo ducminh1110/kham-data as a release asset (<= 2 GB each), then delete it locally.
# Usage: stash.sh TAG FILE...   Needs GH_TOKEN. Used only when /mnt/data runs low (owner, 2026-12-28).
set -e
TAG=$1; shift
API=https://api.github.com/repos/ducminh1110/kham-data
H="Authorization: Bearer $GH_TOKEN"
RID=$(curl -s -H "$H" $API/releases/tags/$TAG | python3 -c "import sys,json;print(json.load(sys.stdin).get('id',''))")
[ -z "$RID" ] && RID=$(curl -s -X POST -H "$H" $API/releases -d "{\"tag_name\":\"$TAG\",\"name\":\"$TAG\"}" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
for f in "$@"; do
  sz=$(stat -c %s "$f")
  if [ "$sz" -gt 2000000000 ]; then split -b 1900M -d "$f" "$f.part"; parts=$(ls "$f".part*); else parts="$f"; fi
  ok=1
  for p in $parts; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -X POST -H "$H" -H "Content-Type: application/octet-stream" --data-binary @"$p" "https://uploads.github.com/repos/ducminh1110/kham-data/releases/$RID/assets?name=$(basename $p)")
    echo "$p $code"; [ "$code" = 201 ] || ok=0
  done
  [ "$parts" != "$f" ] && rm -f "$f".part*
  [ $ok = 1 ] && rm -f "$f" && echo "stashed+deleted $f"
done
