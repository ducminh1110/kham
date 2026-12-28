#!/bin/bash
# Publish assets/seen_fp.npy (document fingerprints only: 64-bit hashes, no text) as the asset of release "seen-fp"
# on the public repo; wake.yml downloads it. Replaces the previous asset. (git cannot hold files over 100 MB.)
set -e
H="Authorization: Bearer $GH_TOKEN"; R=https://api.github.com/repos/ducminh1110/kham
id=$(curl -s -H "$H" $R/releases/tags/seen-fp | python3 -c "import sys,json;print(json.load(sys.stdin).get('id',''))")
if [ -z "$id" ]; then
  id=$(curl -s -X POST -H "$H" $R/releases -d '{"tag_name":"seen-fp","name":"dedup fingerprints","body":"64-bit document fingerprints used to skip already-read documents across corpora (no text)."}' | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
fi
for a in $(curl -s -H "$H" $R/releases/$id/assets | python3 -c "import sys,json;[print(x['id']) for x in json.load(sys.stdin)]"); do
  curl -s -o /dev/null -X DELETE -H "$H" $R/releases/assets/$a
done
curl -s -o /dev/null -w "upload %{http_code}\n" -X POST -H "$H" -H "Content-Type: application/octet-stream" \
  --data-binary @assets/seen_fp.npy "https://uploads.github.com/repos/ducminh1110/kham/releases/$id/assets?name=seen_fp.npy"
