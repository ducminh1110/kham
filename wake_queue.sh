#!/bin/bash
# Owner's corpora through wake.yml, one run at a time (20 runners). Before each dispatch the previous run's
# document fingerprints are added to assets/seen_fp.npy and pushed, so no document is counted twice.
cd /home/ubuntu/minichat/kham
H="Authorization: Bearer $GH_TOKEN"; API=https://api.github.com/repos/ducminh1110/kham/actions/workflows/wake.yml
PY=/home/ubuntu/minichat/.venv/bin/python
Q=(
 "PleIAs/English-PD||englishpd|300|||"
 "monology/pile-uncopyrighted|train|pile|300|||pile_set_name:Wikipedia (en),Gutenberg (PG-19),Pile-CC,Github,DM Mathematics"
 "PleIAs/common_corpus|common_corpus_1|cc1|300|language|English|"
 "PleIAs/common_corpus|common_corpus_2|cc2|300|language|English|"
)
wait_idle() { while true; do
  act=$(curl -s -H "$H" "$API/runs?per_page=5" | python3 -c "import sys,json;print(sum(r['status']!='completed' for r in json.load(sys.stdin)['workflow_runs']))")
  [ "$act" = 0 ] && return; sleep 600; done; }
for item in "${Q[@]}"; do
  IFS='|' read ds folder tag mins lc lv sm <<< "$item"
  wait_idle
  while pgrep -f local_wake.sh >/dev/null; do sleep 300; done        # local Gutenberg/Wiki fps first
  last=$(curl -s -H "$H" "$API/runs?per_page=1" | python3 -c "import sys,json;print(json.load(sys.stdin)['workflow_runs'][0]['id'])")
  grep -q "^$last$" /mnt/data/kham/en/merged_runs.txt 2>/dev/null || { $PY -I en_seen.py run $last && echo $last >> /mnt/data/kham/en/merged_runs.txt; }
  $PY -I en_seen.py local /mnt/data/kham/en/counts/wiki_*.npz /mnt/data/kham/en/counts/gutenberg_*.npz 2>/dev/null
  git add assets/seen_fp.npy && git commit -qm "seen_fp: dedup list before $tag" -q
  B=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 -w0); git -c http.extraHeader="Authorization: Basic $B" push -q https://github.com/ducminh1110/kham.git master:main
  sleep 30
  curl -s -o /dev/null -w "$(date -u +%FT%H:%M) dispatch $tag %{http_code}\n" -X POST -H "$H" "$API/dispatches" \
    -d "{\"ref\":\"main\",\"inputs\":{\"dataset\":\"$ds\",\"folder\":\"$folder\",\"jobs\":\"20\",\"minutes\":\"$mins\",\"tag\":\"$tag\",\"lang_col\":\"$lc\",\"lang_val\":\"$lv\",\"skip_meta\":\"$sm\"}}"
  sleep 300
done
echo "queue done $(date -u)"
