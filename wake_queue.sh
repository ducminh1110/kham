#!/bin/bash
# Runs the owner's corpora through wake.yml one after another (20 runners each), waiting for the previous run.
H="Authorization: Bearer $GH_TOKEN"; API=https://api.github.com/repos/ducminh1110/kham/actions/workflows/wake.yml
Q=(
 "PleIAs/English-PD||englishpd|300||"
 "monology/pile-uncopyrighted|train|pile|300||"
 "HuggingFaceFW/fineweb-edu|sample/350BT|fwedu350|330||"
 "PleIAs/common_corpus|common_corpus_1|cc1|300|language|English"
 "PleIAs/common_corpus|common_corpus_2|cc2|300|language|English"
)
for item in "${Q[@]}"; do
  IFS='|' read ds folder tag mins lc lv <<< "$item"
  while true; do   # wait while any wake run is active
    act=$(curl -s -H "$H" "$API/runs?per_page=5" | python3 -c "import sys,json;print(sum(r['status']!='completed' for r in json.load(sys.stdin)['workflow_runs']))")
    [ "$act" = 0 ] && break; sleep 600
  done
  curl -s -o /dev/null -w "$(date -u +%FT%H:%M) dispatch $tag %{http_code}\n" -X POST -H "$H" "$API/dispatches" \
    -d "{\"ref\":\"main\",\"inputs\":{\"dataset\":\"$ds\",\"folder\":\"$folder\",\"jobs\":\"20\",\"minutes\":\"$mins\",\"tag\":\"$tag\",\"lang_col\":\"$lc\",\"lang_val\":\"$lv\"}}"
  sleep 300
done
echo "queue done $(date -u)"
