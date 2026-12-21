#!/bin/bash
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}"
run="$SS/runs/$RUN_ID"
test -r "$run/config.json"
exec 8>"$run/worker.lock"
flock -n 8
evaluate() { nice -n 10 "$PY" -u -m k2.evaluate "$run" --split "$1" --step "$2"; }
evaluate screen 0
evaluate test 0
while true; do
  done_file="$SS/logs/$RUN_ID.final"
  finished=0
  if [[ -s $done_file ]]; then finished=1; fi
  for actor in "$run"/actor-*.pt; do
    [[ -s "$actor" ]] || continue
    tag=${actor##*/actor-}; tag=${tag%.pt}
    step=$((10#$tag))
    if ((step >= 500)) && [[ ! -e $run/evals/screen/$tag/summary.json ]]; then
      evaluate screen "$step"
    fi
  done
  if ((finished)); then break; fi
  sleep 30
done
test "$(cat "$done_file")" = 0
best=$("$PY" -m k2.evaluate "$run" --split select | tail -1)
[[ $best =~ ^[0-9]+$ ]]
evaluate test "$best"
