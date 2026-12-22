#!/bin/bash
# CPU-only sequential selection. Do not start any robot process.
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}"
export PYTHONPATH="$PYTHONPATH:/home/shared/kepler_sim_platform/src" OMP_NUM_THREADS=2
run="$SS/runs/$RUN_ID"
exec 8>"$run/worker.lock"
flock -n 8
check() {
  local tag=$1
  if [[ ! -s "$run/evals/screen/$tag/summary.json" ]]; then
    nice -n 10 "$PY" -u -m k2.simple.validate "$run" "$tag"
  fi
  if [[ ! -s "$run/platform52/$tag/report.json" ]]; then
    nice -n 10 "$PY" -u -m k2.platform_check "$run" "$tag"
  fi
}
check 000000
while true; do
  done_file="$SS/logs/$RUN_ID.final"
  finished=0
  if [[ -s $done_file ]]; then finished=1; fi
  for actor in "$run"/actor-*.pt; do
    [[ -s "$actor" ]] || continue
    tag=${actor##*/actor-}; tag=${tag%.pt}
    [[ -s "$run/resume-$tag.pt" ]] || continue
    check "$tag"
  done
  if ((finished)); then break; fi
  sleep 20
done
test "$(cat "$done_file")" = 0
test ! -e "$run/STOP"
best=$("$PY" -m k2.simple.validate "$run" --split select | tail -1)
[[ $best =~ ^[0-9]+$ ]]
nice -n 10 "$PY" -u -m k2.simple.validate "$run" "$best" --split test
