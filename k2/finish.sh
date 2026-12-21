#!/bin/bash
# Run only on CPU after the evaluation queue succeeds.
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}"
run="$SS/runs/$RUN_ID"
test "$(cat "$SS/logs/$RUN_ID.final")" = 0
exec 7>"$run/finish.lock"
flock -n 7
tag=$("$PY" -c 'import json,sys;print("%06d" % json.load(open(sys.argv[1]))["best"]["step"])' "$run/selection.json")
test -s "$run/evals/test/$tag/summary.json"
export PYTHONPATH="$PYTHONPATH:/home/shared/kepler_sim_platform/src" OMP_NUM_THREADS=2
if [[ ! -e "$run/release" ]]; then
  stage="$run/release-partial-$(date +%s)"
  nice -n 10 "$PY" -u -m k2.package "$run" "$tag" "$stage"
  mv -T "$stage" "$run/release"
fi
if [[ ! -e "$run/demo" ]]; then
  stage="$run/demo-partial-$(date +%s)"
  bash k2/video.sh "$run/release" "$stage"
  mv -T "$stage" "$run/demo"
fi
for version in 000000 "$tag"; do
  for profile in platform52 matched52; do
    if [[ -s "$run/$profile/$version/report.json" ]]; then continue; fi
    args=()
    if [[ $profile == matched52 ]]; then args+=(--matched); fi
    nice -n 10 "$PY" -u -m k2.platform_check "$run" "$version" "${args[@]}"
  done
done
if [[ ! -s "$run/comparison/paired.json" ]]; then
  nice -n 10 "$PY" -u -m k2.compare "$run" "$tag"
fi
