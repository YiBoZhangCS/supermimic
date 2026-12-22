#!/bin/bash
# Assemble an offline candidate only after selection. No actuator access.
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}"
run="$SS/runs/$RUN_ID"
log="$SS/logs/$RUN_ID"
exec 9>"$run/simple-export.lock"
flock -n 9
if [[ ${1:-} == --watch ]]; then
  while [[ ! -s "$run/selection.json" ]]; do
    [[ ! -e "$run/STOP" && ! -s "$log.eval-exit" ]] || exit 2
    [[ ! -s "$log.final" || $(cat "$log.final") == 0 ]] || exit 2
    [[ $(date +%s) -lt $(($(cat "$log.deadline")+1800)) ]] || exit 3
    sleep 15
  done
fi
test "$(cat "$log.final")" = 0
test ! -e "$run/STOP"
tag=$("$PY" -c 'import json,sys;print("%06d" % json.load(open(sys.argv[1]))["best"]["step"])' "$run/selection.json")
test -s "$run/resume-$tag.pt"
echo "selected $tag"
if [[ ! -e "$run/release" ]];then
  tmp="$run/pack-partial-$(date +%s)"
  nice -n 10 "$PY" -u -m k2.package "$run" "$tag" "$tmp"
  mv -T "$tmp" "$run/release"
fi
"$PY" - "$run/release/manifest.json" "$tag" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
assert x["step"]==int(sys.argv[2]) and not x["enabled"] and not x["preview"]
PY
if [[ ! -d "$run/demo" ]];then
  tmp="$run/movie-partial-$(date +%s)"
  bash k2/video.sh "$run/release" "$tmp"
  mv -T "$tmp" "$run/demo"
fi
