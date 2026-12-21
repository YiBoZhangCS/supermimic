#!/bin/bash
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}" "${GPU_UUID:?}" "${DEADLINE:?}"
[[ $RUN_ID =~ ^k2-sm-[a-z0-9-]+$ && $(git rev-parse --abbrev-ref HEAD) == HEAD && -z $(git status --porcelain) ]]
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$GPU_UUID" ]]
[[ $(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits) -gt 55000 ]]
[[ $(df -Pk "$SS" | awk 'END{print $4}') -gt 60000000 ]]
exec 9>"$SS/logs/$RUN_ID.lock"
flock -n 9
run="$SS/runs/$RUN_ID"
log="$SS/logs/$RUN_ID-$(date +%s%N)"
[[ $DEADLINE =~ ^[0-9]+$ && $((DEADLINE-$(date +%s))) -le 28800 && $((DEADLINE-$(date +%s))) -gt 120 ]]
if [[ ${1:-} == --resume ]]; then
  test -s "$run/resume.pt"
  test "$(cat "$SS/logs/$RUN_ID.deadline")" = "$DEADLINE"
else
  test ! -e "$run"
  (set -C; echo "$DEADLINE" > "$SS/logs/$RUN_ID.deadline")
fi
export CUDA_VISIBLE_DEVICES="$GPU_UUID" MUJOCO_GL=egl
{
  date -Is; git rev-parse HEAD; echo "$PWD $RUN_ID $GPU_UUID $DEADLINE $*"
  nvidia-smi -i 5
  "$PY" -c 'import supermimic,supersonic,sys,mjlab; print(sys.executable,supermimic.__file__,supersonic.__file__,mjlab.__file__); assert "/src/supermimic/" in supermimic.__file__'
} > "$log.meta"
nvidia-smi -i 5 --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 30 >"$log.gpu.csv" 9>&- &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
parent="$SS/archives/k2-nominal-02-230000/resume.pt"
if [[ -n ${STAGE_B_RUN:-} ]]; then
  [[ $STAGE_B_RUN =~ ^k2-sm-[a-z0-9-]+$ ]]
  prior="$SS/runs/$STAGE_B_RUN"
  test "$(cat "$SS/logs/$STAGE_B_RUN.final")" = 0
  test "$(cat "$SS/logs/$STAGE_B_RUN.deadline")" = "$DEADLINE"
  step=$("$PY" -c 'import json,sys;print(json.loads(open(sys.argv[1]).read().splitlines()[-1])["step"])' "$prior/metrics.jsonl")
  parent=$(printf "%s/resume-%06d.pt" "$prior" "$step")
  hash=$(sha256sum "$parent" | cut -d' ' -f1)
  set -- "$@" --pitch "$SS/pitch-1222" --transfer-step "$step" --transfer-sha "$hash"
fi
timeout -k 20s "$((DEADLINE-$(date +%s)-25))s" "$PY" -u -m k2.train "$SS/pack02" "$K2_XML" \
 "$parent" "$run" --deadline "$DEADLINE" "$@" > "$log.train" 2>&1 &
job=$!
echo "$job" > "$log.pid"
rc=0
wait "$job" || rc=$?
date -Is >>"$log.meta"
echo "$rc" >"$log.exit"
exit "$rc"
