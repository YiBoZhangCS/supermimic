#!/bin/bash
# Start a new run, or resume the complete state into a NEW run directory.
set -euo pipefail
umask 077
source k2/env.sh
: "${RUN_ID:?}" "${GPU_UUID:?}" "${DEADLINE:?}" "${PITCH:?}"
[[ $RUN_ID =~ ^k2-simple-[a-z0-9-]+$ && $DEADLINE =~ ^[0-9]+$ ]]
[[ $(git rev-parse --abbrev-ref HEAD) == HEAD && -z $(git status --porcelain) ]]
[[ $(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader) == "$GPU_UUID" ]]
[[ $(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits) -gt 51000 ]]
[[ $(df -Pk "$SS" | awk 'END{print $4}') -gt 55000000 ]]
[[ $((DEADLINE-$(date +%s))) -le 10800 && $((DEADLINE-$(date +%s))) -gt 150 ]]
PACK="$SS/pack02"
test -s "$PITCH/receipt.json"
exec 9>"$SS/logs/$RUN_ID.lock"; flock -n 9
run="$SS/runs/$RUN_ID"
log="$SS/logs/$RUN_ID"
test ! -e "$run"
(set -C; echo "$DEADLINE" > "$log.deadline")
export CUDA_VISIBLE_DEVICES="$GPU_UUID" MUJOCO_GL=egl
{
  date -Is; git rev-parse HEAD; echo "$PWD $RUN_ID $GPU_UUID $DEADLINE $PACK $*"
  nvidia-smi -i 6
  "$PY" -c 'import supermimic,supersonic,sys,mjlab; print(sys.executable,supermimic.__file__,supersonic.__file__,mjlab.__file__); assert "/src/supermimic/" in supermimic.__file__'
} > "$log.meta"
nvidia-smi -i 6 --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 20 >"$log.gpu.csv" 9>&- &
monitor=$!
cleanup() {
  rc=$?
  kill "$monitor" 2>/dev/null || true
  date -Is >>"$log.meta"
  echo "$rc" >"$log.final"
}
trap cleanup EXIT
train() {
  local remaining=$((DEADLINE-$(date +%s)-25))
  ((remaining>75))
  timeout -k 20s "${remaining}s" "$PY" -u -m k2.train "$PACK" "$K2_XML" "$SS/runs/k2-sm-1221-b/actor-004396.pt" "$run" --pitch "$PITCH" \
    --simple --seed 1222 --deadline "$DEADLINE" "$@" >>"$log.train" 2>&1 &
  job=$!
  echo "$job" >>"$log.pid"
  wait "$job"
}
if [[ $# == 0 ]]; then
  train --until 500
  test -s "$run/parameter-delta-350.json"
  if [[ ! -f $run/STOP ]]; then train --resume --from-step 500; fi
else
  [[ $# == 2 && $1 =~ ^k2-simple-[a-z0-9-]+$ && $2 =~ ^[0-9]+$ ]]
  prior="$SS/runs/$1"
  tag=$(printf '%06d' "$2")
  test -s "$prior/resume-$tag.pt"
  mkdir "$run"
  ln "$prior/resume-$tag.pt" "$run/resume.pt"
  cp "$prior/plant.json" "$prior/obs-$tag.pt" "$prior/config.json" "$run/"
  "$PY" - "$prior" "$run" "$2" <<'PY'
from pathlib import Path
import sys,json
a,b=map(Path,sys.argv[1:3])
step=int(sys.argv[3])
with (b/"metrics.jsonl").open("x") as out:
  for line in (a/"metrics.jsonl").read_text().splitlines():
    if json.loads(line)["step"]<=step: out.write(line+"\n")
(b/"continued-from.json").write_text(json.dumps(dict(run=str(a),step=step)))
PY
  train --resume --from-step "$2"
fi
