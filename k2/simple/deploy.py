"""Stage one immutable SIMPLE checkpoint on Kepler and test CPU inference only.

Run this on the developer machine. No sudo, robot control calls, bus attachment,
service changes, or automatic activation. No secret material leaves the host.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

RUN = "k2-simple-1222-g6"
TRAIN = "c33c47482ec24cb4eefc013d5d20a3f59390624c"
BUILD = "51c15311bfb7ae97c66f4e91adb504026d0dee7e"
EVAL = "a48ec797b428b390702efa52461c3d09a821baf8"
ROOT = Path(__file__).resolve().parents[2]
BASE = "/data3/zhangyibo/supersonic/runs/" + RUN
CODE = [
  "replay.py",
  "abi.cpp",
  "bridge.py",
  "online.py",
  "observe.cpp",
  "shadow.py",
  "build.sh",
]
FILES = CODE + [
  "manifest.json",
  "server-check.json",
  "config.json",
  "motion.onnx",
  "hold.npz",
  "arm_probe.npz",
  "reach.npz",
  "turn.npz",
]


def remote(host, command, data=None, timeout=300):
  return subprocess.run(
    [
      "ssh",
      "-T",
      "-o",
      "BatchMode=yes",
      "-o",
      "StrictHostKeyChecking=yes",
      "-o",
      "UpdateHostKeys=no",
      "-o",
      "ConnectTimeout=10",
      host,
      "bash -c " + shlex.quote("set -euo pipefail; umask 077; " + command),
    ],
    input=data,
    stdout=subprocess.PIPE,
    check=True,
    timeout=timeout,
  ).stdout


def checkpoint(value):
  if value == "auto":
    return value
  found = re.fullmatch(r"(?:(?:actor|resume)-)?(\d{1,6})(?:\.pt)?", value)
  if not found or int(found[1]) < 1:
    raise ValueError("Use auto, 5000, actor-005000.pt or resume-005000.pt")
  return f"{int(found[1]):06d}"


def resolve(value):
  query = f"""
cd {BASE}
python3 - {value} <<'CHECK'
import json,sys
from pathlib import Path
step=sys.argv[1]
if step=="auto":
  if not Path("selection.json").is_file():
    sys.exit("选模尚未完成。可等待 selection.json，或明确指定已评估的步数。")
  step="%06d"%json.load(open("selection.json"))["best"]["step"]
if not step.isdecimal() or len(step)!=6:sys.exit("invalid selection")
for file in [f"actor-{{step}}.pt",f"resume-{{step}}.pt",f"obs-{{step}}.pt",f"evals/screen/{{step}}/summary.json",f"platform52/{{step}}/report.json"]:
  if not Path(file).is_file():sys.exit("等待检查点或仿真评估完成，缺少 "+file)
record=json.load(open(f"evals/screen/{{step}}/summary.json"))
if record["source"]!="{TRAIN}" or record["evaluator"]!="{EVAL}":sys.exit("Run version mismatch")
print(step,record["actor"],record["onnx"])
CHECK
"""
  tag, actor, onnx = remote("server-zhe", query).decode().split()
  if not re.fullmatch(r"[0-9]{6}", tag) or not re.fullmatch(
    r"[\da-f]{128}", actor + onnx
  ):
    raise ValueError("bad checkpoint receipt")
  return tag, actor, onnx


def fetch(tag):
  command = f"""
cd ~/research/runtime/supermimic-{BUILD[:7]}
test "$(git rev-parse HEAD)" = {BUILD}
test -z "$(git status --porcelain)"
source k2/env.sh
run={BASE}
dest="$run/onboard-{BUILD[:7]}-{tag}"
exec 7>"$dest.lock"
flock -n 7
if [[ ! -e "$dest" ]];then
  staging=$(mktemp -d "$run/.stage-{tag}.XXXXXX")
  nice -n 12 "$PY" -u -m k2.package "$run" {tag} "$staging/bundle" >"$staging/build.log" 2>&1 || {{ tail -12 "$staging/build.log" >&2; exit 1; }}
  mv -T "$staging/bundle" "$dest"
fi
tar -C "$dest" -cf - {" ".join(FILES)}
"""
  return remote("server-zhe", command, timeout=480)


def checked_payload(data, tag, actor, onnx):
  with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
    entries = tar.getmembers()
    if sorted(x.name for x in entries) != sorted(FILES) or not all(
      x.isfile() and x.size < 60_000_000 for x in entries
    ):
      raise ValueError("unexpected bundle entries")
    payload = {i.name: tar.extractfile(i).read() for i in entries}
  for f in CODE:
    path = ROOT / "k2" / ("simple" if f != "replay.py" else "") / f
    if path.read_bytes() != payload[f]:
      raise ValueError("deployment code mismatch " + f)
  hashes = {f: hashlib.sha256(v).hexdigest() for f, v in payload.items()}
  m = json.loads(payload["manifest.json"])
  if (
    m["enabled"] is not False
    or m["mode"] != "offline"
    or m["preview"]
    or m["step"] != int(tag)
  ):
    raise ValueError("not a full offline candidate")
  if (
    m["actor"] != actor
    or m["train_sha"] != TRAIN
    or m["build_sha"] != BUILD
    or hashes["motion.onnx"] != onnx
  ):
    raise ValueError("wrong policy")
  if m["sha256"] != {
    k: v for k, v in hashes.items() if k not in ("server-check.json", "manifest.json")
  }:
    raise ValueError("checksum mismatch")
  return hashes


def stage(data, tag, hashes):
  folder = f"step-{tag}-{hashes['motion.onnx'][:10]}"
  checks = "".join(f"{h}  {name}\n" for name, h in hashes.items())
  command = f"""
cd /home/kepler/zyb
test "$(realpath .)" = /home/kepler/zyb
mkdir -p simple-1222
cd simple-1222
test "$(realpath .)" = /home/kepler/zyb/simple-1222
exec 9>.deploy.lock
flock -n 9
dst=$PWD/{folder}
tmp=$(mktemp -d "$PWD/.deploy-XXXXXX")
export HOME="$tmp" TMPDIR="$tmp" XDG_CACHE_HOME="$tmp/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
cat > "$tmp/sha256.txt" <<'SHA'
{checks}SHA
p=/home/kepler/miniconda3/envs/supersonic/bin/python
test -x "$p"
if [[ -e "$dst" || -L "$dst" ]];then
  cat >/dev/null
  test -d "$dst" && test ! -L "$dst"
  cd "$dst"
  sha256sum --quiet -c "$tmp/sha256.txt"
  sha256sum --quiet -c native.sha256
else
  mkdir "$tmp/bundle"
  cd "$tmp/bundle"
  tar --no-same-owner -xf -
  sha256sum --quiet -c "$tmp/sha256.txt"
  nice -n 19 bash build.sh
fi
nice -n 19 "$p" -I -B replay.py . | tee "$tmp/replay.log"
nice -n 19 "$p" -B online.py | tee "$tmp/loop.log"
nice -n 19 "$p" -B shadow.py --case hold >"$tmp/shadow.jsonl"
"$p" -I -B - "$tmp" <<'CHECK'
import sys,json,pathlib
t=pathlib.Path(sys.argv[1])
d=json.load(open("manifest.json"))
r=json.loads((t/"replay.log").read_text().splitlines()[-1])
o=json.load(open(t/"loop.log"))
assert r["step"]==d["step"]=={int(tag)}
assert r["enabled"] is False and o["enabled"] is False and o["fault_injection"]==5
assert len((t/"shadow.jsonl").read_text().splitlines())==d["cases"]["hold"]["frames"]
assert sum(v["frames"] for v in o["case_stats"].values())==r["frames"]
print("20 ms deadline misses",sum(v["late"] for v in o["case_stats"].values()))
CHECK
if [[ $PWD != "$dst" ]];then mv -T "$tmp/bundle" "$dst"; fi
echo "Kepler offline bundle $dst"
echo "Logs $tmp"
"""
  print(remote("kepler", command, data, timeout=300).decode(), end="")
  return folder


def shadow(folder, case):
  # Never start or stop daemons here. Only use existing telemetry, read-only.
  if folder == "graded-030000-32d08fa8c17a":
    if case not in ("lift", "dance", "jog"):
      raise ValueError("invalid graded reference")
    integrity = "sha256sum --quiet -c sources.sha256"
    entry = f"""-c 'from pathlib import Path; import shadow; shadow.run(Path.cwd(), "{case}", True)'"""
  elif not re.fullmatch(r"step-[0-9]{6}-[a-f0-9]{10}", folder) or case not in (
    "hold",
    "arm_probe",
    "reach",
    "turn",
  ):
    raise ValueError("invalid release")
  else:
    integrity = ":"
    entry = f"shadow.py --case {case} --local-read-only"
  command = f"""
cd /home/kepler/zyb/simple-1222/{folder}
test "$(realpath .)" = "$PWD"
{integrity}
sha256sum --quiet -c native.sha256
if pgrep -x 'upper_body_tcp_|full_body_tcp_s' >/dev/null || ! pgrep -x control_node >/dev/null; then
  echo '控制服务不匹配，未读取共享内存。请现场确认 SIMPLE 状态和唯一主站。' >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
out=$(mktemp -d ../.observe-XXXXXX)
out=$(realpath "$out")
export HOME=$out TMPDIR=$out XDG_CACHE_HOME=$out/cache
echo "Read-only shadow log $out/{case}.jsonl" >&2
nice -n 15 /home/kepler/miniconda3/envs/supersonic/bin/python -B {entry} >"$out/{case}.jsonl"
head -1 "$out/{case}.jsonl"
tail -1 "$out/{case}.jsonl"
"""
  print(remote("kepler", command, timeout=90).decode(), end="")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ckpt", default=os.getenv("CKPT", "auto"))
  parser.add_argument(
    "--shadow",
    choices=["hold", "arm_probe", "reach", "turn"],
    help="explicit operator-only read-only check; requires existing SIMPLE state and IMU producers",
  )
  args = parser.parse_args()
  tag, actor, onnx = resolve(checkpoint(args.ckpt))
  print("已选择", RUN, tag, "\nONNX SHA256", onnx, flush=True)
  data = fetch(tag)
  folder = stage(data, tag, checked_payload(data, tag, actor, onnx))
  if args.shadow:
    shadow(folder, args.shadow)


if __name__ == "__main__":
  try:
    main()
  except (
    subprocess.CalledProcessError,
    subprocess.TimeoutExpired,
    ValueError,
  ) as error:
    print(f"部署检查未完成，未发送电机命令。{type(error).__name__}", file=sys.stderr)
    if isinstance(error, ValueError):
      print(str(error), file=sys.stderr)
    sys.exit(2)
