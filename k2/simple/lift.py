"""Interactive left arm trial. The second W latches out subsequent SDK tasks."""

import argparse
import hashlib
import json
import os
import select
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

from k2.simple.lift_limits import require
from k2.simple.lift_policy import Actor

FILES = ("arm_trial.py", "lift_board.py", "lift_board.sh", "lift_limits.py")


def version():
  return hashlib.sha256(
    b"".join(Path(__file__).with_name(f).read_bytes() for f in FILES)
  ).hexdigest()[:12]


class Keys:
  def __init__(self, fd):
    self.fd = fd
    self.stopped = False

  def read(self, timeout):
    if not select.select([self.fd], [], [], timeout)[0]:
      return None
    return os.read(self.fd, 128)

  def start(self):
    print(
      "吊挂、清场、空手、独立急停值守。W 开始，再按 W 停止后续段。当前段不可撤销。",
      flush=True,
    )
    termios.tcflush(self.fd, termios.TCIFLUSH)
    if self.read(50) not in (b"w", b"W"):
      self.stopped = True

  def poll(self):
    # Any new key, repeated W, EOF or terminal loss inhibits further grants.
    if not self.stopped and self.read(0) is not None:
      self.stopped = True
    return self.stopped


def session(proc, actor, direction, keys):
  pending = b""
  armed = False
  step = 0
  proposed = False
  deadline = time.monotonic() + 30
  while True:
    if time.monotonic() > deadline:
      raise TimeoutError(
        "board timeout; check actual state before any further operation"
      )
    if keys and armed and keys.poll():
      return False
    if not select.select([proc.stdout], [], [], 0.025)[0]:
      continue
    chunk = os.read(proc.stdout.fileno(), 32768)
    if not chunk:
      require(not pending, "truncated response")
      return True
    pending += chunk
    while b"\n" in pending:
      line, pending = pending.split(b"\n", 1)
      if not line.startswith(b"@"):
        print(line.decode(errors="replace"), flush=True)
        continue
      msg = json.loads(line[1:])
      kind = msg["kind"]
      reply = {"token": msg["token"]}
      if kind == "ready":
        require(
          keys and not armed and direction == msg["direction"],
          "invalid operator request",
        )
        keys.start()
        armed = True
        reply["start"] = True
      elif kind == "pose":
        require(
          not proposed
          and (armed or not keys)
          and msg["direction"] == direction
          and msg["names"] == actor.names,
          "bad observation",
        )
        angles = actor.predict(msg["history"], msg["last"], direction)
        require(angles is not None, "already reached")
        reply["goal"] = angles.tolist()
        proposed = True
        print(
          "ONNX next shoulder/elbow °",
          np.round(np.degrees(angles), 3).tolist(),
          flush=True,
        )
      elif kind == "grant":
        require(keys and armed and proposed and msg["segment"] == step, "no permission")
        reply["permit"] = True
        proposed = False
        step += 1
      else:
        raise RuntimeError("unexpected message")
      if keys and keys.poll():
        return False
      proc.stdin.write((json.dumps(reply, allow_nan=False) + "\n").encode())
      proc.stdin.flush()
      deadline = time.monotonic() + 30


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument(
    "direction", choices=("lift", "lower", "lift-check", "lower-check", "rehearse")
  )
  opt = p.parse_args().direction
  live = opt not in ("lift-check", "lower-check")
  direction = "lower" if opt in ("lower", "lower-check") else "lift"
  actor = Actor()
  cmd = f"cd /home/kepler/zyb/simple-1222/lift-{version()} && exec bash lift_board.sh {direction}"
  if live:
    require(sys.stdin.isatty() and sys.stdout.isatty(), "interactive terminal required")
    cmd += " --operator"
  keys = Keys(sys.stdin.fileno()) if live else None
  proc = subprocess.Popen(
    [sys.executable, "-B", "-m", "k2.simple.lift_rehearsal"]
    if opt == "rehearse"
    else [
      "ssh",
      "-T",
      "-o",
      "BatchMode=yes",
      "-o",
      "StrictHostKeyChecking=yes",
      "-o",
      "UpdateHostKeys=no",
      "-o",
      "ConnectTimeout=6",
      "-o",
      "ServerAliveInterval=3",
      "-o",
      "ServerAliveCountMax=2",
      "kepler-orin",
      cmd,
    ],
    start_new_session=True,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    bufsize=0,
  )
  normal = False
  saved = None
  try:
    if keys:
      saved = termios.tcgetattr(keys.fd)
      tty.setcbreak(keys.fd)
    normal = session(proc, actor, direction, keys)
  finally:
    proc.stdin.close()
    proc.stdin = None
    if saved is not None:
      termios.tcsetattr(keys.fd, termios.TCSANOW, saved)
    if not normal:
      print("已停止授权新段。已提交段可能继续，请保持现场保护，等待反馈。", flush=True)
    try:
      remaining, _ = proc.communicate(timeout=28)
    except subprocess.TimeoutExpired:
      raise SystemExit("未确认结束。禁止重发，请检查机器人。") from None
    for line in remaining.splitlines():
      if not line.startswith(b"@"):
        print(line.decode(errors="replace"))
    require(proc.returncode == 0, "未确认正常退出，请核查实际状态，勿重发")


if __name__ == "__main__":
  main()
