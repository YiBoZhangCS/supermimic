"""Read-only SIMPLE health stream shared with the position monitor."""

import contextlib
import os
import select
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, message):
  if not condition:
    raise RuntimeError(message)


@contextlib.contextmanager
def monitor():
  reader, writer = os.pipe()
  try:
    proc = subprocess.Popen(
      ["/usr/bin/taskset", "-c", "0", "/bin/bash", str(ROOT / "rollout_monitor.sh")],
      pass_fds=(writer,),
      env={**os.environ, "K2_MONITOR_FD": str(writer)},
      stdin=subprocess.PIPE,
    )
  finally:
    os.close(writer)
  try:
    current = 0

    def recent():
      nonlocal current
      check(proc.poll() is None, "ROS monitor exited")
      while select.select([reader], [], [], 0)[0]:
        buf = os.read(reader, 8192)
        check(buf and len(buf) % 8 == 0, "monitor disconnected")
        current = struct.unpack("<q", buf[-8:])[0]
      check(
        0 <= time.monotonic_ns() - current < 50_000_000,
        "stale SIMPLE heartbeat or fault telemetry",
      )
      return current

    check(select.select([reader], [], [], 9)[0], "monitor startup timeout")
    recent()
    yield recent
  finally:
    proc.stdin.close()
    try:
      code = proc.wait(timeout=3)
      check(code == 0, "monitor reported a fault")
    finally:
      os.close(reader)
