"""On-board transport self-test with the motor backend compiled out."""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from physical import Gate, PositionPolicy, cycle, monitor

os.sched_setaffinity(0, {1})
os.environ["K2_POSITION_PARALLEL"] = "1"
root = Path(__file__).resolve().parent
for name in ("bend", "alternate"):
  policy = PositionPolicy(root.parent / "compact-030000-e9b95924f4bf", name)
  with monitor() as health:
    time.sleep(0.5)
    health()
    p = subprocess.Popen(
      [str(root / "position_fixture")],
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      bufsize=0,
    )
    log = []
    try:
      result = cycle(policy, Gate(p), health, threading.Event(), log)
      p.stdin.write(b"X")
      if p.wait(timeout=2) != 0:
        raise RuntimeError("fixture failure")
      result["case"] = name
      result["peak_ms"] = max(f["elapsed_ms"] for f in log)
      print(json.dumps(result), flush=True)
    finally:
      if log:
        print(
          "cycles",
          len(log),
          "last_ms",
          round(log[-1]["elapsed_ms"], 3),
          "max_ms",
          round(max(r["elapsed_ms"] for r in log), 3),
        )
      p.stdin.close()
      p.stdout.close()
      p.wait(timeout=2)
