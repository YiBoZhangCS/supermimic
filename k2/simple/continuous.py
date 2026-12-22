"""50 Hz, terminal interruptible. Simulation or read-only shadow only."""

import argparse
import contextlib
import json
import os
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

CASES = ("bend", "alternate")
BUNDLE = "e9b95924f4bf5c88d2c4def8b518c43b41744c4aa14c2fdb121b6a81d25099fc"


@contextlib.contextmanager
def keyboard():
  if not sys.stdin.isatty() or not sys.stdout.isatty():
    raise RuntimeError("需要交互终端")
  fd = sys.stdin.fileno()
  original = termios.tcgetattr(fd)
  try:
    tty.setcbreak(fd)
    termios.tcflush(fd, termios.TCIFLUSH)
    print("按 W 连续开始，再按 W 中途结束，无需回车。不会驱动机器人。", flush=True)
    if not select.select([fd], [], [], 60)[0] or os.read(fd, 128) not in (b"w", b"W"):
      raise SystemExit("未启动")

    # No restart after the first stop. A separate reader observes the key
    # even while ONNX is running. An in-flight result must pass a final gate.
    stopped = threading.Event()

    def listen():
      try:
        while not stopped.is_set():
          if select.select([fd], [], [], 0.02)[0]:
            # Any key, autorepeat, terminal EOF or input error latches STOP.
            os.read(fd, 128)
            break
      finally:
        stopped.set()

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    try:
      yield stopped
    finally:
      stopped.set()
      listener.join(timeout=0.25)
  finally:
    termios.tcsetattr(fd, termios.TCSANOW, original)


def tick(stop, t, deadline):
  if stop.wait(max(0.0, deadline - time.monotonic())):
    return True
  if t % 10 == 0:
    print(f"\r连续推理 {t / 50:.2f} s  ·  W 停止", end="", flush=True)
  return False


def simulation(folder, name):
  from k2.simple.compact import standing_motions
  from k2.simple.online import Controller
  from k2.simple.physics import rollout, scene

  cfg = json.loads((folder / "config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  motion = dict(standing_motions(cfg["contract"], asset))[name]
  ctrl = Controller(folder, name)
  for key, field in [("q", "joint_pos"), ("dq", "joint_vel"), ("wxyz", "root_quat_w")]:
    if not np.array_equal(ctrl.reference[key], motion[field]):
      raise ValueError("reference mismatch")
  m = scene(asset, cfg["drives"])
  print("本机 MuJoCo 闭环", name, flush=True)
  with keyboard() as stop:
    start = time.monotonic()
    trace, stats = rollout(
      m,
      None,
      cfg["drives"],
      motion,
      controller=ctrl,
      interrupt=lambda t: tick(stop, t, start + t / 50),
      stop_requested=stop.is_set,
    )
  print("\n", stats["reason"], "执行拍数", len(trace) - 1, "不连接真机")
  if stats["reason"] not in ("motion_end", "operator_stop"):
    raise SystemExit(2)


def shadow(folder, name, replay_only):
  from online import Controller, simulate_packets
  from shadow import observe, replay

  ctrl = Controller(folder, name)
  print(
    "机载离线演练" if replay_only else "SIMPLE 只读影子模式",
    name,
    "enabled=false",
    flush=True,
  )
  source = replay(folder, name, ctrl) if replay_only else observe(folder)
  prev = np.zeros(30)
  count = len(ctrl.reference["q"]) - 1
  # Warm up without opening shared memory or reusing past controller state.
  dummy = Controller(folder, name)
  with np.load(folder / (name + ".npz"), allow_pickle=False) as x:
    q, v = x["state"][0], x["vel"][0]
    dummy.step(
      *simulate_packets(q[7:], v[6:], q[3:7], v[3:6], dummy.codec.order),
      sample_ns=0,
      imu_ns=0,
      now_ns=0,
      previous_action=prev,
    )
  accepted = 0
  with keyboard() as stop:
    start = time.monotonic()
    for i in range(count):
      deadline = start + i / 50
      if tick(stop, i, deadline):
        break
      if time.monotonic() - deadline >= 0.02:
        raise RuntimeError("missed shadow period")
      state, imu = next(source)
      now = time.monotonic_ns()
      candidate, _ = ctrl.step(
        state, imu, sample_ns=now, imu_ns=now, now_ns=now, previous_action=prev
      )
      if stop.is_set():
        break
      # Bookkeeping only. This process has no command-memory writer.
      prev = candidate
      accepted += 1
  print(
    "\n",
    "motion_end" if accepted == count else "operator_stop",
    "影子拍数",
    accepted,
    "enabled=false",
  )


if __name__ == "__main__":
  import hashlib

  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("mode", choices=("simulation", "shadow", "replay"))
  p.add_argument("name", choices=CASES)
  args = p.parse_args()
  folder = (
    Path(os.environ["K2_COMPACT"])
    if args.mode == "simulation"
    else Path(__file__).resolve().parent
  )
  if hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() != BUNDLE:
    raise SystemExit("unexpected bundle")
  if args.mode == "simulation":
    simulation(folder, args.name)
  else:
    shadow(folder, args.name, args.mode == "replay")
