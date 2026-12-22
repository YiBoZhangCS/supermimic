"""One operator-confirmed SIMPLE motion with a verified return on normal completion."""

import argparse
import contextlib
import json
import os
import select
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

if __package__:
  from k2.simple.position_policy import PositionPolicy, check
else:
  from position_policy import PositionPolicy, check

ROOT = Path(__file__).resolve().parent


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


def read_n(pipe, n):
  data = bytearray()
  while len(data) < n:
    check(select.select([pipe], [], [], 0.3)[0], "gate not responding")
    chunk = os.read(pipe.fileno(), n - len(data))
    check(chunk, "gate disconnected")
    data.extend(chunk)
  return bytes(data)


class Gate:
  def __init__(self, proc):
    self.proc = proc

  def read(self):
    self.proc.stdin.write(b"R")
    data = read_n(self.proc.stdout, 1320)
    return struct.unpack("<q", data[:8])[0], data[8:576], data[576:612], data[612:]

  def discard(self, stamp, health):
    # No target is supplied or written. The helper verifies that the previous
    # bounded position remains the only command before another sample.
    self.proc.stdin.write(struct.pack("<cqq", b"D", stamp, health))
    check(read_n(self.proc.stdout, 1) == b"D", "hold not confirmed")

  def apply(self, stamp, health, goal):
    packet = struct.pack("<cqq5d", b"P", stamp, health, *goal)
    check(self.proc.stdin.write(packet) == len(packet), "short target")
    check(read_n(self.proc.stdout, 1) == b"Y", "unconfirmed commit")


@contextlib.contextmanager
def connect(*, fixture=False, pair=False):
  stem = "pair" if pair else "position"
  # Only this native helper opens the vendor semaphores. It drops uid/gid
  # before attaching to IPC. No Python/ONNX process runs under sudo.
  proc = subprocess.Popen(
    [str(ROOT / (stem + "_fixture"))]
    if fixture
    else [
      "/usr/bin/sudo",
      "-n",
      "--",
      str(ROOT / (stem + "_gate")),
      "--supervised-positions",
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    bufsize=0,
  )
  try:
    yield Gate(proc)
  finally:
    try:
      proc.stdin.write(b"X")
    except BrokenPipeError:
      pass
    try:
      code = proc.wait(timeout=2)
      if sys.exc_info()[0] is None:
        check(code == 0, "gate exited on fault")
    finally:
      proc.stdin.close()
      proc.stdout.close()


@contextlib.contextmanager
def operator(name):
  check(sys.stdin.isatty() and sys.stdout.isatty(), "interactive terminal required")
  fd = sys.stdin.fileno()
  phrase = "K2 " + name.upper()
  if name == "pair":
    print(
      "SIMPLE 双脚承重。仅动双肩与肘，保持腿、腰与头。防跌保护、清场、空手、独立急停值守、无其他控制端。"
    )
  else:
    print(
      "真机 SIMPLE 双腿与双臂。仅限已承载吊挂、运动区清空、独立急停有人值守、无其他写端。"
    )
  print("确认后开始一次。运动中按任意键停止后续目标，当前目标仍可能被执行。")
  check(input(f"输入 {phrase} 并回车启动 > ") == phrase, "operator cancelled")
  original = termios.tcgetattr(fd)
  stopped = threading.Event()

  def listen():
    try:
      while not stopped.is_set():
        if select.select([fd], [], [], 0.02)[0]:
          os.read(fd, 128)
          break
    finally:
      stopped.set()

  thread = threading.Thread(target=listen, daemon=True)
  try:
    tty.setcbreak(fd)
    thread.start()
    yield stopped
  finally:
    stopped.set()
    if thread.is_alive():
      thread.join(timeout=0.3)
    termios.tcsetattr(fd, termios.TCSANOW, original)


def cycle(policy, gate, health, stop, log, clock=time.monotonic_ns):
  """No retries. Last bounded position remains held on interruption."""
  previous = None
  for _ in range(25):
    check(not stop.is_set(), "operator stop")
    health()
    _, s, imu, cmd = gate.read()
    q, _, _, _ = policy.codec.decode(s, imu)
    check(np.max(abs(q - policy.home)) < 0.008, "not at stand")
    check(previous is None or previous == cmd, "unstable starting target")
    previous = cmd
    stop.wait(0.02)
  peak = np.zeros(30)
  stable = []
  deadline = clock()
  dropped = []
  for frame in range(policy.frames + 125):
    wait = (deadline - clock()) / 1e9
    if wait > 0:
      stop.wait(wait)
    check(not stop.is_set(), "operator stop")
    check(clock() - deadline < 8_000_000, "late cycle")
    health()
    stamp, s, imu, cmd = gate.read()
    prior = policy.goal.copy()
    goal, old, q = policy.step(stamp, s, imu, cmd)
    peak = np.maximum(peak, abs(q - policy.start))
    # Submit at a fixed phase, rather than immediately on variable-latency
    # inference completion (which otherwise causes back-to-back targets).
    wait = (deadline + 10_000_000 - clock()) / 1e9
    if wait > 0:
      stop.wait(wait)
    ros = health()
    check(not stop.is_set(), "operator stop")
    age = clock() - stamp
    if age >= 17_000_000:
      check(
        0 < frame
        and age < 20_000_000
        and len(dropped) < 2
        and (not dropped or frame - dropped[-1] >= 100),
        "inference timeout",
      )
      gate.discard(stamp, ros)
      policy.goal = prior
      policy.frame -= 1
      policy.commit_ns = clock()
      stable.clear()
      dropped.append(frame)
      log.append(dict(frame=frame, stamp=stamp, discarded=True, elapsed_ms=age / 1e6))
      deadline += 20_000_000
      continue
    gate.apply(stamp, ros, goal)
    policy.commit_ns = clock()
    log.append(
      dict(
        frame=frame,
        stamp=stamp,
        offset=goal.tolist(),
        measured=q.tolist(),
        prior_command=old.tolist(),
        elapsed_ms=(clock() - stamp) / 1e6,
      )
    )
    if policy.frame > policy.frames and not goal.any() and cmd == previous:
      stable.append(q)
      if len(stable) >= 25:
        a = np.array(stable[-25:])
        if np.max(np.ptp(a, axis=0)) < 0.003 and np.max(abs(a - policy.start)) < 0.003:
          health()
          check(not stop.is_set(), "operator stop")
          if policy.pair:
            check(
              np.min(peak[[12, 15, 19, 22]]) > 0.008
              and np.max(np.delete(peak, [12, 15, 19, 22])) < 0.003,
              "arm travel or stationary axes not confirmed",
            )
          else:
            check(
              np.min(peak[[3, 9]]) > 0.005 and np.min(peak[[12, 19]]) > 0.008,
              "both legs and arms did not show expected travel",
            )
          return dict(
            frames=frame + 1,
            discarded=dropped,
            peak_rad=peak.tolist(),
            home_error=float(np.max(abs(a - policy.start))),
          )
    else:
      stable.clear()
    deadline += 20_000_000
  raise RuntimeError("return not confirmed")


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("case", choices=("bend", "alternate", "pair"))
  p.add_argument("--execute", action="store_true")
  p.add_argument("--link", required=True)
  a = p.parse_args()
  check(os.geteuid() == 1000, "expected unprivileged operator")
  folder = ROOT.parent / "compact-030000-e9b95924f4bf"
  policy = PositionPolicy(folder, a.case)
  from presence import path_for, recent

  with path_for(a.link).open("rb") as link, monitor() as state_stamp:

    def health():
      recent(link)
      return state_stamp()

    time.sleep(0.5)
    health()
    print("SIMPLE 160 · 28 个驱动无故障 · 开始无动作计时预检", flush=True)
    test_log = []
    try:
      with connect(fixture=True, pair=policy.pair) as offline:
        stats = cycle(policy, offline, health, threading.Event(), test_log)
    except Exception as exc:
      raise SystemExit(
        f"计时预检未通过，第 {len(test_log) + 1} 拍，未写入电机。{exc}"
      ) from None
    check(not stats["discarded"], "预检发生丢帧，禁止接管")
    peak = max(x["elapsed_ms"] for x in test_log)
    check(peak < 17.0, "预检时间余量不足")
    print(
      f"CHECK PASSED · {len(test_log)} 拍 · 峰值 {peak:.2f} ms · 未写电机", flush=True
    )
    if not a.execute:
      return
    # Reset all history. Trial data never flows into an actuating observation.
    policy = PositionPolicy(folder, a.case)
    log = []
    dest = ROOT / (a.case + "-" + str(time.time_ns()) + ".json")
    print("Log", dest, flush=True)
    result = None
    try:
      with operator(a.case) as stopped:
        health()
        with connect(pair=policy.pair) as gate:
          result = cycle(policy, gate, health, stopped, log)
      health()
    finally:
      dest.write_text(
        json.dumps(dict(case=a.case, frames=log, summary=result), allow_nan=False)
      )
    print(
      "RETURN VERIFIED",
      result["frames"],
      result["home_error"],
      "dropped",
      result["discarded"],
      flush=True,
    )


if __name__ == "__main__":
  try:
    main()
  except (Exception, KeyboardInterrupt) as exc:
    raise SystemExit(
      f"未确认完成，不自动回位或续跑。请核查支撑、控制权和实际姿态。{exc}"
    ) from None
