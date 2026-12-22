"""Read-only SIMPLE verification. Discards all candidate commands."""

import argparse
import ctypes as ct
import json
import time
from pathlib import Path

import numpy as np
from online import Controller, simulate_packets


def observe(folder):
  lib = ct.CDLL(str(folder / "observe.so"))
  lib.observe.argtypes = [ct.c_void_p, ct.c_void_p]
  state, imu = ct.create_string_buffer(568), ct.create_string_buffer(36)
  previous = None
  while True:
    if lib.observe(state, imu):
      raise RuntimeError("missing or inconsistent read-only state")
    data = (state.raw, imu.raw)
    if previous and any(a == b for a, b in zip(previous, data, strict=True)):
      raise RuntimeError("no new values observed, cannot infer feedback freshness")
    previous = data
    yield data


def replay(folder, case, controller):
  with np.load(folder / (case + ".npz"), allow_pickle=False) as z:
    for s, v in zip(z["state"], z["vel"], strict=True):
      yield simulate_packets(s[7:], v[6:], s[3:7], v[3:6], controller.codec.order)


def run(folder, case, real):
  c = Controller(folder, case)
  source = observe(folder) if real else replay(folder, case, c)
  print(
    json.dumps(
      dict(
        enabled=False,
        case=case,
        source="local-read-only" if real else "sim",
        clock="reader only, producer age unknown" if real else "simulation",
        previous_action="shadow proposal, not applied",
      )
    ),
    flush=True,
  )
  last = np.zeros(30)
  plan = time.monotonic_ns()
  for i in range(len(c.reference["q"]) - 1):
    if real:
      remain = plan - time.monotonic_ns()
      if remain > 0:
        time.sleep(remain / 1.0e9)
      if time.monotonic_ns() - plan >= 20_000_000:
        raise RuntimeError("late observation")
    a, b = next(source)
    stamp = time.monotonic_ns() if real else 20_000_000 * i
    last, _ = c.step(
      a, b, sample_ns=stamp, imu_ns=stamp, now_ns=stamp, previous_action=last
    )
    diff = np.abs(c.codec.rest + c.codec.scale * last - c.previous_q)
    print(
      json.dumps(
        dict(
          frame=i,
          read_ns=stamp,
          max_target_delta_rad=float(diff.max()),
          axis=int(diff.argmax()),
          enabled=False,
        ),
        allow_nan=False,
      )
    )
    plan += 20_000_000


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--case", choices=["hold", "arm_probe", "reach", "turn"], default="hold"
  )
  p.add_argument(
    "--local-read-only",
    action="store_true",
    help="requires existing SIMPLE state and IMU producers",
  )
  args = p.parse_args()
  run(Path(__file__).resolve().parent, args.case, args.local_read_only)
