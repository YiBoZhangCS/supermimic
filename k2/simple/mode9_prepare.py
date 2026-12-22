"""Load a hardware-only policy package and audit current SIMPLE feedback.

No session acquisition, command publication, reference rollout or simulation.
"""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

if __package__:
  from k2.simple.ground_readback import read_segments
  from k2.simple.health_stream import monitor
  from k2.simple.hybrid import PD, POS
  from k2.simple.hybrid_check import MODES
  from k2.simple.mode9_session import Feedback, Mode9Session, acquired, require
  from k2.simple.pd_contract import inspect, return_stats
else:
  from ground_readback import read_segments
  from health_stream import monitor
  from hybrid import PD, POS
  from hybrid_check import MODES
  from mode9_session import Feedback, Mode9Session, acquired, require
  from pd_contract import inspect, return_stats

PERIOD = 20_000_000


def read_feedback(read):
  # SDK data has no source timestamps. Use the beginning of a coherent read
  # as a conservative local clock for both packets, never as time of production.
  until = time.monotonic_ns() + 1_000_000
  while True:
    stamp = time.monotonic_ns()
    cmd, joints, imu = read()
    if (cmd, joints, imu) == read():
      require(time.monotonic_ns() <= until, "slow read")
      return cmd, Feedback(joints, imu, stamp, stamp)
    require(time.monotonic_ns() < until, "unstable read")


def stationary_window(read, health, session, count=125):
  prev = None
  start = time.monotonic_ns()
  samples = []
  frames = []
  command = None
  worst_age = 0
  for i in range(count):
    wait = (start + PERIOD * i - time.monotonic_ns()) * 1.0e-9
    if wait > 0:
      time.sleep(wait)
    health_ns = health()
    current, obs = read_feedback(read)
    now = time.monotonic_ns()
    acquired(obs, now, prev)
    worst_age = max(worst_age, now - health_ns)
    if not i:
      command = current
    require(command == current, "command changed while sampling")
    q, dq, rpy, omega = session.codec.decode(obs.joints, obs.imu)
    dq[14:16] = (
      (q[14:16] - samples[-1][0][14:16]) * 1.0e9 / (obs.sample_ns - prev.sample_ns)
      if i
      else 0.0
    )
    values = np.frombuffer(obs.joints[:560], dtype="<f4").reshape(28, 5)
    require(np.isfinite(values).all() and np.isfinite(dq).all(), "joint data")
    require(np.isfinite(np.frombuffer(obs.imu, dtype="<f4")).all(), "IMU data")
    tau = np.zeros(30)
    tau[session.codec.order[:28]] = values[:, 0]
    frames.append(obs)
    samples.append((q, dq, tau, rpy, omega))
    prev = obs
  health()
  q, dq, tau, rpy, omega = (np.stack(v) for v in zip(*samples, strict=True))
  window = return_stats(q[-25:], session.home, dq[-1])
  require(
    window["settled"] and np.max(abs(q - session.home)) < 0.008,
    "not stationary at home",
  )
  require(np.ptp(q, axis=0).max() < 0.003, "unstable joint window")
  return command, frames, q, dq, tau, rpy, omega, worst_age


def describe(session, window):
  cmd, frames, q, dq, tau, rpy, omega, health = window
  actual = np.frombuffer(cmd[:672], dtype="<f4").reshape(28, 6)
  require(np.isfinite(actual[:, [0, 2]]).all(), "invalid command")
  codec = session.codec
  mode = actual[:, 0]
  require(
    np.all(mode == 8) or np.array_equal(mode, MODES), "unrecognized command layout"
  )
  if np.all(mode == 8):
    require(
      struct.unpack("<idddd", cmd[672:]) == (3, 0.0, 500.0, 0.0, 500.0),
      "unexpected head hold",
    )
    require(
      np.max(abs(actual[:, 2] - q[:, codec.order[:28]])) < 0.003,
      "position command mismatch",
    )
  else:
    inspect(cmd, codec, None)
  # Validate ABI and gains with a private static vector only; no trajectory.
  candidate = codec.encode((session.home - codec.rest) / codec.scale)
  decoded = inspect(candidate, codec, None)
  require(np.max(abs(decoded - session.home)) < 1.0e-6, "SDK axis mismatch")
  require(np.array_equal(np.where(codec.gains[0] > 0)[0], PD), "wrong PD mask")
  require(np.array_equal(np.where(codec.gains[1] == 0)[0], POS), "wrong position mask")
  interval = np.diff([s.sample_ns for s in frames]) * 1.0e-6
  names = json.loads((session.root / "raw/config.json").read_text())["contract"][
    "names"
  ]
  return dict(
    motor_output=False,
    source="SIMPLE read-only",
    frames=len(frames),
    robot_mode9_command_axes=int(np.sum(mode == 9)),
    robot_mode8_command_axes=int(np.sum(mode == 8)),
    policy_pd_axes=len(PD),
    policy_position_axes=len(POS),
    mode9_hold_observed=bool(np.array_equal(mode, MODES)),
    controller_acceptance_confirmed=False,
    local_sample_ms_min_median_max=np.percentile(interval, [0, 50, 100]).tolist(),
    max_monitor_age_ms=health * 1.0e-6,
    max_error_rad=float(abs(q - session.home).max()),
    peak_speed_rad_s=float(abs(dq).max()),
    imu_rp_median=np.median(rpy[:, :2], axis=0).tolist(),
    gyro_peak=float(abs(omega).max()),
    axes=[
      dict(
        name=n,
        mode=9 if i in PD else 8,
        group="head" if i in (14, 15) else "body",
        kp=float(codec.gains[0][i]),
        kd=float(codec.gains[1][i]),
        median_q_rad=float(np.median(q[:, i])),
        sdk_effort_median=float(np.median(tau[:, i])) if i not in (14, 15) else None,
      )
      for i, n in enumerate(names)
    ],
  )


def main():
  parser = argparse.ArgumentParser(allow_abbrev=False)
  parser.add_argument("sequence")
  args = parser.parse_args()
  root = Path(__file__).resolve().parent
  session = Mode9Session(root, args.sequence)
  with monitor() as health, read_segments() as read:
    data = describe(session, stationary_window(read, health, session))
  data.update(sequence=args.sequence, policy_step=30000, policy_phase=session.phase)
  print(json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
