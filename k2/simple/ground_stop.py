"""What happens if a 50 Hz writer disappears? No hardware or policy output."""

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from supersonic.control import Drives

from k2.simple.hybrid import CASES, POS
from k2.simple.pd_hold import capture_pose
from k2.simple.physics import scene


def freeze(m, drives, qpos, qvel, last, *, duration_ms=3000, gains=None, latency_ms=0):
  """Branch from simulated state. Compare stale targets to rebalancing for 3 seconds."""
  if abs(m.opt.timestep - 0.001) > 1e-9:
    raise ValueError("clock mismatch")
  d = mj.MjData(m)
  d.qpos[:], d.qvel[:] = qpos, qvel
  mj.mj_forward(m, d)
  qr, vr = qpos[7:].copy(), qvel[6:].copy()
  if latency_ms < 0 or latency_ms >= duration_ms or latency_ms % 20:
    raise ValueError("latency must be a whole number of control frames")
  hold = None
  max_step = 0.0
  states = [qpos.copy()]
  reason = "window_end"
  for k in range(1, duration_ms + 1):
    if gains is not None and k == latency_ms + 1:
      hold = capture_pose(m, drives, d.qpos.copy(), gains)
    if hold is not None and (k - 1) % 20 == 0:
      delta = np.clip(hold(d.qpos, d.qvel) - last, -0.035, 0.035)
      last = last + delta
      max_step = max(max_step, float(abs(delta).max()))
    _, tau = drives.pd(last, qr, vr)
    qr[:], vr[:] = d.qpos[7:], d.qvel[6:]
    d.ctrl[:] = tau
    d.ctrl[POS] = last[POS]
    mj.mj_step(m, d)
    if not np.isfinite(d.qpos).all() or d.warning.number.sum():
      raise RuntimeError("invalid physics state")
    if k % 20 == 0:
      mj.mj_forward(m, d)
      states.append(d.qpos.copy())
      if abs(d.qpos[2] - qpos[2]) > 0.25:
        reason = "anchor_height"
        break
      if abs(d.xmat[1, 8] - 1) > 0.8:
        reason = "anchor_orientation"
        break
  states = np.array(states)
  return states, dict(
    reason=reason,
    max_target_step_rad=max_step,
    latency_ms=latency_ms,
    duration_ms=k,
    joint_max_deg=float(np.degrees(np.max(abs(states[:, 7:] - qpos[7:])))),
    pelvis_max_m=float(np.linalg.norm(states[:, :3] - qpos[:3], axis=1).max()),
    last_speed_rad_s=float(np.max(abs(d.qvel[6:]))),
  )


def run(root, *, active=False, sweep=False):
  src = root / "grounded"
  cfg = json.loads((src / "config.json").read_text())
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  drives = Drives(cfg["drives"])
  gains = None
  if active:
    with np.load(src / "support.npz", allow_pickle=False) as z:
      gains = dict(z)
  destination = root / ("balance_stop" if active else "lost_writer")
  if sweep:
    if not active:
      raise ValueError("sweep needs the active hold")
    destination = root / "delayed_stop"
  destination.mkdir(exist_ok=False)
  results = []
  for case in CASES:
    with np.load(src / f"{case}-pd_lag_1ms.npz", allow_pickle=False) as f:
      trace, v, u = f["trace"], f["vel"], f["target"]
    # Include both rising and falling phases as well as the end of the hold.
    stops = [35, 120, 150, 185, 240, 305, 350, 395, len(v) - 1]
    if sweep:
      stops = range(5, len(v), 10)
    for i in stops:
      states, stats = freeze(
        m, drives, trace[i], v[i], u[i - 1], gains=gains, latency_ms=40 if sweep else 0
      )
      stats.update(case=case, stop_frame=i)
      results.append(stats)
      np.save(destination / f"{case}-{i}.npy", states)
      print(
        case,
        i,
        stats["reason"],
        stats["duration_ms"],
        round(stats["joint_max_deg"], 2),
        round(stats["pelvis_max_m"], 3),
        flush=True,
      )
  (destination / "report.json").write_text(
    json.dumps(results, indent=2, allow_nan=False)
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("--active", action="store_true")
  parser.add_argument("--sweep", action="store_true")
  run(**vars(parser.parse_args()))
