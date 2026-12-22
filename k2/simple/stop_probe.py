"""Physics-only failure injection. Continue 1 kHz control on the last applied target."""

import json
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from supersonic.asset import BODY30
from supersonic.control import Drives

from k2.simple.physics import scene


def stale_target(m, drives, position, state, vel, target):
  d = mj.MjData(m)
  d.qpos[:] = state
  d.qvel[:] = vel
  mj.mj_forward(m, d)
  reason = "window_end"
  history = [d.qpos.copy()]
  for _ in range(1000):
    _, limited = drives.pd(target, d.qpos[7:], d.qvel[6:])
    d.ctrl[:] = np.where(position, target, limited)
    mj.mj_step(m, d)
    if d.warning.number.sum() or not np.isfinite(d.qpos).all():
      raise RuntimeError("simulation invalid")
    history.append(d.qpos.copy())
    if abs(d.qpos[2] - state[2]) > 0.25:
      reason = "anchor_height"
      break
    if abs(d.xmat[1, 8] - 1.0) > 0.8:
      reason = "anchor_orientation"
      break
  hist = np.array(history)
  delta = hist - state
  peak = np.degrees(abs(delta[:, 7:]).max(axis=0))
  return hist, dict(
    reason=reason,
    elapsed_ms=len(hist) - 1,
    axis=BODY30[peak.argmax()],
    joint_max_deg=float(peak.max()),
    root_xy_max_cm=float(np.linalg.norm(delta[:, :2], axis=1).max() * 100),
    root_drop_cm=float(-delta[:, 2].min() * 100),
    joint_100ms_deg=float(np.degrees(abs(delta[:101, 7:]).max())),
  )


def probe(folder, out):
  cfg = json.loads((folder / "config.json").read_text())
  params = cfg["drives"]
  m = scene(Path(os.environ["K2_XML"]), params)
  position = np.array([params[n]["mode"] == "position" for n in BODY30])
  drives = Drives(params)
  out.mkdir(exist_ok=False)
  results = []
  for name, indices in {
    "bend": [70, 95, 115, 140, 170, 195],
    "alternate": [85, 105, 130, 160, 215, 250, 280, 300],
  }.items():
    with np.load(folder / (name + ".npz"), allow_pickle=False) as a:
      for i in indices:
        trace, stats = stale_target(
          m, drives, position, a["state"][i], a["vel"][i], a["target"][i - 1]
        )
        np.save(out / f"{name}-{i}.npy", trace)
        results.append(dict(name=name, interrupt_frame=i, **stats))
        print(
          name,
          i,
          stats["reason"],
          stats["elapsed_ms"],
          stats["axis"],
          round(stats["joint_100ms_deg"], 2),
          round(stats["joint_max_deg"], 2),
          round(stats["root_drop_cm"], 2),
        )
  (out / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
  probe(Path(sys.argv[1]), Path(sys.argv[2]))
