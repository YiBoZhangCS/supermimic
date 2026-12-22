"""Fault test. Drop both processes while exercising the same plant and targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from k2.simple.bridge import Codec
from k2.simple.hybrid import LENGTHS
from k2.simple.pd_station import Plant, entry


def run(bundle, trials, out):
  cfg = json.loads((bundle / "raw/config.json").read_text())
  q = entry(bundle, Codec(bundle / "raw"))[0]
  out.mkdir(exist_ok=False)
  reports = []
  for case, n in LENGTHS.items():
    with np.load(trials / f"{case}.npz", allow_pickle=False) as f:
      trace, goals = f["trace"], f["target"]
    if trace.shape != (n + 200, 37) or goals.shape != (n + 200, 30):
      raise ValueError("truncated input")
    for at in (n // 3, 2 * n // 3):
      plant = Plant(bundle, cfg, q)
      for goal in goals[:at]:
        plant.advance(goal)
      np.testing.assert_allclose(plant.d.qpos, trace[at - 1], atol=1e-8, rtol=0)
      states = [plant.d.qpos.copy()]
      reason = "window_end"
      for _ in range(150):
        try:
          plant.advance(goals[at - 1])
        except RuntimeError as exc:
          if str(exc) != "base height or orientation":
            raise
          reason = "height_or_orientation"
          states.append(plant.d.qpos.copy())
          break
        states.append(plant.d.qpos.copy())
      delta = np.asarray(states) - states[0]
      r = dict(
        case=case,
        at=at,
        reason=reason,
        elapsed_ms=20 * (len(states) - 1),
        pelvis_max_m=float(np.linalg.norm(delta[:, :3], axis=1).max()),
        joint_max_deg=float(np.degrees(abs(delta[:, 7:]).max())),
      )
      print(case, at, reason, r["elapsed_ms"], round(r["pelvis_max_m"], 3), flush=True)
      reports.append(r)
      np.save(out / f"{case}-{at}.npy", states)
      (out / "report.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  for arg in ("bundle", "trials", "out"):
    p.add_argument(arg, type=Path)
  run(**vars(p.parse_args()))
