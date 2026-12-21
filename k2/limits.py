"""Post-hoc sensitivity of the frozen, original 230k ONNX to target projection."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from supersonic.asset import BODY30, REST
from supersonic.control import session_for
from supersonic.physical_return import PhysicalReturn
from supersonic.rapid import validate_report
from supersonic.rollout import rollout, scene

from k2.contract import LOWER
from k2.evaluate import digest, dump, heldout, summary

ORIGINAL = "5a7a64f717938b17b9a36f4afc95082f9be1922535f7761af69eb223f267b12d"


class Projected:
  def __init__(self, session, m, params, mode):
    self.net = session
    bounds = []
    for i, name in enumerate(BODY30):
      if mode == "mjcf":
        lo, hi = m.joint(name).range
      else:
        lo, hi = LOWER.get(name, -np.inf), np.inf
        if mode == "right_hip" and name != "right_hip_pitch":
          lo = -np.inf
      bounds.append((np.array([lo, hi]) - REST[i]) / params[name]["scale"])
    self.low, self.high = np.array(bounds, dtype=np.float32).T
    self.hits = np.zeros(30, dtype=int)
    self.count = 0

  def run(self, *args):
    action = self.net.run(*args)[0]
    y = np.clip(action, self.low, self.high)
    self.hits += action[0] != y[0]
    self.count += 1
    return [y]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("out", type=Path)
  p.add_argument("mode", choices=["mjcf", "vendor", "right_hip"])
  args = p.parse_args()
  if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise ValueError("use CPU")
  torch.set_num_threads(1)
  root, asset = Path(os.environ["SS"]), Path(os.environ["K2_XML"])
  net = root / "evals/formal02-230000/motion.onnx"
  if digest(net) != ORIGINAL:
    raise ValueError("original ONNX changed")
  cfg = json.loads((root / "archives/k2-nominal-02-230000/config.json").read_text())
  m = scene(asset, cfg["drives"])
  score = PhysicalReturn(asset, m)
  policy = Projected(session_for(net), m, cfg["drives"], args.mode)
  args.out.mkdir(parents=True, exist_ok=False)
  rows = []
  for key, category, motion in heldout(root):
    trace, stats = rollout(m, policy, cfg["drives"], motion, None, score)
    stats.update(
      key=key,
      category=category,
      step=230000,
      source=cfg["sha"],
      diagnostic=False,
      joint_rmse_rad=float(
        np.sqrt(np.mean((trace[:, 7:] - motion["joint_pos"][: len(trace)]) ** 2))
      ),
      root_xy_end_m=float(
        np.linalg.norm(trace[-1, :2] - motion["root_pos_w"][len(trace) - 1, :2])
      ),
    )
    rows.append(stats)
    np.save(args.out / (key + ".npy"), trace)
    if len(rows) % 50 == 0:
      print(len(rows), flush=True)
  validate_report(rows, 230000, cfg["sha"])
  dump(args.out / "report.json", rows)
  report = summary(rows)
  report.pop("onnx_max_abs")
  report.update(
    mode=args.mode,
    onnx=ORIGINAL,
    projection_rates=dict(
      zip(BODY30, (policy.hits / policy.count).tolist(), strict=True)
    ),
  )
  dump(args.out / "summary.json", report)
  print(report)


if __name__ == "__main__":
  main()
