"""Isolated comparison of command blending in free-base simulation only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from k2.simple.online import Controller
from k2.simple.physics import rollout, scene
from k2.simple.plant import demos


class Blend(Controller):
  def __init__(self, folder, case, length):
    super().__init__(folder, case)
    self.length = length

  def step(self, state, imu, **kw):
    if self.t == 0:
      q, *_ = self.codec.decode(state, imu)
      self.start = (q - self.codec.rest) / self.codec.scale
      self.codec.encode(self.start)
    action, raw = super().step(state, imu, **kw)
    if self.t > self.length:
      return action, raw
    u = (self.t - 1) / self.length
    a = u * u * (3 - 2 * u)
    output = self.start + a * (action - self.start)
    return output, self.codec.encode(output)


def compare(folder, out):
  cfg = json.loads((folder / "config.json").read_text())
  out.mkdir(exist_ok=False)
  results = []
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  cases = dict(demos(cfg["contract"]))
  for duration in [0, 10, 25]:
    for name in ("hold", "turn"):
      for delay in (0, 1):
        ctrl = Blend(folder, name, duration)
        tr, r = rollout(
          m, None, cfg["drives"], cases[name], delay=delay, controller=ctrl
        )
        r.update(transition_frames=duration, name=name, delay=delay)
        np.save(out / f"{name}-{duration}-{delay}.npy", tr)
        results.append(r)
        print(
          duration,
          name,
          delay,
          r["reason"],
          *(
            round(r[k], 4)
            for k in ("first_step_rad", "max_step_rad", "wrist_p95_m", "root_xy_max_m")
          ),
          flush=True,
        )
  (out / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("folder", type=Path)
  p.add_argument("out", type=Path)
  compare(**vars(p.parse_args()))
