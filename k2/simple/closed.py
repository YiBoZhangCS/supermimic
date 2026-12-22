"""Use the SDK codec in closed-loop physics, including estimated head velocities."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from k2.simple.online import Controller
from k2.simple.physics import rollout, scene
from k2.simple.plant import demos


def test_bundle(folder, out):
  cfg = json.loads((folder / "config.json").read_text())
  out.mkdir(exist_ok=False)
  report = []
  for scenario, delay, offset, base_delta in [
    ("nominal", 0, 0.0, 0.0),
    ("delay", 1, 0.0, 0.0),
    ("mass", 0, 0.0, 0.98),
    ("bias", 0, 0.005, 0.0),
    ("combined", 1, 0.005, 0.98),
  ]:
    rng = np.random.default_rng(1222)
    m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
    if base_delta:
      import mujoco as mj

      m.body_mass[1] += base_delta
      mj.mj_setConst(m, mj.MjData(m))
    for name, x in demos(cfg["contract"]):
      bias = rng.uniform(-offset, offset, size=30)
      ctrl = Controller(folder, name)
      trace, row = rollout(
        m, None, cfg["drives"], x, controller=ctrl, bias=bias, delay=delay
      )
      row.update(name=name, scenario=scenario)
      np.save(out / (scenario + "-" + name + ".npy"), trace)
      report.append(row)
      print(
        name,
        scenario,
        row["reason"],
        row["wrist_p95_m"],
        row["first_step_rad"],
        flush=True,
      )
  (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("folder", type=Path)
  p.add_argument("out", type=Path)
  test_bundle(**vars(p.parse_args()))
