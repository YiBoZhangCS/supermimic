"""Paired evaluation with common finished subsets and world-vs-body frame errors."""

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from supersonic.control import session_for
from supersonic.rollout import rollout, scene

from k2.platform_check import digest, inputs, make_world


def paired(baseline, candidate):
  old = {x["key"]: x for x in baseline}
  new = {x["key"]: x for x in candidate}
  if not old.keys() == new.keys() or any(
    old[k]["reference_frames"] != new[k]["reference_frames"] for k in old
  ):
    raise ValueError("different motions")

  def done(row):
    return row["reason"] == "motion_end"

  both = [k for k in old if done(old[k]) and done(new[k])]

  def metrics(rows):
    return {
      field: float(np.median([rows[k][field] for k in both]))
      for field in (
        "wrist_p95_m",
        "slip_mean_m_s",
        "saturated_fraction",
        "root_xy_end_m",
        "joint_rmse_rad",
      )
    }

  return dict(
    both=len(both),
    recovered=sum(done(new[k]) and not done(old[k]) for k in old),
    lost=sum(done(old[k]) and not done(new[k]) for k in old),
    wrist_better=sum(new[k]["wrist_p95_m"] < old[k]["wrist_p95_m"] for k in both),
    baseline=metrics(old),
    candidate=metrics(new),
  )


def relative(m, trace, x):
  d = mj.MjData(m)
  ids = [m.body(side + "_wrist_yaw").id for side in ("left", "right")]
  js = [m.joint(str(n)).id for n in x["joint_names"]]

  def wrists():
    mj.mj_kinematics(m, d)
    return (d.xpos[ids] - d.xpos[1]) @ d.xmat[1].reshape(3, 3)

  errors = []
  for i, q in enumerate(trace):
    d.qpos[:] = q
    pred = wrists()
    d.qpos[:7] = np.r_[x["root_pos_w"][i], x["root_quat_w"][i]]
    d.qpos[m.jnt_qposadr[js]] = x["joint_pos"][i]
    errors.append(np.linalg.norm(pred - wrists(), axis=1))
  return float(np.percentile(errors, 95))


def compare(run, step):
  old = run / "evals/test/000000/report.json"
  new = run / f"evals/test/{step:06}/report.json"
  result = paired(json.loads(old.read_text()), json.loads(new.read_text()))
  cfg = json.loads((run / "config.json").read_text())
  a = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  b, _ = make_world()
  for tag in ["000000", f"{step:06}"]:
    ev = run / "evals/screen" / tag
    session = session_for(ev / "motion.onnx")
    dest = run / "comparison" / tag
    dest.mkdir(parents=True, exist_ok=False)
    data = {}
    for plant in ("platform52", "matched52"):
      report = json.loads((run / plant / tag / "report.json").read_text())
      if report["sha256"][str(ev / "motion.onnx")] != digest(ev / "motion.onnx"):
        raise ValueError("ONNX mismatch")
      data[plant] = {r["name"]: r for r in report["rows"]}
    data["native30"] = {}
    for name, x, src in inputs(Path(os.environ["SS"])):
      tr, stats = rollout(a, session, cfg["drives"], x, None)
      np.save(dest / (name + ".npy"), tr)
      stats.update(
        relative_p95_m=relative(a, tr, x),
        end_xy_m=float(np.linalg.norm(tr[-1, :2] - x["root_pos_w"][len(tr) - 1, :2])),
      )
      data["native30"][name] = stats
      for plant in ("platform52", "matched52"):
        row = data[plant][name]
        if digest(src) != row["reference"]:
          raise ValueError("changed reference")
        with np.load(run / plant / tag / (name + ".npz")) as report:
          row["relative_p95_m"] = relative(b, report["qpos"], x)
    result[tag] = data
  (run / "comparison/paired.json").write_text(
    json.dumps(result, indent=2, allow_nan=False)
  )
  print(json.dumps({k: v for k, v in result.items() if not k.isdigit()}))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("step", type=int)
  compare(**vars(p.parse_args()))
