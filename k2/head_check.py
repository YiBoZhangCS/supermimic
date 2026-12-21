"""CPU-only head geometry and separate reference-assisted sensitivity check."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30, REST
from supersonic.control import Drives, session_for
from supersonic.rollout import rollout, scene
from supersonic.soma import skeleton, unit

from k2.platform_check import digest, inputs, make_world, trial

PITCH = BODY30.index("head_pitch")


def geometry(root, run):
  rows = json.loads((run / "evals/screen/000500/report.json").read_text())
  if len(rows) != 64:
    raise ValueError("expected the full screening set")
  with (root / "catalog-v2/catalog.jsonl").open() as f:
    paths = {a["name"]: a["path"] for a in map(json.loads, f) if a["status"] == "train"}
  angles = {"raw": [], "projected": [], "inclination": [], "packed": []}
  for row in rows:
    key = row["key"]
    receipt = root / "ik02/train" / key[:2] / (key + ".json")
    p = skeleton(root / "raw" / paths[json.loads(receipt.read_text())["name"]])
    eyes = unit(0.5 * (p["LeftEye"] + p["RightEye"]) - p["Head"])
    up = unit(p["HeadEnd"] - p["Head"])
    height = np.sum(up * eyes, axis=1, keepdims=True)
    front = unit(eyes - up * height)
    with np.load(receipt.with_suffix(".npz")) as data:
      q = data["joint_pos"]
      waist = (
        Rotation.from_quat(data["root_quat_w"][:, [1, 2, 3, 0]])
        * Rotation.from_rotvec(q[:, 12, None] * np.array([1, 0, 0]))
        * Rotation.from_rotvec(q[:, 13, None] * np.array([0, 0, 1]))
      )
    for k, v in (("raw", eyes), ("projected", front)):
      angles[k].extend(-np.arcsin(np.clip(waist.inv().apply(v)[:, 2], -1, 1)))
    angles["inclination"].extend(np.arcsin(np.clip(height[:, 0], -1, 1)))
    angles["packed"].extend(q[:, PITCH])
  result = {
    k: dict(
      count=len(v),
      median_deg=float(np.degrees(np.median(v))),
      near_or_below_min=float(np.mean(np.array(v) < -0.261)),
    )
    for k, v in angles.items()
  }
  all_q = np.load(root / "pack02/joint_pos.npy", mmap_mode="r")[:, PITCH]
  result["train"] = dict(
    count=len(all_q), near_or_below_min=float(np.mean(all_q < -0.261))
  )
  return result


class Assisted:
  """Explicit reference position on pitch only. Not part of the neural policy."""

  def __init__(self, net, drives, limits):
    self.net, self.drives = net, drives
    self.limits = limits[PITCH]

  def run(self, request, feed):
    proposed = self.net.run(request, feed)[0].copy()
    target = feed["input"][:, 960 + PITCH]
    proposed[:, PITCH] = np.clip(
      (target - REST[PITCH]) / self.drives.scale[PITCH], *self.limits
    )
    return [proposed]


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("run", type=Path)
  p.add_argument("step", type=int)
  args = p.parse_args()
  run = args.run
  root = Path(os.environ["SS"])
  folder = run / f"evals/screen/{args.step:06}"
  cfg = json.loads((run / "config.json").read_text())
  if (
    digest(folder / "motion.onnx")
    != json.loads((folder / "summary.json").read_text())["onnx"]
  ):
    raise ValueError("ONNX integrity")
  net = session_for(folder / "motion.onnx")
  drives = Drives(cfg["drives"])
  a = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  b, settings = make_world()
  out = run / f"head-diagnostic/{args.step:06}"
  out.mkdir(parents=True, exist_ok=False)
  result = dict(geometry=geometry(root, run), trials=[])
  assisted = Assisted(net, drives, cfg["contract"]["bounds"])
  for name, x, source in inputs(root):
    for plant in ("native30", "platform52"):
      for method, policy in (("pure", net), ("pitch_reference", assisted)):
        if plant == "native30":
          trace, stats = rollout(a, policy, cfg["drives"], x, None)
          idx = 7 + PITCH
        else:
          stats, trajectory = trial(b, settings, policy, drives, x)
          trace = trajectory["qpos"]
          idx = b.joint("head_pitch").qposadr[0]
        err = trace[:, idx] - x["joint_pos"][: len(trace), PITCH]
        np.save(out / (plant + "-" + name + "-" + method + ".npy"), trace)
        result["trials"].append(
          dict(
            name=name,
            method=method,
            source=digest(source),
            plant=plant,
            reason=stats["reason"],
            frames=len(trace),
            pitch_rmse_deg=float(np.degrees(np.sqrt(np.mean(err**2)))),
            wrist_p95_m=stats["wrist_p95_m"],
          )
        )
    print(name, flush=True)
  (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
  main()
