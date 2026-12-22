"""K2 SIMPLE nominal plant. Gain entries are by joint family, never wire order."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.actuation import profile
from supersonic.asset import BODY30, SHA
from supersonic.ik import model
from supersonic.motion import FIELDS, clip

from k2.contract import specification

GAINS = {
  "hip_roll": (400, 30),
  "hip_yaw": (250, 30),
  "hip_pitch": (200, 15),
  "knee_pitch": (200, 30),
  "ankle_pitch": (60, 10),
  "ankle_roll": (60, 10),
  "waist_roll": (200, 15),
  "waist_yaw": (100, 10),
  "shoulder_pitch": (100, 10),
  "shoulder_roll": (100, 10),
  "shoulder_yaw": (100, 10),
  "elbow_pitch": (60, 8),
}
HOME = np.array(
  [0.01, 0, -0.12, 0.24, -0.12, -0.01] * 2
  + [0.0] * 4
  + [0.052, 0.16, 0, 0.1, 0, 0, 0] * 2
)
ARM = np.array([16, 17, 18, 19, 23, 24, 25, 26])
SCALE = np.array(
  [0.09, 0.10, 0.16, 0.15, 0.26, 0.15] * 2
  + [0.07, 0.10, 0.1, 0.1]
  + [0.16, 0.13, 0.12, 0.16, 0.1, 0.1, 0.1] * 2
)
TRAIN_SRC = "eba30434077e867f9d9f60f1b5353ba6902512f5f35734521360b5be549cf80e"
LEDGER = "a62b00b04f70328f6c291e2bc85543b4a92c16edc7966641506b9f1a7bb3c345"
SEED = 1222


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plant(asset):
  m = model(asset)
  drives = profile(m)
  for i, (name, j) in enumerate(drives.items()):
    group = name.removeprefix("left_").removeprefix("right_")
    j["scale"] = float(SCALE[i])
    if group in GAINS:
      j["kp"], j["kd"] = GAINS[group]
      j["mode"] = "pd"
      j["effort"] = min(130.0, j["effort"])
    else:
      # Position servos use a simulation-only impedance prior. No motor PD transmitted.
      j["mode"] = "position_hold"
  d = mj.MjData(m)
  d.qpos[7:] = HOME
  mj.mj_forward(m, d)
  feet = [i for i in range(m.ngeom) if "_foot" in m.geom(i).name]
  if len(feet) != 8 or d.ncon:
    raise ValueError("unexpected stance contacts")
  height = float(d.qpos[2] - min(d.geom_xpos[i, 2] - m.geom_size[i, 0] for i in feet))
  # Static equilibrium feedforward at the seed stance only. No online simulator state.
  support = np.zeros(m.nv)
  for side in ("left", "right"):
    foot = m.body(side + "_ankle_roll").id
    point = np.array([d.subtree_com[1, 0], d.xpos[foot, 1], 0.0])
    mj.mj_applyFT(
      m, d, np.array([0.0, 0.0, d.qfrc_bias[2] / 2]), np.zeros(3), point, foot, support
    )
  ff = (d.qfrc_bias - support)[6:] / np.array([j["kp"] for j in drives.values()])
  mask = np.array([j["mode"] == "pd" for j in drives.values()])
  if mask.sum() != 22:
    raise ValueError("mode count")
  spec = specification(m, BODY30, HOME, drives)
  spec.update(
    home=HOME.tolist(),
    scale=SCALE.tolist(),
    active=mask.tolist(),
    height=height,
    ff=(ff * mask).tolist(),
    physics_hz=1000,
    policy_hz=50,
    asset=SHA,
  )
  return drives, spec


def trajectory(spec, amplitude, *, rise=2.0, hold=1.0, rest=2.0, shape=None):
  total = 2 * (rest + rise) + hold
  t = np.arange(round(total * 50) + 1) / 50
  u = np.clip(np.minimum(t - rest, total - rest - t) / rise, 0, 1)
  blend = u**3 * (10 - 15 * u + 6 * u * u)
  q = HOME + np.outer(blend, amplitude)
  if shape is not None:
    for i, j in enumerate(ARM):
      q[:, j] += np.interp(blend, np.linspace(0, 1, len(shape)), shape[:, i])
  if np.max(abs(q[:, ~np.array(spec["active"])])) > 1e-8:
    raise ValueError("position group must be held")
  pos = np.tile([0.0, 0.0, spec["height"]], (len(t), 1))
  x = clip(pos, Rotation.identity(len(t)), q, BODY30)
  if np.max(abs(x["joint_vel"])) > 1.2:
    raise ValueError("fast reference")
  return x


def references(spec, folder, seed=SEED, split="train"):
  if sha(folder / "motion.npz") != TRAIN_SRC or sha(folder / "sources.json") != LEDGER:
    raise ValueError("motion source changed")
  ledger = json.loads((folder / "sources.json").read_text())
  if ledger["split"] != "train" or ledger["file_sha256"] != TRAIN_SRC:
    raise ValueError("training references only")
  rng = np.random.default_rng(seed)
  if split == "train":
    with np.load(folder / "motion.npz") as data:
      curves = data["arms"].astype(float)
    for i in range(4, len(curves)):
      y = curves[i][:, ARM - 12] - curves[i, 0, ARM - 12]
      y *= min(1.0, 0.19 / np.max(abs(y)))
      y = np.clip(y, [-0.07, -0.038, -0.06, -0.035] * 2, [0.19, 0.085, 0.06, 0.19] * 2)
      yield (
        "bones-" + ledger["upper"][i]["key"],
        trajectory(spec, np.zeros(30), rise=2.8, shape=y),
      )
  count = {"train": 256, "validation": 6, "test": 12}[split]
  for i in range(count):
    amp = np.zeros(30)
    kind = i % 7
    if kind:
      a = rng.uniform(0.045, 0.245)
      for j in [16] if kind == 1 else [23] if kind == 2 else [16, 23]:
        amp[j] = a * rng.uniform(0.8, 1.05)
        amp[j + 1] = rng.uniform(0, 0.065)
        amp[j + 3] = rng.uniform(0.04, 0.30)
      if kind >= 5:
        amp[13] = rng.uniform(-0.09, 0.09)
    yield (
      f"{split}-{i:04}",
      trajectory(
        spec,
        amp,
        rise=float(rng.integers(75, 145)) / 50,
        hold=float(rng.integers(32, 100)) / 50,
      ),
    )


def demos(spec):
  for name, left, right, e, yaw in [
    ("hold", 0, 0, 0, 0),
    ("arm_probe", 0.085, 0, 0.09, 0),
    ("reach", 0.145, 0.145, 0.17, 0),
    ("turn", 0.17, 0.12, 0.20, 0.055),
  ]:
    a = np.zeros(30)
    a[[16, 23, 19, 26, 13]] = [left, right, e if left else 0, e if right else 0, yaw]
    yield name, trajectory(spec, a, rise=2.4, hold=1.4, rest=2.4)


def pack(asset, source, out):
  drives, spec = plant(asset)
  motions = list(references(spec, source))
  names = [k for k, x in motions]
  if len(set(names)) != len(names) or len(names) != 370:
    raise ValueError("unexpected split")
  out.mkdir(exist_ok=False, parents=True)
  ends = np.cumsum([len(x["joint_pos"]) for _, x in motions])
  for k in FIELDS:
    v = np.concatenate([x[k] for _, x in motions])
    if not np.isfinite(v).all():
      raise ValueError(k)
    np.save(out / (k + ".npy"), v)
  np.save(out / "motion_ends.npy", ends)
  np.save(out / "fps.npy", 50)
  (out / "motion_names.json").write_text(json.dumps(names))
  (out / "joint_names.json").write_text(json.dumps(BODY30))
  (out / "plant.json").write_text(
    json.dumps(
      dict(
        asset_sha256=SHA,
        evidence="SIMPLE candidate, 22 fallible PD axes and 8 position holds",
        joints=drives,
      ),
      indent=2,
    )
  )
  info = dict(
    frames=int(ends[-1]),
    train=len(names),
    source=TRAIN_SRC,
    ledger=LEDGER,
    seed=SEED,
    hashes={p.name: sha(p) for p in sorted(out.iterdir())},
  )
  (out / "manifest.json").write_text(json.dumps(info, indent=2))
  return info


if __name__ == "__main__":
  import sys

  print(pack(*map(Path, sys.argv[1:])))
