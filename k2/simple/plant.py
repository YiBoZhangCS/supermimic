"""K2 SIMPLE nominal plant. Gain entries are by joint family, never wire order."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.actuation import profile
from supersonic.asset import BODY30, REST, SHA
from supersonic.ik import model
from supersonic.motion import clip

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


def plant(asset):
  m = model(asset)
  drives = profile(m)
  for name, j in drives.items():
    group = name.removeprefix("left_").removeprefix("right_")
    if group in GAINS:
      j["kp"], j["kd"] = GAINS[group]
      j["mode"] = "pd"
      j["effort"] = min(130.0, j["effort"])
    else:
      # Position servos use a simulation-only impedance prior. No motor PD transmitted.
      j["mode"] = "position"
  d = mj.MjData(m)
  d.qpos[7:] = HOME
  mj.mj_forward(m, d)
  feet = [i for i in range(m.ngeom) if "_foot" in m.geom(i).name]
  if len(feet) != 8 or d.ncon:
    raise ValueError("unexpected stance contacts")
  height = float(d.qpos[2] - min(d.geom_xpos[i, 2] - m.geom_size[i, 0] for i in feet))
  mask = [j["mode"] == "pd" for j in drives.values()]
  if sum(mask) != 22:
    raise ValueError("unexpected axis count")
  spec = specification(m, BODY30, REST, drives)
  spec.update(
    stand=HOME.tolist(),
    active=mask,
    height=height,
    physics_hz=1000,
    policy_hz=50,
    asset=SHA,
  )
  return drives, spec


def trajectory(spec, amplitude, *, rise=2.0, hold=1.0, rest=2.0):
  total = 2 * (rest + rise) + hold
  t = np.arange(round(total * 50) + 1) / 50
  u = np.clip(np.minimum(t - rest, total - rest - t) / rise, 0, 1)
  blend = u**3 * (10 - 15 * u + 6 * u * u)
  q = HOME + np.outer(blend, amplitude)
  pos = np.tile([0.0, 0.0, spec["height"]], (len(t), 1))
  return clip(pos, Rotation.identity(len(t)), q, BODY30)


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
