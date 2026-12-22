"""Local static support fit in the double-support simulation model."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def capture_pose(m, drives, qpos, gains):
  """Static support fit for a *simulated* operator stop on level ground."""
  rest = mj.MjData(m)
  rest.qpos[:] = qpos
  mj.mj_forward(m, rest)
  jac = []
  feet = [i for i in range(m.ngeom) if "_foot" in m.geom(i).name]
  if len(feet) != 8:
    raise ValueError("expected eight foot markers")
  for g in feet:
    j = np.empty((3, m.nv))
    mj.mj_jacGeom(m, rest, j, None, g)
    jac.append(j[2])
  vertical = np.stack(jac).T
  load = np.linalg.lstsq(vertical[:6], rest.qfrc_bias[:6], rcond=1e-7)[0]
  if load.min() <= 0 or not np.allclose(
    vertical[:6] @ load, rest.qfrc_bias[:6], atol=1e-6
  ):
    raise ValueError("nominal support outside contact model")
  equilibrium = qpos[7:] + (rest.qfrc_bias - vertical @ load)[6:] / drives.kp

  def tilt(p):
    return Rotation.from_quat(p[[4, 5, 6, 3]]).as_euler("xyz")[:2]

  initial = tilt(qpos)

  def hold(q, v):
    dx = np.r_[tilt(q) - initial, q[7:] - qpos[7:]]
    dv = np.r_[v[3:5], v[6:]]
    return equilibrium - gains["kq"] @ dx - gains["kv"] @ dv

  return hold
