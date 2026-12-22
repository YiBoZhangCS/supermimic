"""Stationary Body30 references. Foot constraints apply to reference IK only."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30
from supersonic.ik import model
from supersonic.motion import clip

from k2.simple.plant import HOME

NAMES = ("shift_press", "wave_arc")


def pulse(t, center, half):
  a = np.clip(1 - np.abs(t - center) / half, 0.0, 1.0)
  return a**3 * (10 - 15 * a + 6 * a**2)


def stance_ik(asset, root, rot, q):
  m = model(asset)
  d = mj.MjData(m)
  d.qpos[7:] = HOME
  d.qpos[:3] = root[0]
  mj.mj_forward(m, d)
  feet = [m.body(s + "_ankle_roll").id for s in ("left", "right")]
  anchor = d.xpos[feet].copy()
  orientation = d.xmat[feet].reshape(2, 3, 3).copy()
  jp, jr = np.empty((2, 3, m.nv))
  # One 6-by-6 system per leg. Keep both feet's initial world transforms.
  for i in range(len(q)):
    d.qpos[:3] = root[i]
    d.qpos[3:7] = rot[i].as_quat()[[3, 0, 1, 2]]
    d.qpos[7:] = q[i]
    if i:
      d.qpos[7:19] = q[i - 1, :12]
    for _ in range(15):
      mj.mj_forward(m, d)
      delta = anchor - d.xpos[feet]
      angle = Rotation.from_matrix(
        orientation @ d.xmat[feet].reshape(2, 3, 3).transpose(0, 2, 1)
      ).as_rotvec()
      if max(abs(delta).max(), abs(angle).max()) < 1e-7:
        break
      for j, b in enumerate(feet):
        mj.mj_jacBody(m, d, jp, jr, b)
        k = 6 * j
        J = np.vstack([jp, jr])[:, 6 + k : 12 + k]
        change = np.linalg.solve(
          J.T @ J + 1e-6 * np.eye(6), J.T @ np.r_[delta[j], angle[j]]
        )
        d.qpos[7 + k : 13 + k] += np.clip(change, -0.12, 0.12)
    else:
      raise ValueError(f"cannot settle feet at {i}")
    q[i] = d.qpos[7:]
    forbidden = any(
      0 not in c.geom or "_foot" not in (m.geom(max(c.geom)).name or "")
      for c in d.contact
    )
    if (
      forbidden
      or (q[i] < m.jnt_range[1:, 0]).any()
      or (q[i] > m.jnt_range[1:, 1]).any()
    ):
      raise ValueError(f"reference contact or range at {i}, contacts={d.ncon}")
  q[-1] = HOME


def whole_reference(spec, name, asset=None):
  if name not in NAMES:
    raise ValueError("unknown case")
  t = np.arange(481 if name == "shift_press" else 501) / 50
  q = np.tile(HOME, (len(t), 1))
  left = pulse(t, 3.0, 1.65)
  right = pulse(t, 6.6 if name == "shift_press" else 7.0, 1.65)
  middle = pulse(t, 4.8 if name == "shift_press" else 5.0, 1.8)
  wide = pulse(t, 4.8 if name == "shift_press" else 5.0, 3.65)
  sway = left - right
  crouch = 0.041 * (left + right) + 0.024 * middle + 0.016 * wide
  root = np.c_[0.012 * (left + right), 0.036 * sway, spec["height"] - crouch]
  rot = Rotation.from_euler(
    "xyz", np.c_[0.019 * sway, 0.022 * (left + right), -0.071 * sway]
  )
  q[:, 12:16] = np.c_[
    -0.070 * sway, -0.225 * sway, -0.135 * sway, 0.085 * middle - 0.065 * (left + right)
  ]
  for j, (active, other) in enumerate(((left, right), (right, left))):
    arm = 16 + 7 * j
    if name == "shift_press":
      change = np.c_[
        0.65 * active + 0.14 * other + 0.27 * middle,
        0.12 * active + 0.20 * other + 0.23 * middle,
        -0.22 * active + 0.13 * other,
        0.38 * active + 0.53 * other + 0.34 * middle,
        0.26 * active - 0.17 * other,
        0.15 * active - 0.10 * middle,
        -0.16 * active + 0.075 * other,
      ]
    else:
      wave = active * np.sin(2 * np.pi * (t - (3 + 4 * j)) * 0.91)
      change = np.c_[
        0.78 * active + 0.18 * other + 0.33 * middle,
        0.56 * active + 0.15 * other + 0.48 * middle,
        0.22 * active - 0.21 * other + 0.135 * wave,
        0.78 * active + 0.30 * other + 0.19 * middle,
        -0.32 * active + 0.18 * middle + 0.22 * wave,
        0.20 * active + 0.15 * wave - 0.10 * middle,
        -0.095 * active + 0.105 * wave + 0.08 * middle,
      ]
    q[:, arm : arm + 7] += change
  stance_ik(asset or Path(os.environ["K2_XML"]), root, rot, q)
  return clip(root, rot, q, BODY30)
