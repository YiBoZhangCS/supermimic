"""Local double-support linearization for the non-actuating hybrid trials."""

import mujoco as mj
import numpy as np
from scipy.linalg import expm, null_space, solve_discrete_are

from k2.simple.compact import foot_markers


def balance_gains(m, cfg, *, unloaded=False):
  """Return gravity offsets and LQR feedback for virtual joint targets.

  Linearize about two flat feet in contact. The plant remains a floating
  base with unilateral contacts. This model does not describe a suspension.
  """
  params = [cfg["drives"][n] for n in cfg["contract"]["names"]]
  kp, kd = (np.asarray([j[key] for j in params]) for key in ("kp", "kd"))
  d = mj.MjData(m)
  d.qpos[7:] = cfg["contract"]["stand"]
  d.qpos[2] = cfg["contract"]["height"]
  q = d.qpos.copy()
  mj.mj_forward(m, d)
  mass = np.empty((m.nv, m.nv))
  mj.mj_fullM(m, mass, d.qM)
  feet = foot_markers(m)

  def jacobian():
    blocks = []
    for foot in feet:
      j = np.empty((3, m.nv))
      mj.mj_jacGeom(m, d, j, None, foot)
      blocks.append(j)
    return np.vstack(blocks)

  jac = jacobian()
  basis = null_space(jac, rcond=1e-6)
  vertical = jac[2::3, :6].T
  force = np.linalg.lstsq(vertical, d.qfrc_bias[:6], rcond=1e-7)[0]
  if (
    basis.shape != (36, 24)
    or min(force) <= 0
    or not np.allclose(vertical @ force, d.qfrc_bias[:6], atol=1e-6)
  ):
    raise ValueError("not a double support equilibrium")

  def bias(v):
    d.qpos[:] = q
    mj.mj_integratePos(m, d.qpos, v, 1e-6)
    mj.mj_forward(m, d)
    return d.qfrc_bias - jacobian()[2::3].T @ force

  if unloaded:
    # Fixed-pelvis local linearization only for the explicitly unloaded fixture.
    # The evaluation plant remains compliant and is independently stepped.
    basis = np.eye(m.nv)[:, 6:]
    force = np.zeros_like(force)
  offset = bias(np.zeros(m.nv))[6:] / kp
  gravity = np.stack([(bias(v) - bias(-v)) / 2e-6 for v in basis.T], axis=1)
  dim = basis.shape[1]
  a = np.zeros((dim * 2, dim * 2))
  b = np.zeros((dim * 2, 30))
  joints = basis[6:]
  reduced = basis.T @ mass @ basis
  a[:dim, dim:] = np.eye(dim)
  a[dim:, :dim] = -np.linalg.solve(
    reduced, basis.T @ gravity + joints.T @ (joints * kp[:, None])
  )
  a[dim:, dim:] = -np.linalg.solve(reduced, joints.T @ (joints * kd[:, None]))
  b[dim:] = np.linalg.solve(reduced, joints.T * kp)
  # Zero-order hold at policy rate, preserving the trained inner-loop gains.
  block = np.zeros((2 * dim + 30, 2 * dim + 30))
  block[: 2 * dim, : 2 * dim] = a
  block[: 2 * dim, 2 * dim :] = b
  discrete = expm(block * 0.02)
  a, b = discrete[: 2 * dim, : 2 * dim], discrete[: 2 * dim, 2 * dim :]
  state_cost = np.diag(np.r_[np.full(dim, 2.0), np.full(dim, 0.015)])
  effort_cost = np.diag(kp / 110.0)
  value = solve_discrete_are(a, b, state_cost, effort_cost)
  feedback = np.linalg.solve(effort_cost + b.T @ value @ b, b.T @ value @ a)
  if np.max(abs(np.linalg.eigvals(a - b @ feedback))) >= 1:
    raise ValueError("unstable local linearization")
  # Roll, pitch and 30 joints are observed. No global translation or yaw.
  measured = basis[np.r_[3:5, 6:36]]
  if np.linalg.matrix_rank(measured) != dim:
    raise ValueError("unobservable support state")
  projection = np.linalg.pinv(measured)
  return dict(
    offset=offset, kq=feedback[:, :dim] @ projection, kv=feedback[:, dim:] @ projection
  )


def sole_rp(m, stand):
  """Linearized base tilt from two flat, stationary soles on level ground."""
  d = mj.MjData(m)
  d.qpos[7:] = stand
  mj.mj_forward(m, d)
  jac = np.zeros((3, m.nv))
  result = np.zeros((2, 30))
  for side in ("left", "right"):
    mj.mj_jacBody(m, d, None, jac, m.body(side + "_ankle_roll").id)
    result -= 0.5 * jac[:2, 6:]
  return result
