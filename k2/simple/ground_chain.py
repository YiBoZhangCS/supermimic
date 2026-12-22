"""Two consecutive motions in one free-base simulation, no actuator writes."""

import argparse
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from k2.simple.hybrid import CASES, Hybrid
from k2.simple.hybrid_eval import extend
from k2.simple.online import simulate_packets
from k2.simple.physics import rollout, scene
from k2.simple.whole_motion import whole_reference

SWAP = np.r_[6:12, 0:6, 12:16, 23:30, 16:23]


def mirror(q):
  x = q[..., SWAP].copy()
  x[..., 12:15] *= -1
  return x


def reflect(ref):
  out = dict(ref)
  for key in ["joint_pos", "joint_vel"]:
    out[key] = mirror(ref[key])
  for key in ["root_pos_w", "root_lin_vel_w"]:
    out[key] = ref[key] * [1, -1, 1]
  out["root_quat_w"] = ref["root_quat_w"] * [1, -1, 1, -1]
  out["root_ang_vel_w"] = ref["root_ang_vel_w"] * [-1, 1, -1]
  return out


def settled(positions, home):
  q = np.asarray(positions)
  return bool(
    q.shape == (25, 30)
    and np.max(abs(q - home)) < 0.008
    and np.ptp(q, axis=0).max() < 0.003
  )


class Sequence:
  """Only reset policy history. Preserve the simulated plant and applied targets."""

  def __init__(self, root, names, reflected):
    self.reflected = reflected
    with np.load(root / "grounded/support.npz", allow_pickle=False) as gains:
      if "sole_rp" not in gains:
        raise ValueError("requires level-ground profile")
      self.policies = [Hybrid(root / "raw", name, gains) for name in names]
    self.codec = self.policies[0].codec
    self.home = self.policies[0].home
    self.t = 0
    self.cut = len(self.policies[0].reference["q"]) - 1
    self.history = deque(maxlen=25)
    self.transfer = False

  def step(self, state, imu, **kw):
    q, dq, rpy, gyro = self.codec.decode(state, imu)
    self.history.append(q)
    if self.t == self.cut:
      if not settled(self.history, self.home):
        raise ValueError("unstable transition, next motion rejected")
      self.transfer = True
      kw["previous_action"] = np.zeros(30)
    if self.transfer and self.reflected:
      sign = np.array([-1.0, 1.0, -1.0])
      quat = Rotation.from_euler("xyz", sign * rpy).as_quat()[[3, 0, 1, 2]]
      state, imu = simulate_packets(
        mirror(q), mirror(dq), quat, gyro * sign, self.codec.order
      )
      if self.t > self.cut:
        prev = self.codec.rest + self.codec.scale * kw["previous_action"]
        kw["previous_action"] = (mirror(prev) - self.codec.rest) / self.codec.scale
      a, _ = self.policies[1].step(state, imu, **kw)
      target = mirror(self.codec.rest + self.codec.scale * a)
      a = (target - self.codec.rest) / self.codec.scale
      action = (a, self.codec.encode(a))
    else:
      action = self.policies[int(self.transfer)].step(state, imu, **kw)
    self.t += 1
    return action


def run(root, *, reflected=False):
  out = root / ("mirrored" if reflected else "consecutive")
  out.mkdir(exist_ok=False)
  cfg = json.loads((root / "raw/config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  refs = {k: extend(whole_reference(cfg["contract"], k, asset)) for k in CASES}
  report = []
  for first, second in [(CASES[0], CASES[0]), CASES, CASES[::-1], (CASES[1], CASES[1])]:
    sequence = Sequence(root, (first, second), reflected)
    following = reflect(refs[second]) if reflected else refs[second]
    x = {
      k: np.vstack([v[:-1], following[k]])
      if isinstance(v, np.ndarray) and v.ndim == 2
      else v
      for k, v in refs[first].items()
    }
    targets = []

    def record(t, sub, d, action, target, tau, limited, *, targets=targets):
      if sub == 0:
        targets.append(target.copy())

    tr, r = rollout(
      scene(asset, cfg["drives"]),
      None,
      cfg["drives"],
      x,
      controller=sequence,
      observer=record,
      feedback_lag=True,
    )
    r.update(
      first=first,
      reflected=reflected,
      second=second,
      switched=sequence.transfer,
      transfer_step_rad=float(
        np.max(abs(targets[sequence.cut] - targets[sequence.cut - 1]))
      )
      if sequence.transfer
      else None,
      return_max_rad=float(np.max(abs(tr[-25:, 7:] - sequence.home))),
      return_range_rad=float(np.max(np.ptp(tr[-25:, 7:], axis=0))),
      return_ok=bool(
        sequence.transfer
        and r["reason"] == "motion_end"
        and settled(tr[-25:, 7:], sequence.home)
      ),
    )
    report.append(r)
    print(
      first,
      second,
      r["reason"],
      r["transfer_step_rad"],
      r["return_max_rad"],
      r["return_ok"],
      flush=True,
    )
    np.savez_compressed(out / f"{first}-{second}.npz", trace=tr, target=targets)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("--reflected", action="store_true")
  run(**vars(p.parse_args()))
