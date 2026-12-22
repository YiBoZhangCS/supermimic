"""Motor-free Body30 candidate. One 30k actor, 22 PD and 8 position channels."""

import json
from pathlib import Path

import numpy as np

if __package__:
  from k2.replay import digest
  from k2.simple.online import Controller
else:
  from online import Controller
  from replay import digest

CASES = ("shift_press", "wave_arc")
LENGTHS = dict(
  neutral=420,
  lift=420,
  bend=280,
  alternate=380,
  reach_turn=320,
  open_close=360,
  shift_press=480,
  wave_arc=500,
)
POS = np.array([14, 15, 20, 21, 22, 27, 28, 29])
PD = np.setdiff1d(np.arange(30), POS)
RETURN = 200
ACTOR = "dbbac28a981155fac3126035f14120ca4d25f574c950129b82408e147b913adb"


def smooth(u):
  u = min(max(u, 0.0), 1.0)
  return u * u * (3 - 2 * u)


class Hybrid(Controller):
  """Reference motion plus measured-state feedback. No device API or writer."""

  def __init__(self, folder, case, gains, *, unloaded=False, shared=None):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    if (
      case not in LENGTHS
      or meta["step"] != 30000
      or digest(folder / "motion.onnx") != ACTOR
    ):
      raise ValueError("unreviewed motion or actor")
    super().__init__(folder, case, shared=shared)
    self.home = self.reference["q"][0].copy().astype(float)
    self.end = len(self.reference["q"]) - 1
    if self.end != LENGTHS[case] or not np.allclose(self.reference["q"][-1], self.home):
      raise ValueError("return anchor mismatch")
    if set(np.flatnonzero(self.codec.gains[0] == 0)) != set(POS):
      raise ValueError("mode mapping")
    self.offset, self.kq, self.kv = (
      np.asarray(gains[k]) for k in ("offset", "kq", "kv")
    )
    if (
      self.offset.shape != (30,)
      or self.kq.shape != (30, 32)
      or self.kv.shape != (30, 32)
      or not all(np.isfinite(x).all() for x in (self.offset, self.kq, self.kv))
    ):
      raise ValueError("support gains")
    self.alpha = 0.5 if case == "shift_press" else 0.65
    self.sole_rp = gains["sole_rp"] if "sole_rp" in gains else None
    if self.sole_rp is not None:
      if (
        unloaded or self.sole_rp.shape != (2, 30) or not np.isfinite(self.sole_rp).all()
      ):
        raise ValueError("invalid level-ground gains")
      if case == "wave_arc":
        self.alpha = 0.86
    self.balance = None
    self.internal = None
    with np.load(folder / (case + ".npz"), allow_pickle=False) as f:
      if "balance" in f:
        b = f["balance"]
        if (
          self.sole_rp is None
          or b.shape != (self.end + 1, 30)
          or not np.isfinite(b).all()
          or not np.allclose(b[[0, -1]], self.home + self.offset, atol=1e-6)
        ):
          raise ValueError("reference balance table")
        self.balance = np.vstack([b, np.tile(b[-1], (RETURN, 1))])
        if "internal" in f:
          table = f["internal"]
          if (
            table.shape != (self.end + 1, 12, 12)
            or not np.isfinite(table).all()
            or not np.allclose(table @ table, table, atol=1.0e-7)
          ):
            raise ValueError("invalid support projection")
          self.internal = table
    self.stationary_blend = False
    self.handover = None
    self.last = None
    self.raw = None
    self.limited = 0
    self.unloaded = unloaded
    for key, v in self.reference.items():
      self.reference[key] = np.vstack([v, np.tile(v[-1], (RETURN, 1))])

  def step(self, state, imu, **kw):
    try:
      raw, _ = super().step(state, imu, **kw)
      self.raw = raw.copy()
      i = self.t - 1
      q, dq, rpy, w = self.measurement
      dq = dq.copy()
      # Only the extra balance term excludes the differentiated head rate.
      # The actor still sees the original timed head finite differences.
      dq[14:16] = 0
      if i == 0:
        if max(abs(q - self.home)) > 0.008:
          raise ValueError("starting pose mismatch")
        self.start = q.copy()
        if self.sole_rp is not None:
          # Virtual PD targets encode support torque. This simulated starting
          # point is NOT a position-mode command or a measured drive handoff.
          self.start[PD] += self.offset[PD]
        if self.handover is not None:
          # A continuing PD session already has a loaded setpoint. Preserve it
          # exactly on the first frame of the next clip.
          if self.handover.shape != (30,) or not np.isfinite(self.handover).all():
            raise ValueError("invalid handover")
          self.start = self.handover.copy()
        self.last = self.start.copy()
      ref = self.reference["q"][i]
      rate = self.reference["dq"][i]
      target = self.codec.rest + self.codec.scale * raw
      target[POS] += 0.55 * (ref - q)[POS]
      if self.balance is not None:
        # Blend in virtual-target coordinates, not in measured position or
        # torque. Keep shoulder and elbow-pitch outputs at full actor weight.
        eq = self.balance[i]
        target[POS] = eq[POS] + 0.25 * (target[POS] - eq[POS])
        blend = 0.70 if self.internal is not None else 0.40
        target[:14] = eq[:14] + blend * (target[:14] - eq[:14])
      target -= self.alpha * (
        self.kq @ np.r_[rpy[:2], q - ref] + self.kv @ np.r_[w[:2], dq - rate]
      )
      if self.unloaded:
        # Unloaded legs have no ground reaction. Keep a network contribution
        # on every axis, but reference the correction to gravity equilibrium.
        neutral = self.home[:12] + self.offset[:12]
        target[:12] = (
          neutral + 0.5 * (target[:12] - neutral) + 0.75 * (ref[:12] - q[:12])
        )
      target = self.start + smooth(i / 25) * (target - self.start)
      if i >= self.end or self.stationary_blend:
        rp = rpy[:2]
        if self.sole_rp is not None:
          # At a stand or while returning, assume both feet remain flat. Never
          # subtract the robot's standing IMU reading from actor observations.
          rp = 0.15 * rp + 0.85 * self.sole_rp @ (q - self.home)
        equilibrium = (
          self.home
          + self.offset
          - self.kq @ np.r_[rp, q - self.home]
          - self.kv @ np.r_[w[:2], dq]
        )
        if self.sole_rp is not None:
          # Correct residual ankle pitch at stand, without changing the PD table.
          equilibrium[[4, 10]] -= 0.75 * (q - self.home)[[4, 10]]
        if self.stationary_blend:
          # Fade toward support during quiet intervals. Preserve the 30-axis
          # actor in motion. No gate based on simulated truth or measured load.
          section = self.reference["q"][max(i - 6, 0) : i + 7]
          activity = np.max(abs(section - self.home))
          mix = 1.0 - smooth(activity / 0.22)
          support = self.start + smooth(i / 25) * (equilibrium - self.start)
          target += mix * (support - target)
        else:
          target += smooth((i - self.end) / 40) * (equilibrium - target)
      if self.internal is not None:
        # Reject opposing foot loads around the precomputed gravity target.
        # The simulation base and contact dynamics are still unconstrained.
        internal = self.internal[min(i, self.end)]
        deviation = target[:12] - eq[:12] + 1.5 * (q[:12] - ref[:12])
        target[:12] -= smooth(i / 25) * (internal @ deviation)
      self.limited += int(np.count_nonzero(np.abs(target - self.last) > 0.035))
      target = self.last + np.clip(target - self.last, -0.035, 0.035)
      result = np.clip(
        (target - self.codec.rest) / self.codec.scale, self.codec.low, self.codec.high
      )
      packet = self.codec.encode(result)
      self.last = self.codec.rest + self.codec.scale * result
      return result, packet
    except Exception:
      self.failed = True
      raise
