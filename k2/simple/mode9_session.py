"""Policy-side K2 SIMPLE session for an already commissioned, loaded PD owner.

The owner supplies accepted command bytes and acquisition times, and remains
responsible for support between samples and after any error. This module never
opens the command segment and cannot change the drive modes.
"""

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

if __package__:
  from k2.simple.hybrid import Hybrid
  from k2.simple.hybrid_check import KD, KP
  from k2.simple.pd_contract import inspect, return_stats, schedule
else:
  from hybrid import Hybrid
  from hybrid_check import KD, KP
  from pd_contract import inspect, return_stats, schedule


@dataclass(frozen=True)
class Feedback:
  """Monotonic controller-local acquisition times, not inferred policy time."""

  joints: bytes
  imu: bytes
  sample_ns: int
  imu_ns: int


@dataclass(frozen=True)
class Acceptance:
  """Owner-confirmed prior packet. A command memory snapshot is insufficient."""

  index: int
  packet: bytes
  accepted_ns: int


@dataclass(frozen=True)
class Proposal:
  index: int
  packet: bytes
  proposed_ns: int
  valid_until_ns: int


def require(ok, message):
  if not ok:
    raise ValueError(message)


def acquired(feedback, clock_ns, previous):
  times = feedback.sample_ns, feedback.imu_ns
  require(all(type(t) is int and t > 0 for t in times), "feedback time")
  require(all(0 <= clock_ns - t < 20_000_000 for t in times), "feedback age")
  if previous is not None:
    require(
      10_000_000 < times[0] - previous.sample_ns < 30_000_000
      and times[1] > previous.imu_ns,
      "missed or out-of-order acquisition",
    )
    require(
      previous.joints != feedback.joints and previous.imu != feedback.imu,
      "unchanged feedback",
    )
  require(
    isinstance(feedback.joints, bytes)
    and isinstance(feedback.imu, bytes)
    and len(feedback.joints) == 568
    and len(feedback.imu) == 36,
    "feedback length",
  )
  require(np.isfinite(np.frombuffer(feedback.imu, dtype="<f4")).all(), "invalid IMU")


def sdk_gains(joints):
  values = np.frombuffer(joints[:560], dtype="<f4").reshape(28, 5)
  require(np.isfinite(values).all(), "invalid motor feedback")
  require(
    np.array_equal(values[:, 3], KP) and np.array_equal(values[:, 4], KD),
    "SDK gain echo does not match loaded PD control",
  )


class Mode9Session:
  """One session. Clip changes preserve the owner's actual loaded setpoint."""

  def __init__(self, root, sequence):
    self.root = root
    self.cuts, self.count = schedule(sequence)
    with np.load(root / "support.npz", allow_pickle=False) as f:
      gains = dict(f)
    self.controllers = {}
    for begin, name in self.cuts.items():
      ctrl = Hybrid(root / "raw", name, gains, shared=self.controllers.get(0))
      require(
        ctrl.sole_rp is not None
        and ctrl.internal is not None
        and ctrl.balance is not None
        and not ctrl.unloaded,
        "wrong support profile",
      )
      ctrl.stationary_blend = True
      self.controllers[begin] = ctrl
    self.controller = self.controllers[0]
    self.home = self.controller.home
    self.codec = self.controller.codec
    require(
      np.array_equal(self.codec.gains[0][self.codec.order[:28]], KP)
      and np.array_equal(self.codec.gains[1][self.codec.order[:28]], KD),
      "joint/gain mismatch",
    )
    self.recent = deque(maxlen=25)
    self.last_feedback = None
    self.last_q = None
    self.pending = None
    self.index = 0
    self.returns = []
    self.phase = "acquire"

  def _feedback(self, feedback):
    acquired(feedback, time.monotonic_ns(), self.last_feedback)
    sdk_gains(feedback.joints)
    q, v, _, _ = self.codec.decode(feedback.joints, feedback.imu)
    if self.last_q is None:
      v[14:16] = 0.0
    else:
      v[14:16] = (
        (q[14:16] - self.last_q[14:16])
        * 1e9
        / (feedback.sample_ns - self.last_feedback.sample_ns)
      )
    self.recent.append(q.copy())
    self.last_feedback = feedback
    self.last_q = q
    return v

  def acquire(self, frames, accepted):
    """Enter only from a settled, owner-confirmed 22+8 hold, never mode 8."""
    try:
      require(self.phase == "acquire", "cannot restart a session")
      require(
        accepted.index == -1 and isinstance(accepted.packet, bytes),
        "entry acknowledgement",
      )
      inspect(accepted.packet, self.codec, None)
      require(len(frames) == 25, "need current 25-frame stationary window")
      require(
        type(accepted.accepted_ns) is int
        and accepted.accepted_ns > 0
        and 0 <= frames[-1].sample_ns - accepted.accepted_ns < 30_000_000,
        "no fresh confirmed control target at handover",
      )
      # Check the interval and stream content of every historical pair.
      # Only the latest pair must still be fresh for the first evaluation.
      for index, fb in enumerate(frames):
        if index:
          acquired(fb, max(fb.imu_ns, fb.sample_ns), frames[index - 1])
        else:
          acquired(fb, max(fb.imu_ns, fb.sample_ns), None)
        sdk_gains(fb.joints)
        q, _, _, _ = self.codec.decode(fb.joints, fb.imu)
        self.recent.append(q)
      self.last_feedback = frames[-2]
      self.last_q = self.recent[-2].copy()
      self.recent.pop()
      self.phase = "tracking"
      return self._next(frames[-1], accepted)
    except Exception:
      self.pending = None
      self.phase = "fault"
      raise

  def advance(self, feedback, accepted):
    """Consume a fresh measurement and the previous acceptance exactly once."""
    try:
      require(self.phase == "tracking" and self.pending is not None, "inactive session")
      require(
        isinstance(accepted.packet, bytes)
        and accepted.index == self.pending.index
        and accepted.packet == self.pending.packet,
        "previous packet was not accepted exactly",
      )
      require(
        type(accepted.accepted_ns) is int
        and self.pending.proposed_ns
        <= accepted.accepted_ns
        < self.pending.valid_until_ns
        and accepted.accepted_ns <= feedback.sample_ns,
        "late or out-of-order acceptance",
      )
      return self._next(feedback, accepted)
    except Exception:
      self.pending = None
      self.phase = "fault"
      raise

  def _next(self, fb, accepted):
    v = self._feedback(fb)
    prior = inspect(accepted.packet, self.codec, None)
    t = self.index
    if t in self.cuts or t == self.count:
      settled = return_stats(self.recent, self.home, v)
      require(settled["settled"], "unsettled measured boundary")
      if t:
        self.returns.append(dict(end_frame=t, **settled))
      if t == self.count:
        # No reset packet. Support remains with the control owner.
        self.pending = None
        self.phase = "returned"
        return None
      self.controller = self.controllers[t]
      self.controller.handover = prior.copy()
      prev = np.zeros(30)
    else:
      prev = (prior - self.codec.rest) / self.codec.scale
    _, packet = self.controller.step(
      fb.joints,
      fb.imu,
      sample_ns=fb.sample_ns,
      imu_ns=fb.imu_ns,
      now_ns=time.monotonic_ns(),
      previous_action=prev,
    )
    proposed = inspect(packet, self.codec, prior)
    if t in self.cuts:
      require(np.max(abs(proposed - prior)) <= 1e-6, "loaded target discontinuity")
      packet = accepted.packet
    deadline = min(fb.sample_ns, fb.imu_ns) + 14_000_000
    proposed_ns = time.monotonic_ns()
    require(proposed_ns < deadline, "expired proposal")
    self.pending = Proposal(t, packet, proposed_ns, deadline)
    self.index += 1
    return self.pending

  def stop(self):
    """Revoke this policy's local proposals. This is not a drive stop."""
    self.pending = None
    self.phase = "stopped"
