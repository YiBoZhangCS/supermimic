"""Offline-only commissioning tests. No ROS, command IPC or sudo."""

import struct
from pathlib import Path

import numpy as np
import pytest

from k2.simple.online import simulate_packets
from k2.simple.physical import cycle
from k2.simple.position_policy import CAP, MOVED, SLEW, PositionPolicy, targets

ROOT = Path(__file__).resolve().parents[4] / "runtime/simple-1222/compact-30000/v2"


class Clock:
  def __init__(self):
    self.t = 10**9
    self.stopped = False

  def __call__(self):
    return self.t

  def is_set(self):
    return self.stopped

  def wait(self, s):
    self.t += round(s * 1e9)


class Feedback:
  def __init__(self, policy, clock):
    self.clock = clock
    self.order = policy.codec.order
    self.start = policy.home[self.order]
    self.q = self.start.copy()
    self.observed = self.start.copy()
    self.history = []
    self.inject = None

  def read(self):
    q = np.empty(30)
    q[self.order] = self.observed
    s, i = simulate_packets(
      q, np.zeros(30), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), self.order
    )
    m = np.zeros((28, 6), dtype="<f4")
    m[:, 0] = 8
    m[:, 2] = self.q[:28]
    if self.inject == "mode":
      m[1, 0] = 9
    if self.inject == "race" and self.history:
      m[1, 2] += 0.001
    cmd = m.tobytes() + struct.pack("<idddd", 3, 0.0, 500.0, 0.0, 500.0)
    return self.clock(), s, i, cmd

  def apply(self, stamp, health, goal):
    if self.history:
      assert np.all(abs(goal - self.history[-1]) <= 0.02 * SLEW + 1e-8)
    assert np.all((goal >= 0) & (goal <= CAP))
    self.q = targets(self.start, goal)
    self.history.append(goal.copy())
    if self.inject != "no-motion":
      self.observed += 0.7 * (self.q - self.observed)
    if self.inject == "stop" and len(self.history) == 80:
      self.clock.stopped = True


@pytest.mark.skipif(
  not (ROOT / "manifest.json").is_file(), reason="requires selected 30k actor"
)
@pytest.mark.parametrize("case", ["bend", "alternate"])
def test_approach_and_return(case):
  actor = PositionPolicy(ROOT, case)
  clock = Clock()
  g = Feedback(actor, clock)
  report = cycle(actor, g, clock, clock, [], clock)
  assert report["home_error"] < 0.003
  assert np.all(g.history[0] == 0) and np.all(g.history[-1] == 0)
  assert np.max(abs(g.observed - g.start)) < 0.003
  assert all(np.array(report["peak_rad"])[MOVED] > 0.005)
  rest = np.delete(report["peak_rad"], MOVED)
  assert not np.any(rest)
  print(case, report["frames"], np.asarray(report["peak_rad"])[MOVED].round(4))


@pytest.mark.skipif(
  not (ROOT / "manifest.json").is_file(), reason="requires selected 30k actor"
)
@pytest.mark.parametrize("inject", ["mode", "race", "stop", "no-motion", "monitor"])
def test_no_blind_retry(inject):
  actor = PositionPolicy(ROOT, "bend")
  clock = Clock()
  g = Feedback(actor, clock)
  g.inject = inject

  def watch():
    if inject == "monitor" and len(g.history) == 60:
      raise RuntimeError("lost monitor")
    return clock()

  with pytest.raises(RuntimeError):
    cycle(actor, g, watch, clock, [], clock)
  if inject != "no-motion":
    assert len(g.history) == {"mode": 0, "race": 1, "stop": 80, "monitor": 60}[inject]


@pytest.mark.skipif(
  not (ROOT / "manifest.json").is_file(), reason="requires selected 30k actor"
)
@pytest.mark.parametrize("misses", [(87,), (87, 88)])
def test_no_late_target(misses):
  policy = PositionPolicy(ROOT, "bend")
  clock = Clock()
  g = Feedback(policy, clock)
  invoke = policy.step
  lost = []

  def step(*args):
    ret = invoke(*args)
    if len(g.history) + len(lost) in misses:
      clock.t += 17_500_000
    return ret

  policy.step = step

  def discard(stamp, health):
    assert clock() - stamp == 17_500_000
    lost.append(len(g.history))

  g.discard = discard
  if len(misses) == 1:
    result = cycle(policy, g, clock, clock, [], clock)
    assert result["discarded"] == [87] and np.max(abs(g.observed - g.start)) < 0.003
  else:
    with pytest.raises(RuntimeError, match="inference timeout"):
      cycle(policy, g, clock, clock, [], clock)
    assert len(g.history) == 87
  assert lost == [87]


def test_stale_terminal(tmp_path):
  import time

  from k2.simple.presence import recent

  p = tmp_path / "presence"
  with p.open("wb+") as f:
    with pytest.raises(RuntimeError):
      recent(f)
    f.write(struct.pack("<q", time.monotonic_ns() - 210_000_000))
    f.flush()
    with pytest.raises(RuntimeError):
      recent(f)
    f.seek(0)
    f.write(struct.pack("<q", time.monotonic_ns()))
    f.flush()
    recent(f)


@pytest.mark.skipif(
  not (ROOT / "manifest.json").is_file(), reason="requires selected 30k actor"
)
def test_ground_pair_keeps_26_goals():
  from k2.simple.position_policy import PAIR_CAP

  actor = PositionPolicy(ROOT, "pair")
  clock = Clock()
  g = Feedback(actor, clock)
  result = cycle(actor, g, clock, clock, [], clock)
  assert not np.any(np.delete(result["peak_rad"], [12, 15, 19, 22]))
  assert np.all(np.max(g.history, axis=0) <= PAIR_CAP)
  assert not np.any(g.history[-1]) and result["home_error"] < 0.003
  assert min(np.array(result["peak_rad"])[[12, 15, 19, 22]]) > 0.008
