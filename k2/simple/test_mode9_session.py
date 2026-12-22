"""Policy interface and SDK layout tests without a plant or device access."""

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from k2.simple import mode9_session as sm
from k2.simple.hybrid_check import KD, KP
from k2.simple.mode9_package import build

ROOT = (
  Path(__file__).resolve().parents[4] / "runtime/simple-1222/hybrid-30000/pd-2156/run-b"
)


def test_package_excludes_plant_and_captured_history(tmp_path):
  if not ROOT.exists():
    pytest.skip("needs existing board release")
  out = tmp_path / "bundle"
  build(ROOT, out)
  files = (out / "checksums").read_text().splitlines()
  names = {f.split("  ")[1] for f in files}
  assert {
    "mode9_session.py",
    "mode9_prepare.py",
    "raw/motion.onnx",
    "support.npz",
  } <= names
  assert not names.intersection(
    {"entry.bin", "body.xml", "pd_station.py", "position_gate", "physical.py"}
  )
  assert sum(s.startswith("raw/") and s.endswith(".npz") for s in names) == 8


@pytest.fixture()
def policy(monkeypatch):
  if not ROOT.exists():
    pytest.skip("needs existing board release")
  p = sm.Mode9Session(ROOT, "neutral,bend")
  assert p.controllers[0].session is p.controllers[620].session
  assert not p.controller.hist and not p.controllers[620].hist
  # A static packet tests the SDK fields, not a physical mode transition.
  packet = p.codec.encode((p.home - p.codec.rest) / p.codec.scale)
  words = np.zeros((28, 5), dtype="<f4")
  words[:, 1] = p.home[p.codec.order[:28]]
  words[:, 3] = KP
  words[:, 4] = KD
  feedback = []
  for i in range(28):
    words[0, 0] = i * 0.001
    state = words.tobytes() + bytes(8)
    imu = struct.pack("<9f", 0, 0, 9.81, 0, 0, 0, 0, 0, i * 0.00001)
    ns = (i + 1) * 20_000_000
    feedback.append(sm.Feedback(state, imu, ns, ns))
  clock = [feedback[24].sample_ns + 500_000]
  monkeypatch.setattr(sm, "time", SimpleNamespace(monotonic_ns=lambda: clock[0]))
  return p, packet, feedback, clock


def start(data):
  p, packet, samples, _ = data
  ack = sm.Acceptance(-1, packet, 499_000_000)
  proposal = p.acquire(samples[:25], ack)
  assert proposal.index == 0 and proposal.packet == packet
  return proposal


def test_hold_and_confirmation(policy):
  p, packet, samples, clock = policy
  first = start(policy)
  clock[0] += 20_000_000
  second = p.advance(samples[25], sm.Acceptance(0, packet, first.proposed_ns + 500_000))
  assert second.index == 1 and p.phase == "tracking"
  assert p.controller.previous_ns == samples[25].sample_ns
  p.stop()
  assert p.pending is None
  with pytest.raises(ValueError, match="inactive"):
    p.advance(samples[26], sm.Acceptance(1, second.packet, second.proposed_ns + 1))


@pytest.mark.parametrize(
  "fault", ["position", "moving", "stale", "gain", "repeated", "short", "imu"]
)
def test_entry_failures(policy, fault):
  p, packet, samples, clock = policy
  if fault == "position":
    packet = struct.pack("<f", 8.0) + packet[4:]
  if fault == "stale":
    clock[0] += 20_000_000
  if fault == "repeated":
    samples[20] = samples[19]
  if fault == "short":
    samples = samples[:24]
  if fault in ("moving", "gain", "imu"):
    fb = samples[7]
    data = bytearray(fb.joints)
    imu = fb.imu
    if fault == "imu":
      imu = struct.pack("<f", float("nan")) + imu[4:]
    else:
      struct.pack_into("<f", data, 4 if fault == "moving" else 12, 1.0)
    samples[7] = sm.Feedback(bytes(data), imu, fb.sample_ns, fb.imu_ns)
  with pytest.raises(ValueError):
    p.acquire(samples[:25], sm.Acceptance(-1, packet, 499_000_000))
  assert p.phase == "fault" and p.pending is None and p.index == 0


@pytest.mark.parametrize("fault", ["late", "early", "wrong_id", "command", "old_state"])
def test_previous_ack_required(policy, fault):
  p, packet, samples, clock = policy
  proposal = start(policy)
  clock[0] += 20_000_000
  accepted = proposal.proposed_ns + 1
  if fault == "late":
    accepted = proposal.valid_until_ns
  if fault == "early":
    accepted = proposal.proposed_ns - 1
  if fault == "command":
    packet = packet[:-1] + bytes(1)
  ack = sm.Acceptance(1 if fault == "wrong_id" else 0, packet, accepted)
  with pytest.raises(ValueError):
    p.advance(samples[24 if fault == "old_state" else 25], ack)
  assert p.phase == "fault" and p.pending is None and p.index == 1


def test_outdated_entry_is_rejected(policy):
  p, packet, samples, _ = policy
  with pytest.raises(ValueError, match="fresh confirmed"):
    p.acquire(samples[:25], sm.Acceptance(-1, packet, samples[0].sample_ns))
  assert p.phase == "fault" and p.pending is None
