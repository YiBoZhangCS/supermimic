"""Ground diagnostics, motion and SDK contract. Never attaches to hardware."""

import os
import struct
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from supersonic.ik import model

from k2.simple import boot
from k2.simple.compact import foot_markers
from k2.simple.ground_readback import summarize
from k2.simple.hybrid import CASES, PD, POS, Hybrid
from k2.simple.hybrid_check import KD, KP, MODES, decode_command
from k2.simple.online import simulate_packets
from k2.simple.plant import HOME, plant
from k2.simple.whole_motion import whole_reference


@pytest.mark.parametrize(
  "fault", ["enabled", "worker", "policy", "error", "simple", "late", "short"]
)
def test_idle_only(fault):
  state = SimpleNamespace(
    control_enabled=False,
    worker_state=0,
    WORKER_DISABLED=0,
    policy_state=1,
    POLICY_STAND=1,
    error_code=0,
  )
  states = [(t, 100) for t in np.linspace(0, 1, 90)]
  rl = [(t, state) for t in np.linspace(0, 1, 10)]
  boot.idle(states, rl, 1.0)
  if fault == "enabled":
    state.control_enabled = True
  if fault == "worker":
    state.worker_state = 1
  if fault == "policy":
    state.policy_state = 0
  if fault == "error":
    state.error_code = 1
  if fault == "simple":
    states[4] = (states[4][0], 160)
  if fault == "late":
    rl = rl[:-3]
  if fault == "short":
    states = states[-10:]
  with pytest.raises(SystemExit):
    boot.idle(states, rl, 1.0)


def command(mixed=True):
  m = np.zeros((28, 6), dtype="<f4")
  m[:, 0] = MODES if mixed else 8
  if mixed:
    m[:, 4] = KP
    m[:, 5] = KD
  return m.tobytes() + struct.pack("<idddd", 3, 0, 500, 0, 500)


@pytest.mark.parametrize(
  "field", ["mode", "torque", "position", "speed", "kp", "kd", "head", "length"]
)
def test_reject_corrupted_mixed_packet(field):
  order = np.arange(30)
  b = bytearray(command())
  np.testing.assert_array_equal(decode_command(b, order), np.zeros(30))
  if field == "head":
    struct.pack_into("<i", b, 672, 0)
  elif field == "length":
    b.pop()
  else:
    j = ["mode", "torque", "position", "speed", "kp", "kd"].index(field)
    struct.pack_into("<f", b, j * 4, float("nan") if j == 2 else -1.0)
  with pytest.raises(ValueError):
    decode_command(b, order)


def test_ground_readback_detects_load_gap_and_rejects_stale_or_changed_data():
  records = []
  for i in range(410):
    a = np.zeros(142, dtype="<f4")
    a[0] = i * 0.001
    a[[15, 45]] = [-14, -20]
    records.append(
      (command(False), a.tobytes(), struct.pack("<9f", i * 0.001, *([0] * 8)))
    )
  r = summarize(records)
  assert r["motor_output"] is False
  assert r["mode8_position_commands"] == 28
  assert r["mode9_pd_commands"] == 0
  np.testing.assert_allclose(r["knee_effort_difference_lr"], [14, 20])
  with pytest.raises(ValueError):
    summarize([records[0]] * 500)
  records[0] = (command(), *records[0][1:])
  with pytest.raises(ValueError):
    summarize(records)


@pytest.mark.parametrize("name", CASES)
def test_ik_foot_pose_and_return(name):
  asset = Path(os.environ["K2_XML"])
  _, spec = plant(asset)
  x = whole_reference(spec, name, asset)
  m = model(asset)
  d = mj.MjData(m)
  feet = foot_markers(m)
  q = x["joint_pos"]
  assert np.min(np.ptp(q, axis=0)) > 0.01
  np.testing.assert_allclose(q[0], HOME, atol=1e-7)
  np.testing.assert_array_equal(q[0], q[-1])
  for t in range(0, len(q), 5):
    d.qpos[:] = np.r_[x["root_pos_w"][t], x["root_quat_w"][t], q[t]]
    mj.mj_forward(m, d)
    if t == 0:
      initial = d.geom_xpos[feet].copy()
    np.testing.assert_allclose(d.geom_xpos[feet], initial, atol=5e-7)


@pytest.mark.parametrize("name", CASES)
def test_onnx_initial_packet_and_fault_latch(name):
  w = Path(__file__).resolve().parents[4] / "runtime/simple-1222/hybrid-30000"
  if not (w / "final/support.npz").is_file():
    pytest.skip("needs local motion package")
  with np.load(w / "final/support.npz", allow_pickle=False) as gain:
    c = Hybrid(w / "raw", name, gain)
  assert len(PD) == 22 and len(POS) == 8
  np.testing.assert_array_equal(c.codec.gains[0][c.codec.order[:28]], KP)
  np.testing.assert_array_equal(c.codec.gains[1][c.codec.order[:28]], KD)
  packet = simulate_packets(
    HOME, np.zeros(30), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), c.codec.order
  )
  clock = dict(sample_ns=0, imu_ns=0, now_ns=0, previous_action=np.zeros(30))
  _, b = c.step(*packet, **clock)
  np.testing.assert_allclose(decode_command(b, c.codec.order), HOME, atol=1e-6)
  with pytest.raises(ValueError):
    c.step(*packet, **dict(clock, now_ns=20_000_000))
  with pytest.raises(RuntimeError):
    c.step(*packet, **clock)


@pytest.fixture(scope="module")
def grounded():
  w = Path(__file__).resolve().parents[4] / "runtime/simple-1222/hybrid-30000/v4"
  if not (w / "grounded/support.npz").is_file():
    pytest.skip("requires the selected 30k ground trial")
  with np.load(w / "grounded/support.npz", allow_pickle=False) as g:
    return w, dict(g)


@pytest.mark.parametrize("name", CASES)
def test_virtual_target_and_recorded_ground_packets(grounded, name, tmp_path):
  from k2.simple.hybrid_check import verify

  w, gains = grounded
  policy = Hybrid(w / "raw", name, gains)
  p = simulate_packets(
    HOME, np.zeros(30), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), policy.codec.order
  )
  _, b = policy.step(*p, sample_ns=0, imu_ns=0, now_ns=0, previous_action=np.zeros(30))
  target = decode_command(b, policy.codec.order)
  np.testing.assert_allclose(target[POS], HOME[POS], atol=1e-6)
  np.testing.assert_allclose((target - HOME)[PD], gains["offset"][PD], atol=1e-6)
  np.testing.assert_allclose(
    (target - HOME)[[3, 9]] * 200, [-17.108, -17.216], atol=0.01
  )
  (tmp_path / "trials").symlink_to(w / "grounded", target_is_directory=True)
  (tmp_path / "raw").symlink_to(w / "raw", target_is_directory=True)
  report = verify(tmp_path, name, "ground", paced=False)
  assert report["frames"] == policy.end + 200 and not report["motor_output"]
  assert report["raw_max_error"] < 1.0e-4 and report["target_max_error_rad"] < 1.0e-4


def test_balance_stop_reduces_drift(grounded):
  import json

  from supersonic.control import Drives

  from k2.simple.ground_stop import freeze
  from k2.simple.physics import scene

  w, gains = grounded
  cfg = json.loads((w / "grounded/config.json").read_text())
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  drives = Drives(cfg["drives"])
  with np.load(w / "grounded/shift_press-pd_lag_1ms.npz", allow_pickle=False) as f:
    snapshot = (f["trace"][120], f["vel"][120], f["target"][119])
  _, stale = freeze(m, drives, *snapshot)
  _, active = freeze(m, drives, *snapshot, gains=gains, latency_ms=40)
  assert stale["reason"] == "anchor_height"
  assert active["reason"] == "window_end" and active["duration_ms"] == 3000
  assert active["pelvis_max_m"] < 0.025
  assert active["last_speed_rad_s"] < 0.005
  assert active["max_target_step_rad"] <= 0.035


def test_sequence_requires_measured_settling_and_reflection_is_reversible():
  from k2.simple.ground_chain import mirror, settled

  q = np.tile(HOME, (25, 1))
  assert settled(q, HOME) and not settled(q[:-1], HOME)
  q[3, 4] += 0.004
  assert not settled(q, HOME)
  q[:, 4] = HOME[4] + 0.009
  assert not settled(q, HOME)
  np.testing.assert_array_equal(mirror(HOME), HOME)
  x = np.random.default_rng(1222).normal(size=(25, 30))
  np.testing.assert_array_equal(mirror(mirror(x)), x)


def test_guard_proposal_sequence_and_ttl():
  from k2.simple.pd_station import proposal

  class Pipe:
    def send_bytes(self, packet):
      self.sent = packet

    def poll(self, budget):
      return self.live

    def recv_bytes(self, limit):
      return struct.pack("<Q", self.frame) + command()

  pipe = Pipe()
  pipe.frame = 5
  pipe.live = True
  args = (pipe, 5, bytes(568), bytes(36), np.zeros(30), 0.1)
  assert proposal(*args) == command()
  assert len(pipe.sent) == 852
  pipe.frame = 4
  with pytest.raises(ValueError):
    proposal(*args)
  pipe.live = False
  with pytest.raises(TimeoutError):
    proposal(*args)


def test_board_trial_release_and_latched_stop(grounded, tmp_path):
  from k2.simple.pd_pack import build
  from k2.simple.pd_station import run

  w, _ = grounded
  window = w.parent / "pd-test/path"
  if not window.is_file():
    pytest.skip("needs captured stationary readback")
  out = tmp_path / "station"
  build(w.parents[1], Path(window.read_text().strip()), out)
  stats, poses, goals = run(out, "bend", "exit", 120)
  assert not stats["motor_output"] and stats["pd_axes"] == 22
  assert stats["hold_from"] == 120 and stats["hold_reason"].startswith("EOFError")
  assert stats["entry_load_fit_max"] < 0.0001
  assert len(poses) == len(goals) == 270 and stats["end_range_rad"] < 0.003
  assert stats["end_speed_rad_s"] < 0.01
  assert np.max(abs(np.diff(goals, axis=0))) < 0.035001
