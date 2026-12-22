"""Offline tests only. No SDK import, ROS or device connection."""

import contextlib
import sys
from types import SimpleNamespace as Msg

import numpy as np
import pytest

from k2.simple import arm_trial as trial
from k2.simple.bridge import WIRE


def streams():
  joints, motors = [], []
  for i in range(20):
    stamp = Msg(sec=10, nanosec=i * 10_000_000)
    joints.append(
      (
        10 + i / 100,
        Msg(
          stamp=stamp,
          joint_names=WIRE,
          measured=[Msg(axis_name=n, valid=True, value=0.0) for n in WIRE],
        ),
      )
    )
    motors.append(
      (
        10 + i / 100,
        Msg(
          stamp=stamp,
          axis_indices=range(28),
          drive_fault_valid=[True] * 28,
          drive_fault_codes=[0] * 28,
        ),
      )
    )
  return joints, motors


@pytest.fixture
def robot(monkeypatch):
  monkeypatch.setattr(trial.time, "monotonic", lambda: 10.2)
  monkeypatch.setattr(trial.time, "sleep", lambda _: None)
  s = Msg(
    actual_state="STAND",
    locomotion_state="STAND",
    target_state="",
    fault_code=0,
    blocked_reason="",
    server_instance_id="abc",
    robot_model="k2",
    supported_task_types=["single_arm_control"],
    major=2,
    minor=12,
  )
  return Msg(
    get_state=lambda: s,
    observe=lambda: s,
    capabilities=lambda: s,
    api_version=lambda: s,
  )


@pytest.mark.parametrize(
  "cause",
  [
    "control",
    "target",
    "fault",
    "valid",
    "missing",
    "duplicate",
    "nan",
    "stale",
    "stuck",
    "pose",
    "moving",
    "identity",
    "skew",
  ],
)
def test_refuse_feedback(robot, cause):
  joints, motors = streams()
  state = robot.get_state()
  j, m = joints[-1][1], motors[-1][1]
  if cause == "control":
    state.actual_state = "SIMPLE"
  elif cause == "target":
    state.target_state = "SIT"
  elif cause == "fault":
    m.drive_fault_codes[10] = 1
  elif cause == "valid":
    m.drive_fault_valid[0] = False
  elif cause == "missing":
    j.measured.pop()
  elif cause == "duplicate":
    j.measured[3].axis_name = j.measured[2].axis_name
  elif cause == "nan":
    j.measured[3].value = np.nan
  elif cause == "stale":
    joints[-1] = (9, j)
  elif cause == "stuck":
    j.stamp = joints[-2][1].stamp
  elif cause == "pose":
    for _, row in joints:
      row.measured[13].value = 0.085
  elif cause == "moving":
    j.measured[3].value = 0.004
  elif cause == "identity":
    state.server_instance_id = "other"
  elif cause == "skew":
    for _, row in joints:
      row.stamp = Msg(sec=11, nanosec=row.stamp.nanosec)
  with pytest.raises(RuntimeError):
    trial.verify(robot, (joints, motors), WIRE, np.zeros(30), "abc")


def test_refuse_unpinned_clip(tmp_path):
  (tmp_path / "hold.npz").write_bytes(b"changed")
  with pytest.raises(RuntimeError, match="unexpected step"):
    trial.endpoints(tmp_path)


@pytest.mark.parametrize(
  "mode",
  ["preview", "decline", "lost", "timeout", "fault", "unchanged", "out", "return"],
)
def test_one_task_at_most(robot, mode, monkeypatch):
  plan = (WIRE, np.zeros(30), np.zeros(30))
  plan[2][[12, 15]] = [0.085, 0.047342]
  direction = "return" if mode == "return" else "out"
  target = plan[1 if direction == "return" else 2]
  log = []

  def verify(*args):
    log.append("verify")
    if "submit" in log:
      np.testing.assert_equal(args[-2], target)
      if mode == "unchanged":
        raise RuntimeError("no movement")

  monkeypatch.setattr(trial, "verify", verify)
  monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
  monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
  monkeypatch.setattr(
    "builtins.input",
    lambda _: "" if mode == "decline" else "K2 LEFT " + direction.upper(),
  )
  robot.fk = lambda side, angles, **kw: Msg(
    success=True, workable=True, position_m=[np.radians(angles[0]) * 0.71, 0, 0]
  )
  robot.stream_joints = robot.stream_actuators = lambda _: contextlib.nullcontext()

  def lease(**kw):
    log.append("lease")
    if mode == "lost":
      raise RuntimeError("busy")

  def wait(**kw):
    log.append("wait")
    if mode == "timeout":
      raise TimeoutError()
    return Msg(
      phase="FAILED" if mode == "fault" else "SUCCEEDED", error_code=0, error_message=""
    )

  def move(side, angles, **kw):
    log.append("submit")
    assert side == "left" and kw["detect_mode"] == "collision_stop"
    assert kw["motion_type"] == "AbsJoint" and kw["feedrate"] == 0.05
    np.testing.assert_allclose(angles, np.degrees(target[12:19]))
    return Msg(task_id="test", request_id="test", wait=wait)

  robot.acquire_control, robot.move_arm = lease, move
  if mode in ("preview", "out", "return"):
    trial.run(robot, "abc", plan, direction, mode != "preview")
  else:
    with pytest.raises((RuntimeError, TimeoutError)):
      trial.run(robot, "abc", plan, direction, True)
  if mode in ("decline", "preview"):
    assert log == ["verify"]
  elif mode == "lost":
    assert log == ["verify", "verify", "lease"]
  else:
    assert log[:6] == ["verify", "verify", "lease", "verify", "submit", "wait"]
    assert log.count("submit") == 1


@pytest.mark.parametrize(
  "mode", ["readonly", "released", "release_failed", "spin_failed", "timeout"]
)
def test_lease_before_spin_shutdown(robot, mode):
  calls = []

  def release(**kw):
    calls.append("release")
    if mode == "release_failed":
      raise TimeoutError()
    return None if mode == "readonly" else Msg(accepted=True)

  def shutdown(**kw):
    calls.append("stop")
    return mode != "timeout"

  def join(**kw):
    calls.append("join")

  robot.release_control = release
  robot._executor = Msg(shutdown=shutdown)
  robot._spin_thread = Msg(
    join=join, is_alive=lambda: mode != "spin_failed" and "join" not in calls
  )
  if mode in ("readonly", "released"):
    trial.finish(robot)
  else:
    with pytest.raises((RuntimeError, TimeoutError)):
      trial.finish(robot)
  assert calls == ["release", "stop", "join"]
