"""Operator/board protocol regression. No robot or ROS access."""

from types import SimpleNamespace as Msg

import numpy as np
import pytest

from k2.simple import deploy
from k2.simple import lift_board as board
from k2.simple.lift_limits import AXES, RADIUS, SPAN, validate_step
from k2.simple.lift_policy import FOLDER, Actor


@pytest.mark.parametrize(
  "step",
  [[0.05, 0], [0, 0], [np.nan, 0.01], [0.01, -0.01], [-0.01, 0], [0.01], [1, 0, 0]],
)
def test_boundaries(step):
  with pytest.raises(RuntimeError):
    validate_step(np.zeros(2), step, np.zeros(2), "lift")


def test_projection_from_stopped_positions():
  if not FOLDER.exists():
    pytest.skip("requires the private ONNX checkpoint")
  from k2.simple.preview_lift import plan

  a = Actor()
  up = plan(a, "lift", a.stand)
  for q in up[1:]:
    back = plan(a, "lower", q)
    assert np.max(abs(back[-1] - a.stand)) < 0.0021
    assert np.linalg.norm(np.diff(back[:, AXES], axis=0), axis=1).max() <= RADIUS + 1e-8
  invalid = np.tile(a.stand, (10, 1))
  invalid[3, 16] = np.nan
  with pytest.raises(RuntimeError):
    a.predict(invalid, a.stand, "lift")


@pytest.mark.parametrize(
  "mode",
  [
    "check",
    "stop_wait",
    "stop_grant",
    "stop_after_one",
    "bad_goal",
    "lost",
    "timeout",
    "failed",
    "normal",
    "return",
  ],
)
def test_one_task_per_grant(monkeypatch, mode):
  names = [f"axis{i}" for i in range(30)]
  home = np.zeros(30)
  pose = home.copy()
  if mode == "return":
    pose[AXES] = SPAN
  direction = "lower" if mode == "return" else "lift"
  calls = []
  monkeypatch.setattr(board.sdk, "endpoints", lambda _: (names, home, None))
  monkeypatch.setattr(board.sdk, "arm_deg", lambda n, q: np.degrees(q[16:23]).tolist())
  monkeypatch.setattr(board, "time", Msg(sleep=lambda *_: None))
  monkeypatch.setattr(board, "current_pose", lambda *_: pose.copy())
  monkeypatch.setattr(board, "snapshot", lambda *_: np.tile(pose, (10, 1)))
  monkeypatch.setattr(board, "fk", lambda robot, n, q: np.r_[q[AXES] * 0.55, 0])

  def ask(kind, timeout, **data):
    if kind == "ready":
      if mode == "stop_wait":
        raise board.Stop()
      return {"start": True}
    if kind == "pose":
      if calls.count("task") and mode == "stop_after_one":
        raise board.Stop()
      diff = home[AXES] + (0 if mode == "return" else SPAN) - pose[AXES]
      if mode == "bad_goal":
        return {"goal": [0.28, 0.1]}
      return {"goal": pose[AXES] + diff * min(1, 0.022 / np.linalg.norm(diff))}
    assert kind == "grant" and data["segment"] == calls.count("task")
    if mode == "stop_grant":
      raise board.Stop()
    calls.append("grant")
    return {"permit": True}

  monkeypatch.setattr(board, "ask", ask)

  def task(side, angles, **opts):
    assert side == "left" and opts["detect_mode"] == "collision_stop"
    assert calls[-1] == "grant"
    assert np.allclose(np.delete(angles, [0, 3]), 0)
    calls.append("task")

    def wait(timeout_s):
      if mode == "timeout":
        raise TimeoutError()
      pose[16:23] = np.radians(angles)
      return Msg(phase="FAILED" if mode == "failed" else "SUCCEEDED", error_code=0)

    return Msg(wait=wait, request_id="fake")

  robot = Msg(
    api_version=lambda: Msg(major=2, minor=12, server_instance_id="abc"),
    stream_joints=lambda *_: None,
    stream_actuators=lambda *_: None,
    acquire_control=lambda **kw: calls.append("lease"),
    control_lease_active=lambda: mode != "lost",
    move_arm=task,
  )

  def run():
    board.execute(robot, "abc", direction, mode == "check")

  if mode.startswith("stop"):
    with pytest.raises(board.Stop):
      run()
  elif mode in ("timeout", "failed", "bad_goal", "lost"):
    with pytest.raises((RuntimeError, TimeoutError)):
      run()
  else:
    run()
  if mode in ("check", "stop_wait"):
    assert not calls
  if mode in ("normal", "return"):
    assert calls.count("task") == 17
    assert calls == ["lease"] + ["grant", "task"] * 17
  elif mode in ("failed", "timeout", "stop_after_one"):
    assert calls == ["lease", "grant", "task"]
  else:
    assert "task" not in calls


def test_shadow_cases_never_select_an_arm_writer(monkeypatch):
  commands = []

  def capture(host, command, **kw):
    commands.append(command)
    return b""

  monkeypatch.setattr(deploy, "remote", capture)
  for case in ("lift", "dance", "jog"):
    deploy.shadow("graded-030000-32d08fa8c17a", case)
    assert f'shadow.run(Path.cwd(), "{case}", True)' in commands[-1]
    assert "operator" not in commands[-1]
  with pytest.raises(ValueError):
    deploy.shadow("graded-030000-32d08fa8c17a", "lift ; bad")
  assert len(commands) == 3
