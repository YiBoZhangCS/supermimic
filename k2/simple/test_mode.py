"""Check operator preconditions offline without importing ROS or issuing commands."""

from types import SimpleNamespace

import pytest

from k2.simple import mode
from k2.simple.bridge import WIRE


def samples(state):
  times = [10 - 0.01 * i for i in reversed(range(40))]
  states = [(t, state) for t in times]
  poses = [
    (t, SimpleNamespace(name=list(WIRE), position=list(mode.HOME))) for t in times
  ]
  return states, poses


@pytest.mark.parametrize("state", [mode.STAND, mode.SIMPLE])
def test_start_pose(monkeypatch, state):
  monkeypatch.setattr(mode.time, "monotonic", lambda: 10)
  states, poses = samples(state)
  mode.confirm_samples(states, poses, state)
  poses[-1][1].position[12] += 0.085
  mode.confirm_samples(states, poses)  # Read-only status can show a raised arm.
  with pytest.raises(SystemExit):
    mode.confirm_samples(states, poses, state)


@pytest.mark.parametrize(
  "fault", ["short", "mode", "transition", "stale", "names", "moving", "nan", "burst"]
)
def test_reject_bad_feedback(monkeypatch, fault):
  monkeypatch.setattr(mode.time, "monotonic", lambda: 10)
  states, poses = samples(mode.STAND)
  if fault == "short":
    poses = poses[:10]
  if fault == "mode":
    states, poses = samples(mode.SIMPLE)
  if fault == "transition":
    states[-2] = (9.99, 101)
  if fault == "stale":
    monkeypatch.setattr(mode.time, "monotonic", lambda: 12)
  if fault == "names":
    poses[-5][1].name.reverse()
  if fault == "moving":
    poses[-3][1].position[10] += 0.005
  if fault == "nan":
    poses[-1][1].position[5] = float("nan")
  if fault == "burst":
    states = [(10, mode.STAND)] * 30
  with pytest.raises(SystemExit):
    mode.confirm_samples(states, poses, mode.STAND)


@pytest.mark.parametrize(
  "action,source,target", [("simple", 100, 160), ("stand", 160, 100)]
)
@pytest.mark.parametrize("case", ["accept", "decline", "mismatch", "stuck", "already"])
def test_operator_mode_mock(monkeypatch, action, source, target, case):
  """Simulate service acceptance while reported state remains the previous one."""
  import sys
  from types import SimpleNamespace as NS

  now = [0.0]
  state = [target if case == "already" else source]
  calls = []
  callbacks = {}

  class Request:
    SET_TARGET = 1

  def send(req):
    calls.append(req)
    assert req.target_state == target and req.operation_kind == 1
    if case != "stuck":
      state[0] = target
    reply = NS(
      accepted=True,
      actual_state=source,
      request_id="bad" if case == "mismatch" else req.request_id,
    )
    return NS(done=lambda: True, result=lambda: reply)

  def spin(node, timeout_sec):
    now[0] += 0.01
    callbacks["cur_state"](NS(data=state[0]))
    callbacks["full_body_joint_states"](NS(name=WIRE, position=mode.HOME))

  def subscribe(kind, topic, cb, qos):
    callbacks[topic.split("/")[-1]] = cb

  for name, mod in {
    "rclpy": NS(spin_once=spin),
    "rclpy.qos": NS(qos_profile_sensor_data=None),
    "kpl_control_core_msgs.srv": NS(CoreState=NS(Request=Request)),
    "std_msgs.msg": NS(Int32=int),
    "sensor_msgs.msg": NS(JointState=object),
  }.items():
    monkeypatch.setitem(sys.modules, name, mod)
  client = NS(wait_for_service=lambda timeout_sec: True, call_async=send)
  node = NS(create_subscription=subscribe, create_client=lambda *_: client)
  monkeypatch.setattr(mode, "time", NS(monotonic=lambda: now[0]))
  monkeypatch.setattr(mode, "preflight", lambda: None)
  monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
  monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
  monkeypatch.setattr(
    "builtins.input", lambda _: "" if case == "decline" else "K2 " + action.upper()
  )
  if case in ("accept", "already"):
    mode.command(node, action)
  else:
    with pytest.raises(SystemExit):
      mode.command(node, action)
  assert len(calls) == (0 if case in ("decline", "already") else 1)


def test_paused_arm_reports_recovery(monkeypatch, capsys):
  monkeypatch.setattr(mode.time, "monotonic", lambda: 10)
  states, poses = samples(mode.STAND)
  for _, pose in poses:
    pose.position[12] = 0.236
    pose.position[15] = 0.263
  assert mode.confirm_samples(states, poses) == mode.STAND
  output = capsys.readouterr().out
  assert "left_shoulder_pitch" in output and "left_elbow_pitch" in output
  assert "./k2.sh home" in output
  with pytest.raises(SystemExit):
    mode.confirm_samples(states, poses, mode.STAND)
  for _, pose in poses:
    pose.position[3] += 0.1
  capsys.readouterr()
  mode.confirm_samples(states, poses)
  assert "./k2.sh home" not in capsys.readouterr().out
