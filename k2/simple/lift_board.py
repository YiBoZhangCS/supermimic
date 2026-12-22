"""Orin STAND task gate. No policy files, mode changes or joystick mapping here."""

import argparse
import contextlib
import io
import json
import secrets
import select
import sys
import time
from collections import deque

import numpy as np

if __package__:
  from k2.simple import arm_trial as sdk
  from k2.simple.lift_limits import (
    AXES,
    EPS,
    MAX_SEGMENTS,
    SPAN,
    TRACK,
    require,
    validate_step,
    within,
  )
else:
  import arm_trial as sdk
  from lift_limits import (
    AXES,
    EPS,
    MAX_SEGMENTS,
    SPAN,
    TRACK,
    require,
    validate_step,
    within,
  )


class Stop(Exception):
  pass


def ask(kind, timeout, **data):
  # One challenge per phase. An old grant cannot authorize another waypoint.
  token = secrets.token_hex(16)
  start = time.monotonic()
  print(
    "@" + json.dumps(dict(kind=kind, token=token, **data), allow_nan=False), flush=True
  )
  if not select.select([sys.stdin], [], [], timeout)[0]:
    raise Stop("link timed out")
  line = sys.stdin.buffer.readline(2048)
  if not line:
    raise Stop("operator stopped or link closed")
  obj = json.loads(line)
  require(
    obj["token"] == token and time.monotonic() - start < timeout,
    "late or invalid response",
  )
  return obj


def snapshot(robot, streams, names, expected, identity):
  joint, motors = (tuple(s) for s in streams)
  # Verify exactly the samples sent to the actor, including the 28 drive codes.
  with contextlib.redirect_stdout(io.StringIO()):
    sdk.verify(robot, (joint, motors), names, expected, identity)
  samples = [msg for _, msg in joint[-20:]]
  span = sdk.sample_ns(samples[-1]) - sdk.sample_ns(samples[0])
  require(160_000_000 < span < 225_000_000, "unexpected sample rate")
  rows = []
  for msg in samples[1::2]:
    q = {v.axis_name: v.value for v in msg.measured}
    rows.append([q[n] for n in names])
  rows = np.asarray(rows)
  require(np.max(abs(rows[-1] - expected)) <= TRACK, "tracking error")
  return rows


def current_pose(robot, streams, names, stand, identity):
  rows = sdk.window(streams[0], time.monotonic())
  measured = {v.axis_name: v.value for v in rows[-1].measured}
  initial = stand.copy()
  initial[AXES] = within([measured[names[i]] for i in AXES], stand[AXES])
  snapshot(robot, streams, names, initial, identity)
  return initial


def fk(robot, names, q):
  result = robot.fk("left", sdk.arm_deg(names, q), timeout_s=3)
  require(
    result.success and result.workable and np.isfinite(result.position_m).all(),
    "FK failed",
  )
  return np.asarray(result.position_m)


def execute(robot, identity, direction, check_only):
  names, stand, _ = sdk.endpoints(sdk.ROOT)
  home = stand[AXES]
  end = home + (SPAN if direction == "lift" else 0)
  v = robot.api_version()
  require(
    (v.major, v.minor) == (2, 12) and v.server_instance_id == identity,
    "unreviewed robot",
  )
  streams = deque(maxlen=80), deque(maxlen=80)
  robot.stream_joints(lambda m: streams[0].append((time.monotonic(), m)))
  robot.stream_actuators(lambda m: streams[1].append((time.monotonic(), m)))
  time.sleep(0.65)
  last = current_pose(robot, streams, names, stand, identity)
  print(
    "STAND verified, 28 drive codes clear. Left shoulder/elbow °",
    np.degrees(last[AXES]).round(3).tolist(),
    flush=True,
  )
  if direction == "lift":
    require(
      np.all(abs(last[AXES] - home) < TRACK),
      "lift must start at STAND home, use lower for a partial pose",
    )
  elif np.max(abs(last[AXES] - home)) <= EPS:
    print("Already at home. No movement.", flush=True)
    return
  dest = stand.copy()
  dest[AXES] = end
  anchor = fk(robot, names, stand)
  distances = [
    float(np.linalg.norm(fk(robot, names, q) - anchor))
    for q in np.linspace(last, dest, 7)
  ]
  require(max(distances) < 0.245, "unexpected FK envelope")
  print("FK maximum planned tip offset cm", round(100 * max(distances), 2), flush=True)
  if not check_only:
    snapshot(robot, streams, names, last, identity)
    require(ask("ready", 60, direction=direction).get("start") is True, "missing W")
    snapshot(robot, streams, names, last, identity)
    robot.acquire_control(timeout_s=2)
    time.sleep(0.35)
  for segment in range(MAX_SEGMENTS):
    h = snapshot(robot, streams, names, last, identity)
    now = h[-1, AXES]
    if np.max(abs(now - end)) <= EPS:
      print("Endpoint verified. Remains in STAND.", flush=True)
      return
    proposal = ask(
      "pose",
      0.6,
      history=h.tolist(),
      last=last.tolist(),
      names=names,
      direction=direction,
    )
    goal = validate_step(now, proposal["goal"], home, direction)
    target = stand.copy()
    target[AXES] = goal
    start_tip = fk(robot, names, last)
    tip = fk(robot, names, target)
    require(
      np.linalg.norm(tip - anchor) < 0.245 and np.linalg.norm(tip - start_tip) < 0.021,
      "unexpected FK step",
    )
    if check_only:
      print(
        "CHECK ONLY. Real state, live ONNX and FK. No lease or movement.", flush=True
      )
      return
    snapshot(robot, streams, names, last, identity)
    require(robot.control_lease_active(), "lost control lease")
    require(
      ask("grant", 0.25, segment=segment).get("permit") is True, "no fresh permit"
    )
    # Recheck after the round trip. Submit exactly one non-cancellable SDK task.
    latest = snapshot(robot, streams, names, last, identity)[-1, AXES]
    require(
      np.max(abs(latest - now)) < 0.001 and robot.control_lease_active(),
      "pose or lease changed",
    )
    task = robot.move_arm(
      "left",
      sdk.arm_deg(names, target),
      motion_type="AbsJoint",
      feedrate=0.05,
      detect_mode="collision_stop",
      submit_timeout_s=3,
    )
    print("Submitted", segment + 1, task.request_id, flush=True)
    status = task.wait(timeout_s=20)
    require(
      status.phase == "SUCCEEDED" and status.error_code == 0,
      "task outcome " + status.phase,
    )
    time.sleep(0.5)
    snapshot(robot, streams, names, target, identity)
    print("Verified", segment + 1, np.round(np.degrees(goal), 2).tolist(), flush=True)
    last = target
  raise RuntimeError("segment budget reached, inspect before any further task")


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("direction", choices=("lift", "lower"))
  p.add_argument("--operator", action="store_true")
  args = p.parse_args()
  ip, identity = (sdk.ROOT / "robot.local").read_text().split()
  from kpl_control_sdk import Robot

  with Robot.connect(robot_ip=ip, exclusive=False) as robot:
    try:
      execute(robot, identity, args.direction, not args.operator)
    except Stop as e:
      print("No further commands.", e, flush=True)
      if not args.operator:
        raise
    finally:
      sdk.finish(robot)
  print("ROS closed", flush=True)


if __name__ == "__main__":
  main()
