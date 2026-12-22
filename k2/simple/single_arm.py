"""One vendor STAND move. No queued waypoints, mid-task cancellation or retries."""

import argparse
import hashlib
import io
import sys
import time
from collections import deque

import numpy as np

if __package__:
  from k2.simple import arm_trial as arm
  from k2.simple.lift_limits import AXES, SPAN, require, within
else:
  import arm_trial as arm
  from lift_limits import AXES, SPAN, require, within


def endpoint(folder, home):
  blob = (folder / "arm-plan.npy").read_bytes()
  require(
    hashlib.sha256(blob).hexdigest()
    == "cb4d10e685041f38a6e3b1257635a2e0a72cfab53f16f836a999a313290c03b5",
    "unexpected ONNX plan",
  )
  plan = np.load(io.BytesIO(blob), allow_pickle=False)
  dest = home.copy()
  dest[AXES] = within(plan[-1, AXES], home[AXES])
  require(np.allclose(dest[AXES], home[AXES] + SPAN, atol=0.002), "unexpected endpoint")
  return dest


def settle(robot, streams, names, goal, identity, timeout=3.0):
  """Wait for complete stable windows without issuing any motion or relaxing limits."""
  deadline = time.monotonic() + timeout
  warned = False
  while True:
    joint, motor = (tuple(s) for s in streams)
    try:
      arm.verify(robot, (joint, motor), names, goal, identity)
      return
    except RuntimeError as exc:
      why = str(exc)
      if not (
        why == "invalid or moving joint" or why.startswith("wrong start or end pose")
      ):
        raise
      values = np.array([[v.value for v in msg.measured] for _, msg in joint[-20:]])
      if not np.isfinite(values).all():
        raise
      spread = np.ptp(values, axis=0)
      i = int(spread.argmax())
      if not warned:
        print(
          f"等待稳定反馈，波动最大轴 {joint[-1][1].joint_names[i]}，幅度 {spread[i]:.5f} rad",
          flush=True,
        )
        warned = True
      if time.monotonic() >= deadline:
        i = int(np.ptp(values, axis=0).argmax())
        raise RuntimeError(
          f"反馈未稳定或未到位。{why}，波动最大轴 {joint[-1][1].joint_names[i]}，幅度 {np.ptp(values[:, i]):.5f} rad，勿重发"
        ) from exc
      time.sleep(0.05)


def run(robot, identity, direction, execute):
  names, home, _ = arm.endpoints(arm.ROOT)
  goal = home if direction == "home" else endpoint(arm.ROOT, home)
  v = robot.api_version()
  require(
    (v.major, v.minor) == (2, 12) and v.server_instance_id == identity,
    "unexpected API/robot",
  )
  streams = deque(maxlen=80), deque(maxlen=80)
  robot.stream_joints(lambda m: streams[0].append((time.monotonic(), m)))
  robot.stream_actuators(lambda m: streams[1].append((time.monotonic(), m)))
  time.sleep(0.65)
  msg = arm.window(streams[0], time.monotonic())[-1]
  byname = {v.axis_name: v.value for v in msg.measured}
  start = home.copy()
  start[AXES] = within([byname[names[i]] for i in AXES], home[AXES])
  settle(robot, streams, names, start, identity)
  if np.max(abs(start - goal)) < 0.002:
    settle(robot, streams, names, goal, identity)
    print("已经到位，未请求运动。")
    return
  if direction == "lift":
    require(np.max(abs(start - home)) < 0.0025, "请先回收到初始站姿")

  def fk(q):
    r = robot.fk("left", arm.arm_deg(names, q), timeout_s=3)
    require(r.success and r.workable and np.isfinite(r.position_m).all(), "FK failed")
    return np.array(r.position_m)

  anchor = fk(home)
  points = np.array([fk(q) for q in np.linspace(start, goal, 17)])
  require(
    np.max(np.linalg.norm(points - anchor, axis=1)) < 0.245, "unexpected FK envelope"
  )
  print(
    "左肩、肘目标角",
    np.degrees(goal[AXES]).round(3).tolist(),
    "预计手端位移 cm",
    round(float(np.linalg.norm(points[0] - points[-1]) * 100), 2),
    flush=True,
  )
  settle(robot, streams, names, start, identity)
  if not execute:
    print("CHECK ONLY. 未申请租约，未下发运动。")
    return
  require(sys.stdin.isatty() and sys.stdout.isatty(), "需要现场交互终端")
  phrase = "K2 " + direction.upper()
  print(
    "一次连续左臂动作，W 和断网不能取消。确认吊挂、独立急停值守、回程和前方净空、空手、无其他控制端。"
  )
  require(input(f"输入 {phrase} 确认 > ") == phrase, "已取消")
  settle(robot, streams, names, start, identity)
  robot.acquire_control(timeout_s=2)
  time.sleep(0.35)
  settle(robot, streams, names, start, identity)
  require(robot.control_lease_active(), "lost lease")
  task = robot.move_arm(
    "left",
    arm.arm_deg(names, goal),
    motion_type="AbsJoint",
    feedrate=0.05,
    detect_mode="collision_stop",
    submit_timeout_s=3,
  )
  print("单次任务", task.request_id, flush=True)
  result = task.wait(timeout_s=60)
  require(
    result.phase == "SUCCEEDED" and result.error_code == 0,
    f"{result.phase} {result.error_message}",
  )
  time.sleep(0.3)
  settle(robot, streams, names, goal, identity)
  print("SUCCEEDED，已验证终点。", flush=True)


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("direction", choices=("lift", "home"))
  p.add_argument("--execute", action="store_true")
  args = p.parse_args()
  from kpl_control_sdk import Robot

  ip, identity = (arm.ROOT / "robot.local").read_text().split()
  with Robot.connect(robot_ip=ip, exclusive=False) as r:
    try:
      run(r, identity, args.direction, args.execute)
    finally:
      arm.finish(r)
  print("ROS closed")


if __name__ == "__main__":
  try:
    main()
  except Exception as exc:
    raise SystemExit(f"未通过验收，请核对现场及任务结果，禁止自动重发。{exc}") from None
