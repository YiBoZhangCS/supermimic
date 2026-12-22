"""Operator-only state transitions on the reviewed K2. Never publish policy targets."""

import argparse
import hashlib
import math
import subprocess
import sys
import time
import uuid
from pathlib import Path

STAND, SIMPLE = 100, 160
LABEL = {STAND: "STAND", SIMPLE: "SIMPLE"}
HOME = (
  [0.01, 0, -0.12, 0.24, -0.12, -0.01] * 2
  + [0.052, 0.16, 0, 0.1, 0, 0, 0] * 2
  + [0] * 4
)
NAMES = [
  side + "_" + part
  for parts in (
    "hip_roll hip_yaw hip_pitch knee_pitch ankle_pitch ankle_roll",
    "shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_yaw wrist_pitch wrist_yaw",
  )
  for side in ("left", "right")
  for part in parts.split()
] + ["waist_yaw", "waist_roll", "head_yaw", "head_pitch"]
CONTROL_SHA = "8552d743b4b8ee2cbb6919ae925936ee62b7e9a6b3ef9b94c24b3cb8941e7648"


def check(ok, msg):
  if not ok:
    raise SystemExit(msg)


def preflight():
  def output(*args):
    return subprocess.check_output(args, text=True, timeout=4)

  check(
    hashlib.sha256(Path("/kepler/sbin/control_node").read_bytes()).hexdigest()
    == CONTROL_SHA,
    "控制程序版本已变，需复核",
  )
  states = output(
    "systemctl",
    "show",
    "-p",
    "ActiveState",
    "--value",
    "kepler-k2-control-node",
    "kepler-control-api",
    "kepler-imu",
    "kepler-humanoid-rl",
  ).split()
  check(states == ["active"] * 3 + ["inactive"], "服务状态不符")
  procs = output("ps", "-eo", "comm=").splitlines()
  check(
    procs.count("control_node") == 1
    and not any(
      p.startswith(
        ("upper_body_tcp", "full_body_tcp", "full_body_strea", "humanoid_rl_nod")
      )
      for p in procs
    ),
    "控制进程冲突",
  )
  slaves = output("ethercat", "slaves").splitlines()
  check(
    len(slaves) == 40 and all(s.split()[2:4] == ["OP", "+"] for s in slaves),
    "需要 40 OP +",
  )


def confirm_samples(states, poses, expected=None):
  check(len(states) >= 30 and len(poses) >= 20, "反馈不足")
  window = states[-30:]
  state = window[-1][1]
  check(state in LABEL and all(v == state for _, v in window), "模式未知或正在切换")
  now = time.monotonic()
  check(
    now - window[-1][0] < 0.1
    and now - poses[-1][0] < 0.1
    and 0.12 < window[-1][0] - window[0][0] < 0.8
    and 0.08 < poses[-1][0] - poses[-20][0] < 0.65,
    "反馈未连续刷新",
  )
  if expected is not None:
    check(expected == state, f"需要 {LABEL[expected]}，当前为 {LABEL[state]}")
  for _, msg in poses[-20:]:
    check(
      list(msg.name) == NAMES
      and len(msg.position) == 30
      and all(map(math.isfinite, msg.position)),
      "关节顺序或读数有误",
    )
  latest = poses[-1][1].position
  print(
    LABEL[state],
    "左肩、肘角度",
    [round(math.degrees(latest[i]), 3) for i in (12, 15)],
    flush=True,
  )
  errors = []
  for i, axis in enumerate(zip(*(m.position for _, m in poses[-20:]), strict=True)):
    if expected is not None:
      check(max(axis) - min(axis) < 0.003, "关节未稳定，停止操作")
    if max(abs(v - HOME[i]) for v in axis) >= 0.008:
      errors.append(i)
  if errors:
    detail = ", ".join(
      f"{NAMES[i]} {math.degrees(latest[i]):.2f}° → {math.degrees(HOME[i]):.2f}°"
      for i in errors
    )
    can_lower = (
      state == STAND
      and set(errors) <= {12, 15}
      and all(
        -0.002 <= latest[i] - HOME[i] <= limit + 0.002
        for i, limit in ((12, 0.32), (15, 0.19))
      )
    )
    note = (
      "若上次为正常暂停且回程安全，运行 ./k2.sh home"
      if can_lower
      else "不符合左臂回收范围，请现场核查，勿重发或强切"
    )
    print(f"偏离初始站姿　{detail}。{note}", flush=True)
    check(expected is None, "姿态检查未通过，未继续操作")
  else:
    print("初始站姿检查通过", flush=True)
  return state


def command(node, action):
  import rclpy
  from kpl_control_core_msgs.srv import CoreState
  from rclpy.qos import qos_profile_sensor_data
  from sensor_msgs.msg import JointState
  from std_msgs.msg import Int32

  states, poses = [], []
  node.create_subscription(
    Int32,
    "/kpl/_control/cur_state",
    lambda m: states.append((time.monotonic(), m.data)),
    qos_profile_sensor_data,
  )
  node.create_subscription(
    JointState,
    "/kpl/_control/full_body_joint_states",
    lambda m: poses.append((time.monotonic(), m)),
    qos_profile_sensor_data,
  )

  def wait(condition, seconds, error):
    deadline = time.monotonic() + seconds
    while not condition():
      check(time.monotonic() < deadline, error)
      rclpy.spin_once(node, timeout_sec=0.05)

  def observe(expected):
    states.clear()
    poses.clear()
    begin = time.monotonic()
    wait(
      lambda: time.monotonic() - begin > 0.6 and len(states) >= 40 and len(poses) >= 30,
      4,
      "未获取稳定状态",
    )
    # The installed JointState publisher sets stamp=0. Use receive times only.
    return confirm_samples(states, poses, expected)

  expected = {
    "status": None,
    "simple": STAND,
    "stand": SIMPLE,
    "check-simple": SIMPLE,
    "check-home": STAND,
  }[action]
  if action in ("status", "check-simple", "check-home"):
    observe(expected)
    return
  target = SIMPLE if action == "simple" else STAND
  if observe(None) == target:
    print(f"已在 {LABEL[target]}，不重复切换，不会重新回零。")
    return
  confirm_samples(states, poses, expected)
  check(sys.stdin.isatty() and sys.stdout.isatty(), "需要交互终端")
  client = node.create_client(CoreState, "/kpl/_control/state/command")
  check(client.wait_for_service(timeout_sec=3), "状态服务不可用")
  print(
    "将切换至 SIMPLE，厂商会写入保持目标。"
    if target == SIMPLE
    else "将切回 STAND，机器人会自动回零。"
  )
  phrase = "K2 " + LABEL[target]
  check(
    input(f"确认吊挂、清场、急停值守且无任何其他控制端。请输入 {phrase} > ") == phrase,
    "已取消",
  )
  preflight()
  observe(expected)
  req = CoreState.Request()
  req.operation_kind = CoreState.Request.SET_TARGET
  req.target_state = target
  req.request_id = "zyb-verify-" + uuid.uuid4().hex
  print("request", req.request_id, flush=True)
  future = client.call_async(req)
  wait(future.done, 3, "结果未知，禁止重试，请先核对状态")
  ans = future.result()
  check(ans.request_id == req.request_id and ans.accepted, "未确认受理，请先核对状态")
  states.clear()
  wait(
    lambda: len(states) >= 40 and all(v == target for _, v in states[-40:]),
    10,
    "未确认切换完成，禁止重试",
  )
  observe(target)


def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "action", choices=("status", "simple", "stand", "check-simple", "check-home")
  )
  args = p.parse_args()
  preflight()
  import rclpy

  rclpy.init(args=[])
  node = rclpy.create_node(
    "zyb_simple_check", enable_rosout=False, start_parameter_services=False
  )
  try:
    command(node, args.action)
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  main()
