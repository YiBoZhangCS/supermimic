"""Distinguish the K2 vendor boot from the separate kepler_tcp handoff."""

import subprocess
import sys
import time

KEEP = ("kepler-k2-control-node", "kepler-imu", "kepler-control-api")
RL = "kepler-humanoid-rl.service"


def expect(ok, why):
  if not ok:
    raise SystemExit(why)


def units():
  def field(name, *services):
    return subprocess.check_output(
      ["systemctl", "show", "-p", name, "--value", *services], text=True, timeout=4
    ).split()

  states = field("ActiveState", *KEEP, RL)
  pids = field("MainPID", *KEEP)
  expect(
    states[:3] == ["active"] * 3 and len(pids) == 3 and all(int(i) > 0 for i in pids),
    "控制节点、IMU 或 API 未启动，请核查服务",
  )
  expect(states[3] in ("active", "inactive"), "厂商 RL 状态不明")
  return states[3] == "active", pids


def idle(states, rl, now):
  expect(
    len(states) >= 30
    and now - states[-1][0] < 0.10
    and all(s == 100 for _, s in states),
    "底层不在稳定 STAND，未停服务",
  )
  expect(
    len(rl) >= 6 and now - rl[-1][0] < 0.25 and rl[-1][0] - rl[0][0] >= 0.40,
    "缺少连续的厂商 RL 状态，未停服务",
  )
  expect(
    all(
      not m.control_enabled
      and m.worker_state == m.WORKER_DISABLED
      and m.policy_state == m.POLICY_STAND
      and m.error_code == 0
      for _, m in rl
    ),
    "厂商策略运行中或有故障，未停服务",
  )


def main():
  import rclpy
  from kpl_control_core_msgs.msg import HumanoidRlStatus
  from rclpy.qos import qos_profile_sensor_data
  from std_msgs.msg import Int32

  prepare = sys.argv[1] == "prepare"
  running, pids = units()
  print("control_node / IMU / API PID", *pids, flush=True)
  if not running:
    print("厂商 RL 已退出，无需停止。")
    return
  if prepare:
    expect(sys.stdin.isatty(), "需要交互终端")
    subprocess.run(["/usr/bin/sudo", "-v"], check=True)
  rclpy.init(args=[])
  node = rclpy.create_node(
    "zyb_boot_check", enable_rosout=False, start_parameter_services=False
  )
  states = []
  rl = []
  node.create_subscription(
    Int32,
    "/kpl/_control/cur_state",
    lambda v: states.append((time.monotonic(), v.data)),
    qos_profile_sensor_data,
  )
  node.create_subscription(
    HumanoidRlStatus,
    "/humanoid_rl/status",
    lambda v: rl.append((time.monotonic(), v)),
    qos_profile_sensor_data,
  )
  try:
    until = time.monotonic() + 2
    while time.monotonic() < until:
      rclpy.spin_once(node, timeout_sec=0.04)
    idle(states, rl, time.monotonic())
    print("STAND。厂商 RL 已启动但控制未启用，状态样本", len(rl), flush=True)
    if not prepare:
      return
    subprocess.run(
      ["/usr/bin/sudo", "-n", "systemctl", "stop", RL], check=True, timeout=25
    )
    active, after = units()
    expect(not active and after == pids, "服务状态发生额外变化，禁止切换")
    print("已仅停止空闲的厂商 RL。三项服务 PID 未变。", flush=True)
  finally:
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
  main()
