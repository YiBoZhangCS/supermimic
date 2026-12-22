"""Read-only x86 ROS 2 interlock. A dedicated pipe carries local monotonic timestamps."""

import math
import os
import select
import struct
import sys
import time

import rclpy
from kpl_app_control_api_msgs.msg import ActuatorTelemetry
from mode import NAMES, SIMPLE, preflight
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32


def main():
  pipe = int(os.environ["K2_MONITOR_FD"])
  preflight()
  rclpy.init(args=[])
  node = rclpy.create_node(
    "simple_position_monitor", enable_rosout=False, start_parameter_services=False
  )
  stamps = {}

  def stamp(name, valid):
    if not valid:
      raise RuntimeError("invalid " + name)
    stamps[name] = time.monotonic_ns()

  def drives(msg):
    stamp(
      "drives",
      list(msg.axis_indices) == list(range(28))
      and len(msg.drive_fault_valid) == 28
      and all(msg.drive_fault_valid)
      and list(msg.drive_fault_codes) == [0] * 28,
    )

  def joints(msg):
    stamp(
      "joints",
      list(msg.name) == NAMES
      and len(msg.position) == 30
      and all(map(math.isfinite, msg.position)),
    )

  prefix = "/kpl/_control/"
  node.create_subscription(
    Int32,
    prefix + "cur_state",
    lambda m: stamp("mode", m.data == SIMPLE),
    qos_profile_sensor_data,
  )
  node.create_subscription(
    JointState, prefix + "full_body_joint_states", joints, qos_profile_sensor_data
  )
  node.create_subscription(
    ActuatorTelemetry,
    "/kpl/control/ip4_192_168_0_116/observation/actuators",
    drives,
    qos_profile_sensor_data,
  )
  published = 0
  start = time.monotonic()
  try:
    while rclpy.ok() and not select.select([sys.stdin], [], [], 0)[0]:
      rclpy.spin_once(node, timeout_sec=0.02)
      if len(stamps) != 3:
        if time.monotonic() - start > 4:
          raise TimeoutError("incomplete telemetry")
        continue
      oldest = min(stamps.values())
      if time.monotonic_ns() - oldest > 50_000_000:
        raise TimeoutError("stale status")
      if oldest > published:
        os.write(pipe, struct.pack("<q", oldest))
        published = oldest
  finally:
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
  main()
