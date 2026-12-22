"""One operator-confirmed K2 STAND waypoint, or read-only inspection by default.

Use the difference of two *simulated joint responses* from the selected
checkpoint. Never apply a policy's virtual PD setpoints as position commands.
No state transitions, live policy control, repeat, retry or automatic return.
"""

import argparse
import hashlib
import io
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

CLIPS = {
  "hold": "bbc9bf9bd72925d022ec0458bd42e1bcd93b15cbc58592b3678270b6b93285af",
  "arm_probe": "e59681160c740d43cf5715a7ab8ac1367d5c79c47d43e8a1b0b2d48a885daaf3",
}
ARM = [
  "left_" + n
  for n in "shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_yaw wrist_pitch wrist_yaw".split()
]
ROOT = Path(__file__).resolve().parent
TOL = 0.008  # experiment acceptance window, rad, not a hardware limit


def require(ok, reason):
  if not ok:
    raise RuntimeError(reason)


def endpoints(folder):
  responses = {}
  refs = {}
  for case, sha in CLIPS.items():
    blob = (folder / (case + ".npz")).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == sha, "unexpected step-30000 clip")
    with np.load(io.BytesIO(blob), allow_pickle=False) as c:
      names = list(c["names"])
      idx = [names.index(n) for n in (ARM[0], ARM[3])]
      responses[case] = c["trace"][250:301, 7:][:, idx].mean(axis=0)
      refs[case] = c["q"][275, idx]
      stand = c["q"][0].astype(float)
  response = responses["arm_probe"] - responses["hold"]
  excursion = refs["arm_probe"] - refs["hold"]
  require(np.all((response > 0) & (response < 0.11)), "response differs from review")
  delta = np.minimum(response, excursion)
  require(np.allclose(delta, [0.085, 0.047342], atol=1e-5), "unexpected delta")
  end = stand.copy()
  end[idx] += delta
  return names, stand, end


def arm_deg(names, q):
  return np.degrees([q[names.index(n)] for n in ARM]).tolist()


def sample_ns(msg):
  return msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec


def window(samples, now):
  rows = list(samples)
  require(len(rows) >= 20 and now - rows[-1][0] < 0.08, "stale or missing feedback")
  rows = rows[-20:]
  stamps = [sample_ns(m) for _, m in rows]
  require(
    stamps[0] > 0
    and all(0 < dt <= 80_000_000 for dt in np.diff(stamps))
    and rows[-1][0] - rows[0][0] < 0.45,
    "stale or disordered samples",
  )
  return [m for _, m in rows]


def verify(robot, streams, names, expected, identity):
  state, snapshot = robot.get_state(), robot.observe()
  caps = robot.capabilities()
  require(
    state.actual_state == snapshot.locomotion_state == "STAND"
    and not state.fault_code
    and not state.blocked_reason
    and snapshot.target_state in ("", "STAND"),
    "need fault-free steady STAND",
  )
  require(
    snapshot.server_instance_id == caps.server_instance_id == identity
    and caps.robot_model == "k2"
    and "single_arm_control" in caps.supported_task_types,
    "different robot or missing single_arm_control",
  )
  now = time.monotonic()
  joints, motors = (window(s, now) for s in streams)
  require(
    abs(sample_ns(joints[-1]) - sample_ns(motors[-1])) < 80_000_000, "stream skew"
  )
  for m in motors:
    require(
      list(m.axis_indices) == list(range(28))
      and len(m.drive_fault_valid) == 28
      and all(m.drive_fault_valid)
      and list(m.drive_fault_codes) == [0] * 28,
      "invalid or faulted drives",
    )
  history = []
  for m in joints:
    require(
      len(m.measured) == 30
      and list(m.joint_names) == [v.axis_name for v in m.measured]
      and all(v.valid for v in m.measured)
      and set(m.joint_names) == set(names),
      "invalid joint observation",
    )
    by_name = {v.axis_name: v.value for v in m.measured}
    history.append([by_name[n] for n in names])
  q = np.asarray(history)
  require(
    np.isfinite(q).all() and np.max(np.ptp(q, axis=0)) <= 0.003,
    "invalid or moving joint",
  )
  err = np.max(np.abs(q - expected), axis=0)
  worst = err.argmax()
  require(
    err[worst] <= TOL,
    f"wrong start or end pose: {names[worst]} error {err[worst]:.5f} rad",
  )
  print(
    "STAND, 30 joints, 28 drive codes clear, max error rad",
    round(float(err[worst]), 6),
    "left deg",
    np.round(arm_deg(names, q[-1]), 4).tolist(),
    flush=True,
  )


def run(robot, identity, plan, direction, execute):
  names, start, end = plan
  if direction == "return":
    start, end = end, start
  version = robot.api_version()
  require(
    (version.major, version.minor) == (2, 12)
    and version.server_instance_id == identity,
    "unreviewed API version or robot",
  )
  print(
    "step 30000 simulated differential, STAND single left arm",
    direction,
    "goal deg",
    np.round(arm_deg(names, end), 5).tolist(),
    flush=True,
  )
  print(
    "No software stop or task cancellation. Keep an independent stop staffed.",
    flush=True,
  )
  points = []
  for q in (start, (start + end) / 2, end):
    fk = robot.fk("left", arm_deg(names, q), timeout_s=3)
    require(
      fk.success and fk.workable and np.isfinite(fk.position_m).all(), "FK not workable"
    )
    points.append(fk.position_m)
  span = np.linalg.norm(np.subtract(points[-1], points[0]))
  require(0.055 < span < 0.065, "unexpected FK displacement")
  print("FK samples m", np.round(points, 5).tolist(), flush=True)
  streams = deque(maxlen=80), deque(maxlen=80)
  # SDK 0.1.0 keeps both subscriptions in Robot._subscriptions until close.
  # Its per-stream __exit__ destroys handles while spin is still polling.
  robot.stream_joints(lambda m: streams[0].append((time.monotonic(), m)))
  robot.stream_actuators(lambda m: streams[1].append((time.monotonic(), m)))
  time.sleep(0.65)
  verify(robot, streams, names, start, identity)
  if not execute:
    print("CHECK ONLY. No lease, no motion.")
    return
  require(sys.stdin.isatty() and sys.stdout.isatty(), "interactive operator required")
  phrase = "K2 LEFT " + direction.upper()
  print(
    "现场确认吊挂、清场、独立急停值守、空手无接触、无其他控制端。一次左臂运动，不能软件撤销。"
  )
  require(input(f"确认执行请输入 {phrase} > ") == phrase, "not confirmed")
  verify(robot, streams, names, start, identity)
  robot.acquire_control(timeout_s=2)
  time.sleep(0.35)
  verify(robot, streams, names, start, identity)
  task = robot.move_arm(
    "left",
    arm_deg(names, end),
    motion_type="AbsJoint",
    feedrate=0.05,
    detect_mode="collision_stop",
    submit_timeout_s=3,
  )
  print("Submitted", task.task_id, task.request_id, flush=True)
  result = task.wait(timeout_s=20)
  require(
    result.phase == "SUCCEEDED" and result.error_code == 0,
    f"{result.phase} {result.error_message}",
  )
  time.sleep(0.65)
  verify(robot, streams, names, end, identity)
  print("SUCCEEDED, endpoint verified. No further motion requested.")


def finish(robot):
  """Lease RPC needs spin. Stop spin before Robot.close destroys ROS entities."""
  try:
    # SDK 0.1.0 is idempotent and sends no request without a local lease.
    released = robot.release_control(timeout_s=2)
    if released is not None:
      require(released.accepted, "lease release rejected")
      print("CONTROL released", flush=True)
  finally:
    executor, thread = robot._executor, robot._spin_thread
    running = thread.is_alive()
    done = executor.shutdown(timeout_sec=2.0)
    thread.join(timeout=2.0)
    require(
      running and done and not thread.is_alive(),
      "unexpected SDK spin thread exit or shutdown timeout",
    )


def main():
  p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  p.add_argument("direction", choices=("out", "return"), nargs="?", default="out")
  p.add_argument("--execute", action="store_true")
  args = p.parse_args()
  plan = endpoints(ROOT)
  ip, identity = (ROOT / "robot.local").read_text().split()
  from kpl_control_sdk import Robot

  with Robot.connect(robot_ip=ip, exclusive=False) as robot:
    try:
      run(robot, identity, plan, args.direction, args.execute)
    finally:
      finish(robot)
  print("ROS closed", flush=True)


if __name__ == "__main__":
  try:
    main()
  except BaseException as exc:
    if not isinstance(exc, SystemExit):
      print(
        "未完成验收。若曾请求运动，结果可能未知。不要重发或自动回收，按现场保护流程处理。",
        file=sys.stderr,
      )
    raise
