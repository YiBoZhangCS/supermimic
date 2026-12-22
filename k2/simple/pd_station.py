"""Two-process PD commissioning bench. Only a MuJoCo plant can consume packets.

The worker is disposable. The supervising process validates and applies each
proposal or latches a feedback-based stop. No bus, robot IPC or sudo calls.
"""

import argparse
import gc
import json
import multiprocessing as mp
import os
import struct
import time
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
  from k2.simple.bridge import Codec
  from k2.simple.hybrid import LENGTHS, PD, POS, RETURN, Hybrid
  from k2.simple.hybrid_check import decode_command
  from k2.simple.online import simulate_packets
  from k2.simple.pd_hold import capture_pose
else:
  from bridge import Codec
  from hybrid import LENGTHS, PD, POS, RETURN, Hybrid
  from hybrid_check import decode_command
  from online import simulate_packets
  from pd_hold import capture_pose


class Plant:
  """Non-visual free body, mixed position servos and joint torque actuators."""

  def __init__(self, root, cfg, q):
    self.m = mj.MjModel.from_xml_path(str(root / "body.xml"))
    self.d = mj.MjData(self.m)
    names = cfg["contract"]["names"]
    if (
      self.m.nq != 37
      or self.m.nu != 30
      or self.m.neq
      or self.m.opt.timestep != 0.001
      or [self.m.joint(i).name for i in self.m.actuator_trnid[:, 0]] != names
    ):
      raise ValueError("inconsistent plant")
    self.d.qpos[7:] = q
    self.d.qpos[2] = cfg["contract"]["height"]
    self.initial_height = self.d.qpos[2]
    mj.mj_forward(self.m, self.d)
    self.q = q.copy()
    self.v = np.zeros(30)
    params = [cfg["drives"][k] for k in names]
    self.kp, self.kd, self.cap, self.stall, self.speed = [
      np.array([j[key] for j in params])
      for key in ("kp", "kd", "effort", "stall", "velocity")
    ]

    self.speed_limit = 1 + self.cap / self.stall

  def advance(self, target):
    d = self.d
    for _ in range(20):
      raw = self.kp * (target - self.q) - self.kd * self.v
      speed = np.clip(self.v / self.speed, -self.speed_limit, self.speed_limit)
      d.ctrl[:] = np.clip(
        raw,
        np.maximum(-self.cap, self.stall * (-1 - speed)),
        np.minimum(self.cap, self.stall * (1 - speed)),
      )
      d.ctrl[POS] = target[POS]
      self.q[:] = d.qpos[7:]
      self.v[:] = d.qvel[6:]
      mj.mj_step(self.m, d)
    mj.mj_forward(self.m, d)
    if (
      d.warning.number.sum()
      or not np.isfinite(d.qpos).all()
      or not np.isfinite(d.qvel).all()
    ):
      raise RuntimeError("invalid physics state")
    if abs(d.qpos[2] - self.initial_height) > 0.25 or d.xmat[1, 8] < 0.2:
      raise RuntimeError("base height or orientation")


def entry(root, codec):
  """Use static observation medians. Do not infer contact force or unit calibration."""
  data = (root / "entry.bin").read_bytes()
  if len(data) % 1312 or not 400 <= len(data) // 1312 <= 500:
    raise ValueError("invalid static window")
  records = np.frombuffer(data, dtype=np.uint8).reshape(-1, 1312)
  if not (records[:, :708] == records[0, :708]).all():
    raise ValueError("changing entry command")
  cmd = np.frombuffer(records[0, :672].tobytes(), dtype="<f4").reshape(28, 6)
  if not (cmd[:, 0] == 8).all() or struct.unpack(
    "<idddd", records[0, 672:708].tobytes()
  ) != (3, 0.0, 500.0, 0.0, 500.0):
    raise ValueError("expected stand hold")
  body = records[:, 708:1276].copy().view("<f4")
  imu = records[:, 1276:].copy().view("<f4")
  wire = body[:, :140].reshape(-1, 28, 5)
  if (
    not np.isfinite(wire[:, :, :3]).all()
    or not np.isfinite(imu).all()
    or not np.max(abs(wire[:, :, 1] - cmd[:, 2])) < 0.003
    or not np.max(np.ptp(wire[:, :, 1], axis=0)) < 0.003
    or not np.max(abs(np.deg2rad(body[:, 140:]))) < 0.003
  ):
    raise ValueError("unstable feedback")
  state = np.median(body, axis=0).astype("<f4").tobytes()
  inertial = np.median(imu, axis=0).astype("<f4").tobytes()
  q, v, rp, _ = codec.decode(state, inertial)
  effort = np.zeros(30)
  effort[codec.order[:28]] = np.median(wire[:, :, 0], axis=0)
  kp, kd = codec.gains
  preload = np.zeros(30)
  preload[PD] = (effort[PD] + kd[PD] * v[PD]) / kp[PD]
  return q, v, effort, preload, rp, state, inertial


def schedule(case):
  """Map cumulative packet indices to a sequence of standing-to-standing clips."""
  names = case.split(",")
  if not 1 <= len(names) <= 8 or not all(k in LENGTHS for k in names):
    raise ValueError("expected one to eight known references")
  start = 0
  cuts = {}
  for name in names:
    cuts[start] = name
    start += LENGTHS[name] + RETURN
  return cuts, start


def return_stats(positions, home, v):
  a = np.asarray(positions)
  if a.shape != (25, 30):
    raise ValueError("incomplete return window")
  err = float(abs(a - home).max())
  span = float(np.ptp(a, axis=0).max())
  speed = float(np.max(abs(v)))
  return dict(
    error_rad=err,
    range_rad=span,
    speed_rad_s=speed,
    settled=bool(err < 0.008 and span < 0.003 and speed < 0.01),
  )


def worker(chan, root, case, event, at):
  """Only replies to the parent's private pipe. No plant or driver handle."""
  with np.load(root / "support.npz", allow_pickle=False) as f:
    gains = dict(f)
  cuts, count = schedule(case)
  controllers = {}
  for begin, name in cuts.items():
    ctrl = Hybrid(root / "raw", name, gains, shared=controllers.get(0))
    ctrl.stationary_blend = True
    controllers[begin] = ctrl
  ctrl = controllers[0]
  nominal = ctrl.offset.copy()
  ctrl.offset = entry(root, ctrl.codec)[3]
  if os.sched_getaffinity(0) == {1, 3}:
    os.sched_setaffinity(0, {1})
  gc.collect()
  gc.disable()
  chan.send_bytes(b"ready")
  expected = 0
  try:
    while True:
      request = chan.recv_bytes()
      if request == b"quit":
        return
      t = struct.unpack("<Q", request[:8])[0]
      if t != expected or t >= count or len(request) != 852:
        raise ValueError("invalid request or sequence")
      expected += 1
      if t == at:
        if event == "exit":
          return
        if event == "stall":
          time.sleep(0.15)
      ns = t * 20_000_000
      prev = np.frombuffer(request[612:], dtype="<f8")
      if t and t in controllers:
        ctrl = controllers[t]
        ctrl.handover = ctrl.codec.rest + ctrl.codec.scale * prev
        prev = np.zeros(30)
      _, packet = ctrl.step(
        request[8:576],
        request[576:612],
        sample_ns=ns,
        imu_ns=ns,
        now_ns=ns,
        previous_action=prev,
      )
      ctrl.offset = nominal
      tag = t - 1 if t == at and event == "repeat" else t
      if t == at and event == "mode":
        packet = struct.pack("<f", 8.0) + packet[4:]
      chan.send_bytes(struct.pack("<Q", tag) + packet)
  except (EOFError, BrokenPipeError):
    return
  finally:
    chan.close()


def proposal(pipe, frame, state, imu, prev, budget):
  until = time.monotonic() + budget
  pipe.send_bytes(struct.pack("<Q", frame) + state + imu + prev.astype("<f8").tobytes())
  if not pipe.poll(max(0, until - time.monotonic())):
    raise TimeoutError("worker deadline")
  response = pipe.recv_bytes(716)
  if time.monotonic() > until:
    raise TimeoutError("expired response")
  if len(response) != 716 or struct.unpack("<Q", response[:8])[0] != frame:
    raise ValueError("proposal sequence")
  return response[8:]


def measured_state(plant, codec, bias):
  d = plant.d
  state, imu = simulate_packets(
    d.qpos[7:], d.qvel[6:], d.qpos[3:7], d.qvel[3:6], codec.order
  )
  signal = np.frombuffer(imu, dtype="<f4").copy()
  signal[6:] += bias
  return state, signal.tobytes()


def observed(codec, state, imu, height):
  q, v, rpy, gyro = codec.decode(state, imu)
  v[14:16] = 0.0
  quat = Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
  return np.r_[0.0, 0.0, height, quat, q], np.r_[np.zeros(3), gyro, v]


def inspect(packet, codec, prev):
  target = decode_command(packet, codec.order)
  a = (target - codec.rest) / codec.scale
  if not (np.all(a >= codec.low - 1e-5) and np.all(a <= codec.high + 1e-5)):
    raise ValueError("proposal bounds")
  if prev is not None and abs(target - prev).max() > 0.035001:
    raise ValueError("proposal step")
  return target


def run(root, case, event, at, *, paced=False):
  cfg = json.loads((root / "raw/config.json").read_text())
  codec = Codec(root / "raw")
  with np.load(root / "support.npz", allow_pickle=False) as f:
    gains = dict(f)
  q0, v0, effort, offset, bias, state, imu = entry(root, codec)
  home = np.array(cfg["contract"]["stand"])
  if np.max(abs(q0 - home)) >= 0.008 or "sole_rp" not in gains:
    raise ValueError("entry pose")
  plant = Plant(root, cfg, q0)
  if np.any(abs(effort[PD]) >= plant.cap[PD]):
    raise ValueError("load outside model")
  ctx = mp.get_context("spawn")
  parent, child = ctx.Pipe()
  proc = ctx.Process(target=worker, args=(child, root, case, event, at))
  proc.start()
  child.close()
  prev = np.zeros(30)
  last = None
  hold = None
  reason = None
  cut = None
  samples = []
  targets = []
  durations = []
  late = 0
  recent = deque(maxlen=25)
  cuts, count = schedule(case)
  sections = []
  actor_ms = []
  intervals = []
  name = cuts[0]
  try:
    if not parent.poll(25) or parent.recv_bytes() != b"ready":
      raise RuntimeError("worker did not initialize")
    if os.sched_getaffinity(0) == {1, 3}:
      os.sched_setaffinity(0, {3})
    gc.collect()
    start = time.monotonic()
    for t in range(count + 150):
      if t >= count and hold is None or cut is not None and t >= cut + 150:
        break
      due = start + 0.02 * t
      if paced:
        time.sleep(max(0.0, due - time.monotonic()))
      begin = time.monotonic()
      if paced:
        intervals.append((begin - due) * 1000.0)
      if t:
        state, imu = measured_state(plant, codec, bias)
      if hold is None:
        try:
          if t and t in cuts:
            end_pose = return_stats(recent, home, plant.d.qvel[6:])
            sections.append(dict(case=name, end_frame=t, **end_pose))
            if not end_pose["settled"]:
              raise ValueError("unsettled previous motion")
            name = cuts[t]
          if event == "stop" and t == at:
            raise InterruptedError("operator_stop")
          request_start = time.monotonic()
          packet = proposal(
            parent,
            t,
            state,
            imu,
            prev,
            0.014 if paced or event == "stall" and t == at else 0.5,
          )
          actor_ms.append((time.monotonic() - request_start) * 1000.0)
          target = inspect(packet, codec, last)
          if t and t in cuts:
            jump = float(abs(target - last).max())
            sections[-1]["transition_rad"] = jump
            if jump > 1.0e-6:
              raise ValueError("discontinuous handoff")
          if t == 0 and np.max(abs(target - q0 - offset)) > 1e-6:
            raise ValueError("entry mismatch")
        except (EOFError, OSError, ValueError) as ex:
          if not t:
            raise
          reason = type(ex).__name__ + " " + str(ex)
          cut = t
          p, v = observed(codec, state, imu, plant.initial_height)
          hold = capture_pose(plant.m, plant, p, gains)
      if hold is not None:
        p, v = observed(codec, state, imu, plant.initial_height)
        request = last + np.clip(hold(p, v) - last, -0.035, 0.035)
        packet = codec.encode((request - codec.rest) / codec.scale)
        target = inspect(packet, codec, last)
      last = target
      prev = (target - codec.rest) / codec.scale
      targets.append(target)
      plant.advance(target)
      samples.append(plant.d.qpos.copy())
      recent.append(plant.d.qpos[7:].copy())
      end = time.monotonic()
      durations.append((end - begin) * 1.0e3)
      late += int(paced and end > due + 0.02)
  finally:
    try:
      if proc.is_alive():
        parent.send_bytes(b"quit")
    except OSError:
      pass
    parent.close()
    proc.join(1.0)
    if proc.is_alive():
      proc.terminate()
      proc.join()
  if cut is None:
    sections.append(
      dict(case=name, end_frame=count, **return_stats(recent, home, plant.d.qvel[6:]))
    )
  history = np.stack(samples)
  goals = np.stack(targets)
  delta = plant.kp[PD] * (goals[0, PD] - q0[PD]) - plant.kd[PD] * v0[PD] - effort[PD]
  result = dict(
    case=case,
    event=event,
    at=at,
    motor_output=False,
    frames=len(samples),
    completed=sections,
    response_ms_p50_p95_max=np.percentile(actor_ms, [50, 95, 100]).tolist(),
    wake_max_ms=max(intervals) if paced else None,
    worker_exit=proc.exitcode,
    hold_from=cut,
    hold_reason=reason,
    period_ms=20,
    pd_axes=len(PD),
    position_axes=len(POS),
    entry_load_fit_max=float(abs(delta).max()),
    knee_readout=effort[[3, 9]].tolist(),
    knee_gravity_model=(plant.kp * gains["offset"])[[3, 9]].tolist(),
    tilt_input_rad=bias[:2].tolist(),
    tracking_span_gt_1deg=int((np.ptp(history[:, 7:], axis=0) > np.radians(1.0)).sum()),
    end_home_rad=float(abs(np.asarray(recent) - home).max()),
    end_range_rad=float(np.ptp(recent, axis=0).max()),
    end_speed_rad_s=float(abs(plant.d.qvel[6:]).max()),
    late=late if paced else None,
    compute_ms_p50_p95_max=np.percentile(durations, [50, 95, 100]).tolist(),
  )
  if cut is not None:
    result["extra_deg"] = float(
      np.degrees(abs(history[cut:, 7:] - history[cut - 1, 7:]).max())
    )
  return result, history, goals


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument(
    "case", help="one name or a comma-separated series of up to eight motions"
  )
  p.add_argument(
    "event", choices=["complete", "stop", "exit", "stall", "repeat", "mode"]
  )
  p.add_argument("--at", type=int, default=120)
  p.add_argument("--paced", action="store_true")
  p.add_argument("--out", type=Path)
  args = p.parse_args()
  if not 1 <= args.at < schedule(args.case)[1]:
    raise ValueError("injection frame")
  result, history, goals = run(
    Path(__file__).resolve().parent, args.case, args.event, args.at, paced=args.paced
  )
  if args.out:
    with args.out.open("xb") as f:
      np.savez_compressed(f, trace=history, target=goals)
  print(json.dumps(result, allow_nan=False), flush=True)
  if (
    result["late"]
    or result["worker_exit"] != 0
    or result["end_range_rad"] >= 0.003
    or result["end_speed_rad_s"] > 0.01
  ):
    raise SystemExit(2)
  if args.event == "complete":
    if result["hold_from"] is not None or result["end_home_rad"] >= 0.008:
      raise SystemExit(3)
  elif result["hold_from"] != args.at:
    raise SystemExit(4)
