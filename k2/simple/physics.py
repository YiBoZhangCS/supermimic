"""Independent 1 ms CPU MuJoCo plant. Existing K2 geometry, new mixed actuators."""

import xml.etree.ElementTree as ET
from collections import deque

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30, xml
from supersonic.control import Drives, validate_motion
from supersonic.rollout import predict, set_reference


def scene_xml(asset, params):
  root = ET.fromstring(xml(asset, visual=False, floor=True))
  root.find("option").attrib.update(
    iterations="30", ls_iterations="50", timestep="0.001"
  )
  acts = ET.SubElement(root, "actuator")
  for n in BODY30:
    j = params[n]
    root.find(f".//joint[@name='{n}']").set("armature", str(j["armature"]))
    if j["mode"] == "pd":
      ET.SubElement(acts, "motor", name=n, joint=n)
    elif j["mode"] == "position":
      limit = j["effort"]
      ET.SubElement(
        acts,
        "position",
        name=n,
        joint=n,
        kp=str(j["kp"]),
        kv=str(j["kd"]),
        forcelimited="true",
        forcerange=f"{-limit} {limit}",
      )
    else:
      raise ValueError(n)
  root.find("compiler").attrib.pop("meshdir", None)
  return ET.tostring(root, encoding="unicode")


def scene(asset, params):
  m = mj.MjModel.from_xml_string(scene_xml(asset, params))
  if (
    tuple(m.joint(i).name for i in m.actuator_trnid[:, 0]) != BODY30
    or m.nq != 37
    or m.neq
  ):
    raise ValueError("invalid free-base K2")
  return m


def rollout(
  m,
  session,
  params,
  x,
  net=None,
  scorer=None,
  observer=None,
  *,
  delay=0,
  bias=None,
  controller=None,
  interrupt=None,
  stop_requested=None,
  feedback_lag=False,
):
  """Only the first frame initializes physics. All remaining steps use feedback."""
  validate_motion(x)
  if scorer is not None:
    scorer.reset()
  d, ref = mj.MjData(m), mj.MjData(m)
  set_reference(d, x, 0)
  base = Rotation.from_quat(d.qpos[[4, 5, 6, 3]])
  d.qvel[:] = np.r_[
    x["root_lin_vel_w"][0], base.inv().apply(x["root_ang_vel_w"][0]), x["joint_vel"][0]
  ]
  mj.mj_forward(m, d)
  drives = Drives(params)
  pos = np.array([params[n]["mode"] == "position" for n in BODY30])
  wrists = [m.body(s + "_wrist_yaw").id for s in ("left", "right")]
  history = deque(maxlen=10)
  previous = np.zeros(30)
  trace, errors, slips, saturations = [], [], [], []
  targets = []
  reason = "motion_end"
  onnx_diff = 0.0
  pending = None
  prior_q, prior_v = d.qpos[7:].copy(), d.qvel[6:].copy()
  count = len(x["joint_pos"])
  if abs(m.opt.timestep - 0.001) > 1e-9:
    raise ValueError("wrong servo clock")
  for t in range(count):
    set_reference(ref, x, t)
    mj.mj_kinematics(m, ref)
    trace.append(d.qpos.copy())
    errors.append(np.linalg.norm(d.xpos[wrists] - ref.xpos[wrists], axis=1))
    if abs(d.qpos[2] - ref.qpos[2]) > 0.25:
      reason = "anchor_height"
      break
    if abs(d.xmat[1, 8] - ref.xmat[1, 8]) > 0.8:
      reason = "anchor_orientation"
      break
    if t == count - 1:
      break
    if interrupt is not None and interrupt(t):
      reason = "operator_stop"
      break
    if controller is not None:
      from k2.simple.online import simulate_packets

      q = d.qpos[7:] if bias is None else d.qpos[7:] + bias
      wire, imu = simulate_packets(
        q, d.qvel[6:], d.qpos[3:7], d.qvel[3:6], controller.codec.order
      )
      stamp = t * 20_000_000
      proposal, packet = controller.step(
        wire, imu, sample_ns=stamp, imu_ns=stamp, now_ns=stamp, previous_action=previous
      )
      controller.codec.check_packet(packet, proposal)
      # Decode the actual serialized position fields back into policy order.
      sent = np.frombuffer(packet[:672], dtype="<f4").reshape(28, 6)
      h = np.frombuffer(packet[676:], dtype="<f8")
      target = np.empty(30)
      target[controller.codec.order] = np.r_[sent[:, 2], h[0], h[2]]
      proposal = (target - controller.codec.rest) / drives.scale
      if net is not None:
        raise ValueError("use replay.py for direct export comparison")
    elif bias is None:
      proposal, inputs = predict(session, d, history, x, t, previous)
    else:
      from supersonic.control import infer

      proposal, inputs = infer(
        session,
        history,
        x,
        t,
        d.qpos[7:] + bias,
        d.qvel[6:],
        d.qpos[3:7],
        d.qvel[3:6],
        previous,
      )
    if net is not None and t % 10 == 0:
      import torch

      with torch.no_grad():
        raw = net(torch.from_numpy(inputs)).numpy()[0]
      onnx_diff = max(onnx_diff, float(np.max(np.abs(raw - proposal))))
      np.testing.assert_allclose(raw, proposal, atol=5e-5, rtol=1e-4)
    if stop_requested is not None and stop_requested():
      reason = "operator_stop"
      break
    if delay:
      if delay != 1:
        raise ValueError("expected one delayed frame")
      action = (
        pending
        if pending is not None
        else (d.qpos[7:] - drives.target(np.zeros(30))) / drives.scale
      )
      pending = proposal.copy()
    else:
      action = proposal
    target = drives.target(action)
    targets.append(target.copy())
    for sub in range(20):
      if feedback_lag:
        raw, limited = drives.pd(target, prior_q, prior_v)
        prior_q[:] = d.qpos[7:]
        prior_v[:] = d.qvel[6:]
      else:
        raw, limited = drives.pd(target, d.qpos[7:], d.qvel[6:])
      d.ctrl[:] = np.where(pos, target, limited)
      if observer is not None:
        observer(t, sub, d, action, target, raw, limited)
      saturation = np.where(pos, abs(raw) > drives.cap, abs(raw - limited) > 1e-5)
      saturations.append(int(saturation.sum()))
      mj.mj_step(m, d)
    previous = action
    if scorer is not None:
      scorer.observe(d, action)
    mj.mj_forward(m, d)
    if (
      not np.isfinite(d.qpos).all()
      or not np.isfinite(d.qvel).all()
      or abs(d.time - (t + 1) * 0.02) > 1.0e-6
      or d.warning.number.sum()
    ):
      raise RuntimeError("physics reset or invalid state")
    for c in d.contact:
      if 0 in c.geom:
        g = max(c.geom)
        if "_foot" in (m.geom(g).name or ""):
          vel = np.empty(6)
          mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, g, vel, 0)
          slips.append(float(np.linalg.norm(vel[3:5])))
  trace = np.array(trace)
  n = len(trace)
  qerr = trace[:, 7:] - x["joint_pos"][:n]
  xy = np.linalg.norm(trace[:, :2] - x["root_pos_w"][:n, :2], axis=1)
  target_steps = np.diff(np.vstack([trace[0, 7:], *targets]), axis=0)
  return trace, dict(
    reason=reason,
    frames=n,
    reference_frames=count,
    physics_steps=20 * (n - 1),
    wrist_p95_m=float(np.percentile(errors, 95)),
    root_xy_end_m=float(xy[-1]),
    root_xy_max_m=float(xy.max()),
    pitch_rmse_deg=float(np.degrees(np.sqrt(np.mean(qerr[:, 15] ** 2)))),
    arm_rmse_deg=float(np.degrees(np.sqrt(np.mean(qerr[:, 16:] ** 2)))),
    joint_rmse_rad=float(np.sqrt(np.mean(qerr**2))),
    first_step_rad=float(abs(target_steps[0]).max()) if targets else None,
    max_step_rad=float(abs(target_steps).max()) if targets else None,
    saturated_fraction=float(np.mean(saturations) / 30) if saturations else None,
    slip_mean_m_s=float(np.mean(slips)) if slips else None,
    onnx_max_abs=onnx_diff if net is not None else None,
    **(scorer.score(x, trace) if scorer is not None else {}),
  )
