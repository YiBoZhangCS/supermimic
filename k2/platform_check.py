"""Independent CPU check with the team's floating-base, 52-actuator MuJoCo world."""

import argparse
import hashlib
import json
import os
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
from kepler_sim.config import CameraCalibration, PlatformConfig
from kepler_sim.isaac.locomotion import load_locomotion
from kepler_sim.world import build_world, load_world
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30, SHA
from supersonic.control import Drives, infer, session_for, validate_motion
from supersonic.field import team_reference
from supersonic.motion import FIELDS

PLATFORM = Path("/home/shared/kepler_sim_platform")
MOTIONS = Path("/home/shared/zsx/k2_motions")
WORLD = MOTIONS / "walk_forward_0p5/empty_world.yaml"
LOCO = PLATFORM / "configs/locomotion.yaml"


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def make_world():
  cfg = PlatformConfig.load(PLATFORM / "configs/platform.yaml")
  if digest(cfg.robot_model) != SHA:
    raise ValueError("changed team robot")
  settings = load_locomotion(LOCO)
  world = load_world(WORLD)
  world.update(locomotion=settings, physics_hz=settings["physics_hz"])
  m = build_world(cfg, world, CameraCalibration.load(cfg.head_camera))
  if (m.nq, m.nv, m.nu, m.neq) != (59, 58, 52, 0) or not np.isclose(
    m.opt.timestep, 1 / 1200
  ):
    raise ValueError("not the expected free K2 plant")
  return m, settings


def to_body30(clip):
  names = tuple(clip["joint_names"].tolist())
  if len(names) != 52 or len(set(names)) != 52 or not set(BODY30) <= set(names):
    raise ValueError("expected Sim52")
  idx = [names.index(n) for n in BODY30]
  x = {
    k: clip[k][:, idx] if k in ("joint_pos", "joint_vel") else clip[k] for k in FIELDS
  }
  x.update(joint_names=np.asarray(BODY30), fps=clip["fps"].item())
  validate_motion(x)
  return x


def inputs(root, spec=None):
  path = root / "raw/standwalk.npz"
  if spec is None:
    with np.load(path) as clip:
      for name in ("hold", "arm_probe", "standwalk"):
        yield name, team_reference(dict(clip), name), path
  else:
    from k2.simple.plant import demos

    for name, x in demos(spec):
      yield name, x, Path(__file__).with_name("simple") / "plant.py"
  paths = sorted((MOTIONS / "walk_dirs").glob("*/motion.npz"))
  if len(paths) != 8:
    raise ValueError("expected eight walking probes")
  for path in paths + [
    MOTIONS / "walk_forward_0p5_armswing/motion.npz",
    MOTIONS / "cxk_basketball/motion.npz",
  ]:
    with np.load(path, allow_pickle=False) as clip:
      yield path.parent.name, to_body30(clip), path


def trial(m, settings, policy, drives, x):
  validate_motion(x)
  d, ref = mj.MjData(m), mj.MjData(m)
  js = np.array([m.joint(n).id for n in BODY30])
  qidx, vidx = m.jnt_qposadr[js], m.jnt_dofadr[js]
  actuator_ids = m.actuator_trnid[:, 0].tolist()
  if set(actuator_ids) != set(range(1, 53)) or np.any(
    m.actuator_trntype != mj.mjtTrn.mjTRN_JOINT
  ):
    raise ValueError("unexpected transmission")
  ctrls = np.array([actuator_ids.index(j) for j in js])
  wrists = [m.body(s + "_wrist_yaw").id for s in ("left", "right")]
  d.qpos[:7] = np.r_[x["root_pos_w"][0], x["root_quat_w"][0]]
  d.qpos[qidx] = x["joint_pos"][0]
  d.qvel[:3] = x["root_lin_vel_w"][0]
  d.qvel[3:6] = (
    Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).inv().apply(x["root_ang_vel_w"][0])
  )
  d.qvel[vidx] = x["joint_vel"][0]
  # Neutral finger targets stay fixed. No old leg policy and no kinematic override.
  d.ctrl[:] = d.qpos[m.jnt_qposadr[actuator_ids]]
  mj.mj_forward(m, d)
  history, prev = deque(maxlen=10), np.zeros(30)
  reason = "motion_end"
  poses, errors, actions, targets, force = [], [], [], [], []
  total = len(x["joint_pos"])
  for t in range(total):
    ref.qpos[:7] = np.r_[x["root_pos_w"][t], x["root_quat_w"][t]]
    ref.qpos[qidx] = x["joint_pos"][t]
    mj.mj_forward(m, ref)
    poses.append(d.qpos.copy())
    errors.append(np.linalg.norm(d.xpos[wrists] - ref.xpos[wrists], axis=1))
    if reason != "motion_end":
      break
    if abs(d.qpos[2] - ref.qpos[2]) > 0.25 or abs(d.xmat[1, 8] - ref.xmat[1, 8]) > 0.8:
      reason = "anchor_error"
      break
    if t == total - 1:
      break
    prev, _ = infer(
      policy, history, x, t, d.qpos[qidx], d.qvel[vidx], d.qpos[3:7], d.qvel[3:6], prev
    )
    d.ctrl[ctrls] = drives.target(prev)
    actions.append(prev.copy())
    targets.append(d.ctrl[ctrls].copy())
    for _ in range(24):
      w, xq, yq, zq = d.qpos[3:7]
      roll = np.arctan2(2 * (w * xq + yq * zq), 1 - 2 * (xq * xq + yq * yq))
      pitch = np.arcsin(np.clip(2 * (w * yq - zq * xq), -1, 1))
      if (
        d.qpos[2] < settings["minimum_height"]
        or max(abs(roll), abs(pitch)) > settings["maximum_tilt_rad"]
      ):
        reason = "platform_height_or_tilt"
        break
      mj.mj_step(m, d)
      if d.warning.number.sum() or not np.isfinite(d.qpos).all():
        raise RuntimeError("invalid physics")
      force.append(d.actuator_force[ctrls].copy())
    mj.mj_forward(m, d)
  poses = np.asarray(poses)
  n = len(poses)
  stats = dict(
    frames=n,
    reference_frames=total,
    reason=reason,
    sim_seconds=float(d.time),
    physics_steps=len(force),
    wrist_p95_m=float(np.percentile(errors, 95)),
    end_xy_m=float(np.linalg.norm(poses[-1, :2] - x["root_pos_w"][n - 1, :2])),
    min_height=float(poses[:, 2].min()),
    pitch_rmse_deg=float(
      np.degrees(
        np.sqrt(
          np.mean(
            (
              poses[:, m.joint("head_pitch").qposadr[0]]
              - x["joint_pos"][:n, BODY30.index("head_pitch")]
            )
            ** 2
          )
        )
      )
    ),
    saturation=float(np.mean(np.abs(force) >= 0.99 * m.actuator_forcerange[ctrls, 1]))
    if force
    else None,
  )
  return stats, dict(qpos=poses, action=actions, target=targets, force=force)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("step", type=int)
  p.add_argument("--matched", action="store_true")
  args = p.parse_args()
  root = Path(os.environ["SS"])
  tag = f"{args.step:06}"
  folder = args.run / "evals/screen" / tag
  cfg = json.loads((args.run / "config.json").read_text())
  if (
    digest(folder / "motion.onnx")
    != json.loads((folder / "summary.json").read_text())["onnx"]
  ):
    raise ValueError("ONNX integrity")
  session = session_for(folder / "motion.onnx")
  drives = Drives(cfg["drives"])
  m, settings = make_world()
  if args.matched:
    # Simulation-only sensitivity test. Rebuild a private in-memory instance with
    # the training gain and armature prior, keeping native position actuators.
    for name in BODY30:
      j = m.joint(name).id
      a = m.actuator_trnid[:, 0].tolist().index(j)
      spec = cfg["drives"][name]
      m.dof_armature[m.jnt_dofadr[j]] = spec["armature"]
      m.actuator_gainprm[a, 0] = spec["kp"]
      m.actuator_biasprm[a, 1:3] = [-spec["kp"], -spec["kd"]]
      m.actuator_forcerange[a] = [-spec["effort"], spec["effort"]]
    mj.mj_setConst(m, mj.MjData(m))
  dest = args.run / ("matched52" if args.matched else "platform52") / tag
  dest.mkdir(parents=True, exist_ok=False)
  rows = []
  spec = cfg["contract"] if cfg["profile"] == "simple-bones-v1" else None
  for name, x, source in inputs(root, spec):
    metrics, trajectory = trial(m, settings, session, drives, x)
    record = dict(name=name, reference=digest(source), **metrics)
    print(json.dumps(record, allow_nan=False), flush=True)
    np.savez_compressed(dest / (name + ".npz"), **trajectory)
    rows.append(record)
  report = dict(
    sha256={
      str(f): digest(f)
      for f in (
        WORLD,
        LOCO,
        PLATFORM / "src/kepler_sim/world.py",
        folder / "motion.onnx",
      )
    },
    asset=SHA,
    step=args.step,
    matched=args.matched,
    physics_hz=1200,
    policy_hz=50,
    rows=rows,
  )
  (dest / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  main()
