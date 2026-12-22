"""Build a bounded ONNX offline release and compare real closed-loop traces."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from supersonic.asset import BODY30, REST
from supersonic.control import session_for, validate_motion
from supersonic.field import CASES, team_reference
from supersonic.rollout import rollout, scene

from k2.replay import digest, verify


def package(run, step, out, preview):
  root = Path(os.environ["SS"])
  tag = f"{step:06}"
  cfg = json.loads((run / "config.json").read_text())
  hybrid = cfg["profile"] == "simple-bones-v1"
  ev = run / "evals" / ("screen" if preview or hybrid else "test") / tag
  receipt = json.loads((ev / "summary.json").read_text())
  if (
    step <= 0
    or receipt["actor"] != digest(run / f"actor-{tag}.pt")
    or receipt["onnx"] != digest(ev / "motion.onnx")
    or receipt["source"] != cfg["sha"]
  ):
    raise ValueError("checkpoint mismatch")
  out.mkdir(parents=True, exist_ok=False)
  for p in (
    ev / "motion.onnx",
    run / "config.json",
    Path(__file__).with_name("replay.py"),
  ):
    shutil.copyfile(p, out / p.name)
  net = session_for(out / "motion.onnx")
  run_physics = rollout
  make_model = scene
  motions = {}
  if hybrid:
    from k2.simple import physics
    from k2.simple.plant import demos

    make_model = physics.scene
    run_physics = physics.rollout
    motions = dict(demos(cfg["contract"]))
  m = make_model(Path(os.environ["K2_XML"]), cfg["drives"])
  cases = {"hold": None, "arm_probe": None, "standwalk": None}
  if hybrid:
    cases = dict.fromkeys(motions)
  elif not preview:
    cases.update({k: CASES[k] for k in ("reach", "walk", "down_fail")})
  manifest = dict(
    step=step,
    mode="offline",
    enabled=False,
    train_sha=cfg["sha"],
    policy_hz=50,
    build_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    names=BODY30,
    rest=REST.tolist(),
    cases={},
    preview=preview,
    actor=receipt["actor"],
  )
  for name, key in cases.items():
    path = (
      root / "ik02/test" / key[:2] / (key + ".npz")
      if key
      else root / "raw/standwalk.npz"
    )
    if hybrid:
      motion = motions[name]
      path = Path(__file__).parent / "simple" / "plant.py"
    else:
      with np.load(path, allow_pickle=False) as ref:
        motion = team_reference(dict(ref), name)
    validate_motion(motion)
    records = []

    def observe(t, sub, d, action, target, tau, limited, records=records):
      if sub == 0:
        records.append((d.qpos.copy(), d.qvel.copy(), action.copy(), target.copy()))

    trace, stats = run_physics(m, net, cfg["drives"], motion, None, observer=observe)
    if hybrid:
      np.testing.assert_allclose(
        trace, np.load(ev / f"{name}-0.npy"), atol=1.0e-6, rtol=1.0e-6
      )
    if key:
      np.testing.assert_allclose(
        trace, np.load(ev / (key + ".npy")), atol=1e-6, rtol=1e-6
      )
    stats["root_xy_end_m"] = float(
      np.linalg.norm(trace[-1, :2] - motion["root_pos_w"][len(trace) - 1, :2])
    )
    stats["motion_sha256"] = digest(path)
    manifest["cases"][name] = stats
    state, vel, action, target = map(np.stack, zip(*records, strict=True))
    np.savez_compressed(
      out / (name + ".npz"),
      state=state,
      vel=vel,
      action=action,
      target=target,
      trace=trace,
      root=motion["root_pos_w"],
      wxyz=motion["root_quat_w"],
      q=motion["joint_pos"],
      dq=motion["joint_vel"],
      names=np.asarray(BODY30),
    )
    print(name, stats, flush=True)
  if hybrid:
    for file in (
      "bridge.py",
      "abi.cpp",
      "online.py",
      "observe.cpp",
      "shadow.py",
      "build.sh",
    ):
      shutil.copyfile(Path(__file__).parent / "simple" / file, out / file)
  manifest["sha256"] = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}
  (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
  result = verify(out)
  print(json.dumps(result), flush=True)
  (out / "server-check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("step", type=int)
  parser.add_argument("out", type=Path)
  parser.add_argument("--preview", action="store_true")
  package(**vars(parser.parse_args()))
