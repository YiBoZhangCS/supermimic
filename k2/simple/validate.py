"""Paired SIMPLE validation, with one independent test set reserved for selection end."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from supersonic.physical_return import PhysicalReturn
from supersonic.rapid import validate_report
from supersonic.rollout import scene as reward_scene
from supersonic.soma import skeleton

from k2.evaluate import digest, dump, export, heldout, screening, summary
from k2.pitch import PITCH, corrected
from k2.simple.physics import rollout, scene
from k2.simple.plant import demos


def clips(root, cfg, split):
  if split == "screen":
    folder = root / "pack02"
    changes = root / "simple-head-1222/pitch.npy"
    if digest(changes) != cfg["pitch"]["sha256"]:
      raise ValueError("pitch hash")
    corrected_train = np.load(changes, mmap_mode="r")
    names = json.loads((folder / "motion_names.json").read_text())
    starts = dict(
      zip(names, np.r_[0, np.load(folder / "motion_ends.npy")[:-1]], strict=True)
    )
    for key, category, x in screening(folder):
      i = starts[key]
      data = corrected_train[i : i + len(x["joint_pos"])]
      x["joint_pos"][:, PITCH] = data[:, 0]
      x["joint_vel"][:, PITCH] = data[:, 1]
      yield key, category, x
  else:
    with (root / "catalog-v2/catalog.jsonl").open() as f:
      files = {
        r["name"]: root / "raw" / r["path"]
        for r in map(json.loads, f)
        if r["status"] == "test"
      }
    for key, category, x in heldout(root):
      row = json.loads((root / "ik02/test" / key[:2] / (key + ".json")).read_text())
      data = corrected(
        skeleton(files[row["name"]]), x["root_quat_w"], x["joint_pos"][:, 12:14]
      )
      x["joint_pos"][:, PITCH] = data[:, 0]
      x["joint_vel"][:, PITCH] = data[:, 1]
      yield key, category, x


def check(run, step, split):
  root = Path(os.environ["SS"])
  asset = Path(os.environ["K2_XML"])
  cfg = json.loads((run / "config.json").read_text())
  if cfg["profile"] != "simple-bones-v1":
    raise ValueError("wrong run")
  tag = f"{step:06}"
  dest = run / "evals" / split / tag
  actor = (
    run / ("actor-" + tag + ".pt")
    if step
    else root / "runs/k2-sm-1221-b/actor-004396.pt"
  )
  if dest.exists():
    info = json.loads((dest / "summary.json").read_text())
    if info["actor"] != digest(actor) or info["onnx"] != digest(dest / "motion.onnx"):
      raise ValueError("artifact mismatch")
    return
  stage = dest.parent / ("." + tag + ".partial-" + str(time.time_ns()))
  stage.mkdir(parents=True)
  net, model, src = export(actor, cfg, asset, stage / "motion.onnx", step)
  params = cfg["drives"]
  m = scene(asset, params)
  # The old model is used ONLY for FK and the 50 Hz reward configuration.
  # It never steps. The new plant advances 20 x 1 ms, not 4 x 5 ms.
  fk = reward_scene(asset, params)
  for attr in (
    "jnt_qposadr",
    "jnt_range",
    "body_pos",
    "body_quat",
    "body_mass",
    "jnt_axis",
  ):
    np.testing.assert_allclose(getattr(fk, attr), getattr(m, attr))
  scorer = PhysicalReturn(asset, fk)
  if abs(scorer.dt - 20 * m.opt.timestep) > 1.0e-9:
    raise ValueError("control interval")
  rows, lag, probes = [], [], []
  if split == "screen":
    for name, x in demos(cfg["contract"]):
      for delay in (0, 1):
        tr, s = rollout(m, net, params, x, model, scorer, delay=delay)
        s.update(name=name, delay=delay)
        probes.append(s)
        np.save(stage / f"{name}-{delay}.npy", tr)
        print("demo", step, name, delay, s["reason"], s["wrist_p95_m"], flush=True)
    dump(stage / "demos.json", probes)
  for i, (key, category, x) in enumerate(clips(root, cfg, split)):
    for delay in (0, 1) if split == "screen" and i < 16 else (0,):
      trace, stats = rollout(m, net, params, x, model, scorer, delay=delay)
      stats.update(
        key=key,
        category=category,
        step=step,
        source=src,
        diagnostic=False,
        delay_steps=delay,
      )
      (lag if delay else rows).append(stats)
      np.save(stage / (key + ("-lag" if delay else "") + ".npy"), trace)
      with (stage / "progress.jsonl").open("a") as f:
        f.write(json.dumps(stats, allow_nan=False) + "\n")
    if i % 16 == 0:
      print(split, step, i + 1, stats["reason"], flush=True)
  if split == "test":
    validate_report(rows, step, src)
  elif len(rows) != 64 or len(lag) != 16:
    raise ValueError("incomplete screen")
  dump(stage / "report.json", rows)
  report = dict(
    **summary(rows),
    step=step,
    split=split,
    source=src,
    actor=digest(actor),
    onnx=digest(stage / "motion.onnx"),
    evaluator=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    pitch_deg=float(np.median([x["pitch_rmse_deg"] for x in rows])),
    physics_hz=1000,
  )
  if lag:
    dump(stage / "delayed.json", lag)
    report.update(
      delayed=summary(lag),
      demos_finished=sum(a["reason"] == "motion_end" for a in probes),
      demo_wrist_max=max(a["wrist_p95_m"] for a in probes),
      demo_pitch=max(a["pitch_rmse_deg"] for a in probes),
      demo_root_max=max(a["root_xy_max_m"] for a in probes),
      first_target_max=max(a["first_step_rad"] for a in probes),
    )
  dump(stage / "summary.json", report)
  stage.rename(dest)
  print(report, flush=True)


def select(run):
  records = []
  sample = None
  for path in sorted((run / "evals/screen").glob("[0-9]*/summary.json")):
    rec = json.loads(path.read_text())
    if not rec["step"]:
      continue
    trials = json.loads((path.parent / "report.json").read_text())
    names = [(r["key"], r["reference_frames"]) for r in trials]
    if len(set(names)) != 64 or (sample and sample != names):
      raise ValueError("validation mismatch")
    sample = names
    trial = json.loads(
      (run / "platform52" / path.parent.name / "report.json").read_text()
    )
    if trial["step"] != rec["step"] or rec["onnx"] not in trial["sha256"].values():
      raise ValueError("wrong plant policy")
    regular = trial["rows"]
    if len(regular) != 14:
      raise ValueError("incomplete 52-axis comparison")
    home = regular[:4]
    rec.update(
      platform_finished=sum(r["reason"] == "motion_end" for r in regular),
      home_finished=sum(r["reason"] == "motion_end" for r in home),
      platform_wrist=max(r["wrist_p95_m"] for r in home),
    )
    # Lexicographic guard on early termination. Score is a ranking rule, not a return.
    rec["score"] = (
      0.8 * rec["mean_return"]
      + 0.2 * rec["delayed"]["mean_return"]
      - 0.12 * rec["demo_wrist_max"]
      - 0.08 * rec["platform_wrist"]
      - 0.002 * rec["demo_pitch"]
      - 0.05 * rec["demo_root_max"]
      - 0.03 * rec["first_target_max"]
    )
    records.append(rec)
  best = max(
    records,
    key=lambda r: (
      r["demos_finished"] + r["home_finished"],
      r["finished"] + r["delayed"]["finished"] + r["platform_finished"],
      r["score"],
      -r["step"],
    ),
  )
  dump(run / "selection.json", dict(best=best, candidates=records))
  print(best["step"])


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("run", type=Path)
  p.add_argument("step", type=int, nargs="?", default=0)
  p.add_argument("--split", choices=("select", "screen", "test"), default="screen")
  a = p.parse_args()
  if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU only")
  torch.set_num_threads(2)
  if a.split == "select":
    select(a.run)
  else:
    check(a.run, a.step, a.split)
