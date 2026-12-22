"""CPU-only paired evaluation of the bounded ONNX policy. Preserve every trajectory."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from supersonic.asset import BODY30, REST, SHA
from supersonic.control import session_for, validate_motion
from supersonic.ik import model
from supersonic.motion import FIELDS
from supersonic.physical_return import PhysicalReturn
from supersonic.rapid import validate, validate_report
from supersonic.rollout import rollout, scene

from k2.contract import MotionPolicy, specification
from supermimic.models import MultiEncoderAE
from supermimic.runners.exporter import _export_onnx, _SingleEncoderOnnx
from supermimic.tasks.task_spec import TasksCfg, resolve_task_specs

BASE = "15b61208de7241164abe93b4ab8c630943aa6840e76b259723bc2ac57e8bca3a"
EVAL_SEED = 1221


def digest(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
  tmp.replace(path)


def export(path, cfg, asset, out, step):
  ck = torch.load(path, map_location="cpu", weights_only=True)
  original = ck["identity"]
  hybrid = cfg.get("profile") == "simple-bones-v1"
  if step == 0:
    if hybrid:
      if digest(path) != cfg["parent"]["sha256"] or ck["step"] != cfg["parent"]["step"]:
        raise ValueError("SIMPLE baseline identity")
    elif digest(path) != BASE or ck["step"] != 230000:
      raise ValueError("baseline identity")
  elif ck["step"] != step or original != cfg:
    raise ValueError("checkpoint identity")
  validate(cfg["data"])
  if any(original[k] != cfg[k] for k in ("data", "asset")) or cfg["asset"] != SHA:
    raise ValueError("incompatible plant")
  if hybrid:
    from k2.simple.plant import plant

    drives, spec = plant(asset)
    if cfg["drives"] != drives or any(
      original["drives"][n]["scale"] != drives[n]["scale"] for n in BODY30
    ):
      raise ValueError("SIMPLE actuator mismatch")
  else:
    if original["drives"] != cfg["drives"]:
      raise ValueError("incompatible drives")
    spec = specification(model(asset), BODY30, REST, cfg["drives"])
  if json.loads(json.dumps(spec)) != cfg["contract"]:
    raise ValueError("action bounds")
  c = cfg["cfg"]
  if (
    c["slot_mix"].get("motion") != 1
    or c["actor_obs"] != "proprio"
    or c["history_length"] != 10
  ):
    raise ValueError("actor inputs")
  actor = MultiEncoderAE(
    96,
    30,
    resolve_task_specs(TasksCfg(), None, 690, "cpu"),
    c["slot_mix"],
    c["latent_dim"],
    tuple(c["actor_hidden_dims"]),
    c["latent_bc_weight"],
    10,
  )
  actor.load_state_dict(ck["actor"])
  policy = MotionPolicy(
    _SingleEncoderOnnx(actor.eval(), "motion", [3, 3, 30, 30, 30]), spec
  ).eval()
  _export_onnx(policy, (torch.zeros(1, 1620),), ["input"], ["actions"], str(out))
  return session_for(out), policy, original["sha"]


def screening(folder):
  names = json.loads((folder / "motion_names.json").read_text())
  ends = np.load(folder / "motion_ends.npy")
  arrays = {key: np.load(folder / (key + ".npy"), mmap_mode="r") for key in FIELDS}
  picks = np.random.default_rng(EVAL_SEED).choice(len(names), 64, replace=False)
  for i in picks:
    start = ends[i - 1] if i else 0
    motion = {k: v[start : ends[i]].copy() for k, v in arrays.items()}
    yield names[i], "train", dict(motion, joint_names=np.array(BODY30), fps=50)


def heldout(root):
  with (root / "catalog-v2/catalog.jsonl").open() as f:
    test = {row["name"] for row in map(json.loads, f) if row["status"] == "test"}
  for path in sorted((root / "ik02/test").glob("*/*.json")):
    meta = json.loads(path.read_text())
    if meta["faults"]:
      continue
    if meta["name"] not in test or meta["split"] != "test" or meta["key"] != path.stem:
      raise ValueError("invalid split")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as clip:
      yield path.stem, meta["category"], dict(clip)


class Delayed:
  """One additional policy period. Last-action feedback is the applied value."""

  def __init__(self, session):
    self.session = session
    self.pending = np.zeros((1, 30), np.float32)

  def run(self, *args):
    applied = self.pending
    self.pending = self.session.run(*args)[0]
    return [applied]


def summary(rows):
  def median(key):
    values = [x[key] for x in rows if x[key] is not None]
    return float(np.median(values)) if values else None

  return dict(
    total=len(rows),
    finished=sum(x["reason"] == "motion_end" for x in rows),
    frames=sum(x["frames"] for x in rows),
    reference_frames=sum(x["reference_frames"] for x in rows),
    mean_return=float(np.mean([x["normalized_physical_return"] for x in rows])),
    wrist=median("wrist_p95_m"),
    slip=median("slip_mean_m_s"),
    saturation=median("saturated_fraction"),
    root_xy=median("root_xy_end_m"),
    joint_rmse=median("joint_rmse_rad"),
    over_50cm=sum(x["wrist_p95_m"] > 0.50 for x in rows),
    onnx_max_abs=max((x["onnx_max_abs"] or 0) for x in rows),
  )


def evaluate(root, asset, run, step, split):
  cfg = json.loads((run / "config.json").read_text())
  base = root / "archives/k2-nominal-02-230000/actor-230000.pt"
  actor = run / f"actor-{step:06}.pt" if step else base
  dest = run / "evals" / split / f"{step:06}"
  sha = digest(actor)
  if dest.exists():
    rec = json.loads((dest / "summary.json").read_text())
    if rec["actor"] != sha or rec["onnx"] != digest(dest / "motion.onnx"):
      raise ValueError("changed artifacts")
    return rec
  tmp = dest.parent / f".{step:06}.partial-{time.time_ns()}"
  tmp.mkdir(parents=True)
  session, net, source = export(actor, cfg, asset, tmp / "motion.onnx", step)
  m = scene(asset, cfg["drives"])
  scorer = PhysicalReturn(asset, m)
  cases = screening(root / "pack02") if split == "screen" else heldout(root)
  rows, delayed = [], []
  for i, (key, category, x) in enumerate(cases):
    validate_motion(x)
    for lag in (False, True) if (split == "screen" and i < 16) else (False,):
      trace, stats = rollout(
        m,
        Delayed(session) if lag else session,
        cfg["drives"],
        x,
        None if lag else net,
        scorer,
      )
      length = len(trace)
      stats.update(
        key=key,
        category=category,
        step=step,
        source=source,
        diagnostic=False,
        delay_steps=int(lag),
        joint_rmse_rad=float(
          np.sqrt(np.mean((trace[:, 7:] - x["joint_pos"][:length]) ** 2))
        ),
        root_xy_end_m=float(
          np.linalg.norm(trace[-1, :2] - x["root_pos_w"][length - 1, :2])
        ),
      )
      (delayed if lag else rows).append(stats)
      np.save(tmp / (key + ("-lag" if lag else "") + ".npy"), trace)
      with (tmp / "progress.jsonl").open("a") as f:
        f.write(json.dumps(stats, allow_nan=False) + "\n")
    if i % 16 == 0:
      print(split, step, i + 1, stats["reason"], flush=True)
  if split == "test":
    validate_report(rows, step, source)
  elif len(set(x["key"] for x in rows)) != 64 or len(delayed) != 16:
    raise ValueError("incomplete screen")
  dump(tmp / "report.json", rows)
  rec = dict(
    **summary(rows),
    step=step,
    split=split,
    source=source,
    actor=sha,
    onnx=digest(tmp / "motion.onnx"),
    evaluator=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
  )
  if delayed:
    dump(tmp / "delayed.json", delayed)
    rec["delayed"] = summary(delayed)
    rec["score"] = 0.8 * rec["mean_return"] + 0.2 * rec["delayed"]["mean_return"]
  dump(tmp / "summary.json", rec)
  tmp.rename(dest)
  print(json.dumps(rec), flush=True)
  return rec


def deployment_score(row, platform):
  # Stage C only. Deployment probes are validation, not a blind test.
  trials = platform["rows"]
  if len(trials) != 13 or platform["matched"] or row["step"] != platform["step"]:
    raise ValueError("platform validation incomplete")
  demo = [r for r in trials if r["name"] in ("hold", "arm_probe", "standwalk")]
  if len(demo) != 3:
    raise ValueError("missing standing or walking probe")
  survived = sum(x["reason"] == "motion_end" for x in trials)
  pitch = float(np.median([x["pitch_rmse_deg"] for x in demo]))
  wrist = float(np.median([x["wrist_p95_m"] for x in trials]))
  # Score returned separately from the standard normalized physical return.
  return dict(
    demo_finished=sum(r["reason"] == "motion_end" for r in demo),
    combined_finished=row["finished"] + survived,
    platform_finished=survived,
    demo_pitch_deg=pitch,
    platform_wrist_m=wrist,
    ranking=row["score"] - 0.002 * pitch - 0.05 * wrist,
  )


def select(run):
  # Prefer full nominal coverage, then weighted return. Never read test scores.
  paths = sorted((run / "evals/screen").glob("[0-9]*/summary.json"))
  records = [json.loads(p.read_text()) for p in paths]
  keys = None
  for p in paths:
    pairs = [
      (r["key"], r["reference_frames"])
      for r in json.loads((p.parent / "report.json").read_text())
    ]
    if len(pairs) != 64 or (keys is not None and pairs != keys):
      raise ValueError("unpaired selection sets")
    keys = pairs
  available = [r for r in records if r["step"] > 0]
  if "pitch" in json.loads((run / "config.json").read_text()):
    for r in available:
      f = run / "platform52" / ("%06d" % r["step"]) / "report.json"
      platform = json.loads(f.read_text())
      if r["onnx"] not in platform["sha256"].values():
        raise ValueError("model mismatch")
      r.update(deployment_score(r, platform))
    best = max(
      available,
      key=lambda r: (
        r["demo_finished"],
        r["combined_finished"],
        r["ranking"],
        -r["step"],
      ),
    )
  else:
    best = max(
      available, key=lambda r: (r["finished"], r["score"], -r["wrist"], -r["step"])
    )
  dump(run / "selection.json", {"best": best, "candidates": records})
  return best["step"]


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("run", type=Path)
  parser.add_argument("--step", type=int, default=0)
  parser.add_argument("--split", choices=("screen", "test", "select"), default="screen")
  args = parser.parse_args()
  if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU evaluation only")
  torch.set_num_threads(2)
  if args.split == "select":
    print(select(args.run))
  else:
    evaluate(
      Path(os.environ["SS"]),
      Path(os.environ["K2_XML"]),
      args.run,
      args.step,
      args.split,
    )


if __name__ == "__main__":
  main()
