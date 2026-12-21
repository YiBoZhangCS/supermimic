"""Recompute a training-only head pitch channel without changing pack02 or its split."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30
from supersonic.rapid import CORPUS, validate
from supersonic.soma import skeleton, unit

PITCH = BODY30.index("head_pitch")
LOW, HIGH = -0.262, 0.523


def corrected(p, quat, waist):
  up = unit(p["HeadEnd"] - p["Head"])
  eyes = (p["LeftEye"] + p["RightEye"]) * 0.5 - p["Head"]
  horizontal = unit(eyes - up * np.sum(eyes * up, axis=1, keepdims=True))
  if (np.linalg.norm(horizontal, axis=1) < 0.99).any():
    raise ValueError("degenerate face axes")
  basis = (
    Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    * Rotation.from_rotvec(waist[:, 0, None] * np.array([1.0, 0.0, 0.0]))
    * Rotation.from_rotvec(waist[:, 1, None] * np.array([0.0, 0.0, 1.0]))
  )
  forward = basis.inv().apply(horizontal)
  pitch = -np.arcsin(np.clip(forward[:, 2], -1, 1))
  # Smooth within each motion, never across cuts. The head-pitch hinge is
  # after yaw, which does not change the vertical component.
  pitch = gaussian_filter1d(np.clip(pitch, LOW, HIGH), sigma=2, mode="nearest")
  vel = np.gradient(pitch) * 50
  return np.stack([pitch, vel], axis=1).astype("f")


def setup(src):
  global _q, _quat
  _q = np.load(src / "joint_pos.npy", mmap_mode="r")
  _quat = np.load(src / "root_quat_w.npy", mmap_mode="r")


def convert(job):
  path, start, end = job
  p = skeleton(path)
  if len(p["Head"]) != end - start:
    raise ValueError(f"original length changed: {path}")
  return corrected(p, _quat[start:end], _q[start:end, 12:14])


def sha(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def build(root, out, workers):
  src = root / "pack02"
  meta = json.loads((src / "manifest.json").read_text())
  validate(meta)
  catalog = root / "catalog-v2/catalog.jsonl"
  if sha(catalog) != meta["version"]["catalog"]:
    raise ValueError("catalog mismatch")
  with catalog.open() as f:
    train = {
      hashlib.sha256(r["path"].encode()).hexdigest()[:24]: root / "raw" / r["path"]
      for r in map(json.loads, f)
      if r["status"] == "train"
    }
  keys = json.loads((src / "motion_names.json").read_text())
  ends = np.load(src / "motion_ends.npy")
  if (
    len(keys) != meta["train"]
    or len(set(keys)) != len(keys)
    or ends[-1] != meta["frames"]
  ):
    raise ValueError("index mismatch")
  out.mkdir(mode=0o700, exist_ok=False)
  jobs = [
    (train[k], int(ends[i - 1]) if i else 0, int(ends[i])) for i, k in enumerate(keys)
  ]
  path = out / "pitch.npy"
  arr = np.lib.format.open_memmap(path, mode="w+", dtype="f", shape=(meta["frames"], 2))
  with mp.get_context("fork").Pool(workers, initializer=setup, initargs=(src,)) as pool:
    for i, values in enumerate(pool.imap(convert, jobs, chunksize=8)):
      _, start, end = jobs[i]
      arr[start:end] = values
      if i % 5000 == 0:
        print(i, len(keys), flush=True)
  arr.flush()
  if not np.isfinite(arr).all() or np.max(np.abs(arr[:, 1])) > 25:
    raise ValueError("invalid pitch or speed")
  info = dict(
    pack=CORPUS,
    sha256=sha(path),
    frames=len(arr),
    train=len(keys),
    sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    pitch_percentile_rad=np.percentile(arr[:, 0], [0, 1, 25, 50, 75, 99, 100]).tolist(),
    below=float(np.mean(arr[:, 0] < -0.261)),
    peak_rad_s=float(np.max(np.abs(arr[:, 1]))),
  )
  (out / "receipt.json").write_text(json.dumps(info, indent=2, allow_nan=False))
  print(info, flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("out", type=Path)
  p.add_argument("--workers", type=int, default=8)
  args = p.parse_args()
  build(Path(os.environ["SS"]), args.out, args.workers)
