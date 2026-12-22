"""Assemble vetted, stationary references for the non-actuating board plant."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from k2.replay import digest
from k2.simple.ground_readback import summarize
from k2.simple.hybrid import ACTOR, LENGTHS
from k2.simple.pd_hold import equilibrium_target
from k2.simple.physics import scene, scene_xml

PROGRAMS = (
  "online",
  "hybrid",
  "bridge",
  "hybrid_check",
  "pd_station",
  "pd_hold",
  "pd_contract",
)
SOURCE = Path(__file__).resolve().parent


def build(root, entry, out):
  data = entry.read_bytes()
  if len(data) % 1312 or not 400 <= len(data) // 1312 <= 500:
    raise ValueError("expected steady observation window")
  summarize(
    [
      (data[i : i + 708], data[i + 708 : i + 1276], data[i + 1276 : i + 1312])
      for i in range(0, len(data), 1312)
    ]
  )
  out.mkdir(parents=True, exist_ok=False)
  raw = out / "raw"
  raw.mkdir()
  folder = root / "hybrid-30000"
  base = folder / "raw"
  meta = json.loads((base / "manifest.json").read_text())
  cfg = json.loads((base / "config.json").read_text())
  if meta["enabled"] is not False or digest(base / "motion.onnx") != ACTOR:
    raise ValueError("requires offline 30000 actor")
  for key in ("motion.onnx", "config.json", "codec.so"):
    if digest(base / key) != meta["sha256"][key]:
      raise ValueError("corrupt actor release")
    shutil.copyfile(base / key, raw / key)
  meta["cases"] = {}
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  kp = np.array([cfg["drives"][n]["kp"] for n in meta["names"]])
  for case, frames in LENGTHS.items():
    src = base
    if case in ("bend", "alternate"):
      src = root / "compact-30000/v2"
    if case in ("reach_turn", "open_close"):
      src = root / "medium-30000/final"
    if case in ("lift", "neutral"):
      src = root / "graded-30000/bundle"
    manifest = json.loads((src / "manifest.json").read_text())
    motion = src / (case + ".npz")
    if (
      manifest["enabled"] is not False
      or manifest["step"] != 30000
      or manifest["sha256"]["motion.onnx"] != ACTOR
      or digest(src / "config.json") != meta["sha256"]["config.json"]
      or digest(motion) != manifest["sha256"][motion.name]
    ):
      raise ValueError("reference release mismatch")
    with np.load(motion, allow_pickle=False) as z:
      if (
        list(z["names"]) != meta["names"]
        or len(z["q"]) != frames + 1
        or not np.allclose(z["q"][[0, -1]], cfg["contract"]["stand"], atol=1e-6)
      ):
        raise ValueError("motion boundary")
      # Compute this once per reference. The live-time loop never solves IK
      # or obtains forces from simulator contacts to compute these offsets.
      poses = np.c_[
        np.zeros((frames + 1, 2)),
        np.full(frames + 1, cfg["contract"]["height"]),
        z["wxyz"],
        z["q"],
      ]
      balance, internal = map(
        np.stack,
        zip(
          *(equilibrium_target(m, kp, x, with_projection=True) for x in poses),
          strict=True,
        ),
      )
      np.savez_compressed(
        raw / motion.name,
        balance=balance,
        internal=internal,
        **{k: z[k] for k in ("names", "q", "dq", "wxyz")},
      )
    meta["cases"][case] = {"reference_frames": frames + 1}
  meta["sha256"] = {f.name: digest(f) for f in sorted(raw.iterdir())}
  (raw / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
  for name in PROGRAMS:
    shutil.copyfile(SOURCE / (name + ".py"), out / (name + ".py"))
  shutil.copyfile(SOURCE.parent / "replay.py", out / "replay.py")
  shutil.copyfile(folder / "v4/grounded/support.npz", out / "support.npz")
  (out / "body.xml").write_text(scene_xml(Path(os.environ["K2_XML"]), cfg["drives"]))
  (out / "entry.bin").write_bytes(data)
  files = [p for p in sorted(out.rglob("*")) if p.is_file()]
  (out / "checksums").write_text(
    "".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files)
  )
  print(digest(out / "checksums"))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  for key in ("root", "entry", "out"):
    p.add_argument(key, type=Path)
  build(**vars(p.parse_args()))
