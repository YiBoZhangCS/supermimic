"""Build an offline-only arm / salsa / jog suite for the selected SIMPLE actor."""

import argparse
import json
import os
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from k2.replay import digest
from k2.simple.online import Controller
from k2.simple.physics import rollout, scene
from k2.simple.plant import trajectory

KEYS = {"dance": "74f463de282e16a075a21a3a", "jog": "2e47ed973a5ae8238a2f0b7d"}
ONNX = "dbbac28a981155fac3126035f14120ca4d25f574c950129b82408e147b913adb"
CASES = ("neutral", "lift", "dance", "jog")


def motions(spec, heldout):
  for name in ("neutral", "lift"):
    delta = np.zeros(30)
    if name == "lift":
      delta[[16, 19]] = [0.32, 0.19]
    yield name, trajectory(spec, delta, rise=2.2, rest=1.4, hold=1.2)
  with np.load(heldout, allow_pickle=False) as a:
    for name, key in KEYS.items():
      x = {k[len(name) + 1 :]: a[k] for k in a.files if k.startswith(name + "_")}
      if str(x.pop("key")) != key:
        raise ValueError("unexpected held-out clip")
      yield name, x


def make(source, heldout, out, *, medium=False, whole=False):
  meta = json.loads((source / "manifest.json").read_text())
  if (
    meta["step"] != 30000
    or meta["enabled"] is not False
    or digest(source / "motion.onnx") != ONNX
  ):
    raise ValueError("wrong policy")
  for name, sha in meta["sha256"].items():
    if Path(name).name != name or digest(source / name) != sha:
      raise ValueError("unexpected file " + name)
  cfg = json.loads((source / "config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  out.mkdir(parents=True, exist_ok=False)
  for f in ("config.json", "motion.onnx", "codec.so"):
    shutil.copyfile(source / f, out / f)
  if whole:
    from k2.simple.whole_motion import NAMES, whole_reference

    if heldout is not None or medium:
      raise ValueError("ambiguous reference set")
    refs = {k: whole_reference(cfg["contract"], k, asset) for k in NAMES}
  elif heldout is None:
    from k2.simple.compact import standing_motions

    refs = dict(standing_motions(cfg["contract"], asset, medium=medium))
  else:
    refs = dict(motions(cfg["contract"], heldout))
  meta.update(cases={}, sha256={}, heldout_sha=digest(heldout) if heldout else None)
  for name, x in refs.items():
    np.savez_compressed(
      out / (name + ".npz"),
      root=x["root_pos_w"],
      wxyz=x["root_quat_w"],
      q=x["joint_pos"],
      dq=x["joint_vel"],
      names=x["joint_names"],
    )
    meta["cases"][name] = {}
  meta["sha256"] = {f.name: digest(f) for f in out.iterdir()}
  (out / "manifest.json").write_text(json.dumps(meta))
  reports = []
  nominal = {}
  for condition, delay, offset, mass in [
    ("nominal", 0, 0.0, 0.0),
    ("delay", 1, 0.0, 0.0),
    ("mass", 0, 0.0, 0.98),
    ("bias", 0, 0.005, 0.0),
    ("combined", 1, 0.005, 0.98),
  ]:
    m = scene(asset, cfg["drives"])
    if mass:
      m.body_mass[1] += mass
      mj.mj_setConst(m, mj.MjData(m))
    rng = np.random.default_rng(1222)
    for name, x in refs.items():
      bias = rng.uniform(-offset, offset, 30)
      ctrl = Controller(out, name)
      records = []

      def capture(t, sub, d, action, target, tau, limited, records=records):
        if sub == 0:
          records.append((d.qpos.copy(), d.qvel.copy(), action.copy(), target.copy()))

      trace, r = rollout(
        m,
        None,
        cfg["drives"],
        x,
        controller=ctrl,
        bias=bias,
        delay=delay,
        observer=capture if condition == "nominal" else None,
      )
      r.update(
        name=name,
        scenario=condition,
        source=KEYS.get(name, "stand probe"),
        xy_m=float(np.linalg.norm(trace[-1, :2] - trace[0, :2])),
        end_speed_m_s=float(np.linalg.norm(trace[-1, :2] - trace[-2, :2]) * 50),
      )
      reports.append(r)
      np.save(out / f"{name}-{condition}.npy", trace)
      print(
        name,
        condition,
        r["reason"],
        r["frames"],
        *[
          round(r[k], 3)
          for k in ("wrist_p95_m", "root_xy_max_m", "xy_m", "end_speed_m_s")
        ],
        flush=True,
      )
      if condition == "nominal":
        meta["cases"][name] = r
        nominal[name] = dict(
          zip(
            ("state", "vel", "action", "target"),
            map(np.stack, zip(*records, strict=True)),
            strict=True,
          )
        )
  for name in refs:
    path = out / (name + ".npz")
    with np.load(path, allow_pickle=False) as f:
      data = dict(f)
    np.savez_compressed(
      path, **data, **nominal[name], trace=np.load(out / (name + "-nominal.npy"))
    )
    meta["sha256"][path.name] = digest(path)
  (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
  (out / "results.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  for k in ("source", "heldout", "out"):
    p.add_argument(k, type=Path)
  make(**vars(p.parse_args()))
