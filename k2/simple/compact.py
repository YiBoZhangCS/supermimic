"""No-step coordination references and evaluation in the same free-base plant."""

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from supersonic.asset import BODY30
from supersonic.ik import model
from supersonic.motion import clip

from k2.simple.plant import HOME


def foot_markers(m):
  ids = [i for i in range(m.ngeom) if "_foot" in m.geom(i).name]
  if len(ids) != 8:
    raise ValueError("unexpected foot geometry")
  return ids


def standing_motions(spec, asset, *, medium=False):
  m = model(asset)
  d = mj.MjData(m)
  feet = foot_markers(m)
  cases = (("bend", 5.6, [2.8]), ("alternate", 7.6, [2.6, 5.0]))
  if medium:
    cases = (("reach_turn", 6.4, [2.2, 4.4]), ("open_close", 7.2, [1.9, 3.65, 5.4]))
  for name, duration, peaks in cases:
    t = np.arange(round(duration * 50) + 1) / 50
    q = np.tile(HOME, (len(t), 1))
    width = {"bend": 1.6, "alternate": 1.2, "reach_turn": 1.10, "open_close": 0.875}[
      name
    ]
    for k, peak in enumerate(peaks):
      u = np.clip(1 - abs(t - peak) / width, 0, 1)
      beat = u**3 * (10 - 15 * u + 6 * u**2)
      # Phase advance determined from the baseline shoulder/knee peak delays.
      advance = 0.04 if name == "open_close" and k != 1 else 0.16
      u_arm = np.clip(1 - abs(t - peak + advance) / width, 0, 1)
      arm_beat = u_arm**3 * (10 - 15 * u_arm + 6 * u_arm**2)
      flex = (0.34 if name == "bend" else 0.28) * beat
      if name == "reach_turn":
        flex = 0.36 * beat
        q[:, 13] += (-1 if k == 0 else 1) * 0.16 * beat
        q[:, 14] += (1 if k == 0 else -1) * 0.08 * beat
      if name == "open_close":
        flex = (0.48 if k != 1 else 0.40) * beat
      for side in (0, 1):
        hip = 6 * side + 2
        q[:, hip : hip + 3] += flex[:, None] * np.array([-0.5, 1.0, -0.5])
        shoulder = 16 + 7 * side
        scale = 0.23 if name == "bend" else (0.29 if side == k else 0.035)
        if name == "reach_turn":
          scale = 0.48 if k == side else 0.035
          q[:, shoulder + 1] += 0.10 * arm_beat
        if name == "open_close":
          scale = 0.42 if k == 1 else 0.09
          q[:, shoulder + 1] += (0.035 if k == 1 else 0.34) * arm_beat
        q[:, shoulder] += scale * arm_beat
        q[:, shoulder + 3] += 0.55 * scale * arm_beat
    # Align the reference pelvis so the two foot soles stay in place.
    # This only affects the reference, never the simulated base or contacts.
    offsets = []
    for joints in q:
      d.qpos[7:] = joints
      mj.mj_forward(m, d)
      offsets.append(d.geom_xpos[feet].mean(axis=0))
      if (
        d.ncon
        or np.any(joints < m.jnt_range[1:, 0])
        or np.any(joints > m.jnt_range[1:, 1])
      ):
        raise ValueError("invalid key pose")
    pos = np.array([0.0, 0.0, spec["height"]]) + offsets[0] - np.array(offsets)
    yield name, clip(pos, Rotation.identity(len(t)), q, BODY30)


def diagnostics(folder, asset):
  m = model(asset)
  feet = foot_markers(m)
  d = mj.MjData(m)

  def positions(trace):
    result = []
    for p in trace:
      d.qpos[:] = p
      mj.mj_forward(m, d)
      result.append(d.geom_xpos[feet].copy())
    return np.asarray(result)

  out = []
  for r in json.loads((folder / "results.json").read_text()):
    name = r["name"]
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
      ref = np.c_[f["root"], f["wxyz"], f["q"]]
    trace = np.load(folder / (name + "-" + r["scenario"] + ".npy"))
    soles = positions(trace)
    nominal = positions(ref)
    q = trace[:, 7:]
    # The first second contains the controller's initial settling transient.
    base = q[40:60].mean(axis=0)
    spans = []
    peaks = {
      "bend": [140],
      "alternate": [130, 250],
      "reach_turn": [110, 220],
      "open_close": [95, 182, 270],
    }
    for i, peak in enumerate(peaks[name]):
      half = 40 if name == "open_close" else 50
      start = peak - half
      active = slice(start, peak + half + 1)
      arm = (16 if i == 1 else 17) if name == "open_close" else 16 + 7 * i
      if len(q) <= peak + 50:
        break
      knee_signal = q[active][:, [3, 9]].mean(axis=1)
      arm_signal = q[active, arm]
      spans.append(
        dict(
          knee_deg=np.degrees(knee_signal.max() - base[[3, 9]].mean()),
          shoulder_deg=np.degrees(arm_signal.max() - base[arm]),
          lag_ms=int(arm_signal.argmax() - knee_signal.argmax()) * 20,
          correlation=float(np.corrcoef(knee_signal, arm_signal)[0, 1]),
        )
      )
    out.append(
      dict(
        name=name,
        scenario=r["scenario"],
        reason=r["reason"],
        beats=spans,
        root_excursion_cm=float(
          np.linalg.norm(trace[:, :2] - trace[0, :2], axis=1).max() * 100
        ),
        peak_foot_marker_mm=float(
          np.linalg.norm(soles[:, :, :2] - soles[:1, :, :2], axis=2).max() * 1000
        ),
        ref_foot_marker_mm=float(
          np.linalg.norm(nominal[:, :, :2] - nominal[:1, :, :2], axis=2).max() * 1000
        ),
        knee_asymmetry_deg=float(np.degrees(abs(q[:, 3] - q[:, 9]).max())),
        root_drop_cm=float((trace[40:60, 2].mean() - trace[:, 2].min()) * 100),
        end_speed_m_s=r["end_speed_m_s"],
      )
    )
  (folder / "coordination.json").write_text(json.dumps(out, indent=2, allow_nan=False))
  print(*out[:2], sep="\n")


if __name__ == "__main__":
  from k2.simple.graded import make

  parser = argparse.ArgumentParser()
  parser.add_argument("source", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("--medium", action="store_true")
  args = parser.parse_args()
  make(args.source, None, args.out, medium=args.medium)
  diagnostics(args.out, Path(os.environ["K2_XML"]))
