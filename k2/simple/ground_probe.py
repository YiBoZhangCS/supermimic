"""No-step, weight-bearing contact diagnostics in native MuJoCo, no hardware I/O."""

import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from k2.simple.compact import foot_markers
from k2.simple.hybrid import CASES, PD, Hybrid
from k2.simple.hybrid_eval import extend
from k2.simple.physics import rollout, scene
from k2.simple.whole_motion import whole_reference

# Observed static sensor mean treated as a possible orientation bias. Do not
# subtract it from real measurements: floor slope and IMU mounting are unknown.
STATIC_RP = np.array([-0.00222, -0.01215])


class Stress(Hybrid):
  def step(self, state, imu, **kw):
    if self.tilt:
      inertial = np.frombuffer(imu, dtype="<f4").copy()
      inertial[6:8] += STATIC_RP
      imu = inertial.tobytes()
    return super().step(state, imu, **kw)


def trial(root, case, scenario, uplift, tilt, delay, friction, *, ground=False):
  source = root / "raw"
  cfg = json.loads((source / "config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  params = cfg["drives"]
  m = scene(asset, params)
  feet = foot_markers(m)
  m.geom_friction[[0] + feet, 0] = friction
  with np.load(
    root / ("grounded" if ground else "final") / "support.npz", allow_pickle=False
  ) as g:
    controller = Stress(source, case, g)
  if (controller.sole_rp is not None) != ground:
    raise ValueError("unexpected ground profile")
  controller.tilt = tilt
  x = extend(whole_reference(cfg["contract"], case, asset))
  forces = np.zeros((len(x["joint_pos"]) - 1, 2))
  speed = np.zeros(len(forces))
  contact_peaks = np.zeros(30)
  weight = m.body_mass.sum() * 9.81
  markers = []
  sides = {f: int(m.geom(f).name.startswith("right_")) for f in feet}

  def measure(t, sub, d, action, target, tau, limited):
    d.qfrc_applied[2] = uplift * weight
    if sub != 0:
      return
    markers.append(d.geom_xpos[feet].copy())
    speed[t] = np.max(abs(d.qvel[6:]))
    for i, c in enumerate(d.contact):
      if 0 in c.geom and max(c.geom) in sides:
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        forces[t, sides[max(c.geom)]] += max(0.0, f[0])
    np.maximum(contact_peaks, abs(tau), out=contact_peaks)

  tr, stats = rollout(
    m,
    None,
    params,
    x,
    controller=controller,
    delay=delay,
    observer=measure,
    feedback_lag=True,
  )
  n = len(tr) - 1
  # Ignore first 100 ms of contact initialization for stance statistics.
  loads = forces[5:n] / weight
  toes = np.array(markers)
  stable = tr[-25:, 7:]
  error = float(np.max(abs(stable - controller.home)))
  spread = float(np.max(np.ptp(stable, axis=0)))
  cap = np.array([params[k]["effort"] for k in cfg["contract"]["names"]])
  stats.update(
    case=case,
    scenario=scenario,
    load_fraction=uplift,
    friction=friction,
    delay_frames=delay,
    gravity_entry=ground,
    imu_bias=tilt,
    foot_min_weight_fraction=loads.min(axis=0).tolist(),
    unsupported_ticks=int(np.sum(loads.min(axis=1) < 0.05)),
    xy_excursion_m=float(np.linalg.norm(tr[:, :2] - tr[0, :2], axis=1).max()),
    foot_m=float(np.linalg.norm(toes[:, :, :2] - toes[0, :, :2], axis=2).max()),
    end_error_rad=error,
    end_range_rad=spread,
    max_pd_ratio=float((contact_peaks[PD] / cap[PD]).max()),
    hold_ok=bool(stats["reason"] == "motion_end" and error < 0.008 and spread < 0.003),
    max_terminal_speed=float(speed[n - 25 : n].max()),
  )
  return tr, stats, forces[:n]


def run(root, *, ground=False):
  dest = root / ("stress" if ground else "ground")
  dest.mkdir(exist_ok=False)
  report = []
  for args in [
    ("feet", 0.0, False, 0, 1.0),
    ("imu", 0.0, True, 0, 1.0),
    ("low_friction", 0.0, False, 1, 0.65),
    ("line_3pct", 0.03, False, 0, 1.0),
    ("line_7pct", 0.07, False, 0, 1.0),
    ("combined_ground", 0.03, True, 1, 0.65),
  ]:
    for case in CASES:
      t, r, loads = trial(root, case, *args, ground=ground)
      np.savez_compressed(
        dest / (case + "-" + args[0] + ".npz"), trace=t, normal_load_n=loads
      )
      report.append(r)
      print(
        case,
        args[0],
        r["reason"],
        r["unsupported_ticks"],
        "cm/rad",
        round(100 * r["xy_excursion_m"], 2),
        round(100 * r["foot_m"], 2),
        round(r["end_error_rad"], 5),
        r["hold_ok"],
        flush=True,
      )
      (dest / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("--ground", action="store_true")
  run(**vars(p.parse_args()))
