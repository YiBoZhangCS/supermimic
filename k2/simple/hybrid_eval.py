"""Evaluate the full packet path without connecting to the robot or a bus."""

import argparse
import json
import os
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from k2.replay import digest
from k2.simple.compact import foot_markers
from k2.simple.hybrid import CASES, PD, POS, RETURN, Hybrid
from k2.simple.physics import rollout, scene
from k2.simple.support import balance_gains, sole_rp
from k2.simple.whole_motion import whole_reference


def extend(x):
  return {
    k: np.vstack([v, np.tile(v[-1], (RETURN, 1))])
    if isinstance(v, np.ndarray) and v.ndim == 2
    else v
    for k, v in x.items()
  }


def evaluate(source, out, *, ground=False):
  out.mkdir(exist_ok=False, parents=True)
  meta = json.loads((source / "manifest.json").read_text())
  cfg = json.loads((source / "config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  params = cfg["drives"]
  spec = cfg["contract"]
  m = scene(asset, params)
  gains = balance_gains(m, cfg)
  if ground:
    gains["sole_rp"] = sole_rp(m, cfg["contract"]["stand"])
  else:
    rig = balance_gains(m, cfg, unloaded=True)
    np.savez(out / "unloaded.npz", **rig)
  np.savez(out / "support.npz", **gains)
  refs = {case: extend(whole_reference(spec, case, asset)) for case in CASES}
  for f in ("motion.onnx", "config.json", "codec.so"):
    shutil.copyfile(source / f, out / f)
  report = []
  cap = np.asarray([params[n]["effort"] for n in spec["names"]])
  for scenario, delay, bias, mass in (
    ("nominal", 0, 0.0, 0.0),
    ("delay", 1, 0.0, 0.0),
    ("mass", 0, 0.0, 0.98),
    ("bias", 0, 0.005, 0.0),
    ("combined", 1, 0.005, 0.98),
    ("pd_lag_1ms", 0, 0.0, 0.0),
    ("suspension_proxy", 0, 0.0, 0.0),
    ("unloaded_delay", 1, 0.0, 0.0),
    ("unloaded_mass", 0, 0.0, 0.98),
    ("unloaded_bias", 0, 0.005, 0.0),
    ("unloaded_lag", 1, 0.005, 0.98),
  ):
    suspended = scenario == "suspension_proxy" or scenario.startswith("unloaded_")
    if ground and suspended:
      continue
    rng = np.random.default_rng(1222)
    m = scene(asset, params)
    feet = foot_markers(m)
    if mass:
      m.body_mass[1] += mass
      mj.mj_setConst(m, mj.MjData(m))
    for case in CASES:
      motion = dict(refs[case])
      if suspended:
        motion["root_pos_w"] = motion["root_pos_w"].copy()
        motion["root_pos_w"][:, 2] += 0.20
      controller = Hybrid(source, case, rig if suspended else gains, unloaded=suspended)
      records = []
      toe = []
      peak = np.zeros(30)
      no_contact = 0
      collisions = 0
      qbias = rng.uniform(-bias, bias, 30)

      def measure(
        t,
        sub,
        d,
        action,
        target,
        tau,
        limited,
        *,
        suspended=suspended,
        m=m,
        motion=motion,
        peak=peak,
        records=records,
        controller=controller,
        toe=toe,
        feet=feet,
      ):
        nonlocal no_contact, collisions
        if suspended:
          # Sensitivity test only: compliant pelvis support, feet clear.
          d.qfrc_applied[:3] = (
            np.array([0.0, 0.0, m.body_mass.sum() * 9.81])
            - 16000 * (d.qpos[:3] - motion["root_pos_w"][0])
            - 1300 * d.qvel[:3]
          )
          d.qfrc_applied[3:6] = -4200 * d.qpos[4:7] - 200 * d.qvel[3:6]
        np.maximum(peak, abs(tau), out=peak)
        if sub == 0:
          records.append(
            (
              d.qpos.copy(),
              d.qvel.copy(),
              action.copy(),
              target.copy(),
              controller.raw.copy(),
            )
          )
          toe.append(d.geom_xpos[feet].copy())
          no_contact += int(not any(0 in c.geom for c in d.contact))
          collisions += int(
            any(0 not in c.geom or max(c.geom) not in feet for c in d.contact)
          )

      trace, stats = rollout(
        m,
        None,
        params,
        motion,
        controller=controller,
        delay=delay,
        bias=qbias,
        observer=measure,
        feedback_lag=scenario in ("pd_lag_1ms", "unloaded_lag"),
      )
      state, vel, acted, target, raw = map(np.stack, zip(*records, strict=True))
      count = len(trace)
      end = min(controller.end + 1, count)
      error = trace[:end, 7:] - motion["joint_pos"][:end]
      h = np.asarray(spec["stand"])
      terminal = trace[-25:, 7:]
      home_max = float(abs(terminal - h).max())
      stable = float(np.ptp(terminal, axis=0).max())
      marker = np.asarray(toe)
      travel = (
        np.ptp(trace[50 : max(end - 50, 51), 7:], axis=0) if end > 101 else np.zeros(30)
      )
      stats.update(
        name=case,
        scenario=scenario,
        delay=delay,
        motion_frames=end,
        active_rmse_deg=float(np.degrees(np.sqrt(np.mean(error**2)))),
        pd_rmse_deg=float(np.degrees(np.sqrt(np.mean(error[:, PD] ** 2)))),
        position_rmse_deg=float(np.degrees(np.sqrt(np.mean(error[:, POS] ** 2)))),
        end_home_rad=home_max,
        end_range_rad=stable,
        home_ok=bool(
          stats["reason"] == "motion_end" and stable < 0.003 and home_max < 0.008
        ),
        span_deg=np.degrees(travel).tolist(),
        above_one_deg=int(np.count_nonzero(np.degrees(travel) > 1)),
        foot_xy_max_m=float(
          np.linalg.norm(marker[:, :, :2] - marker[0, :, :2], axis=2).max()
        ),
        raw_pd_peak_nm=float(peak[PD].max()),
        pd_effort_ratio=float(max(peak[PD] / cap[PD])),
        no_contact_frames=no_contact,
        other_contact_frames=collisions,
        leg_speed_rad_s=float(abs(vel[:, 6:18]).max()),
        terminal_speed_rad_s=float(abs(vel[-25:, 6:]).max()),
        max_applied_speed=float(np.max(np.abs(vel[:, 6:]))),
        slew_limited=controller.limited,
      )
      report.append(stats)
      np.savez_compressed(
        out / f"{case}-{scenario}.npz",
        trace=trace,
        vel=vel,
        action=acted,
        target=target,
        raw=raw,
      )
      if scenario == "nominal":
        with np.load(source / (case + ".npz"), allow_pickle=False) as original:
          for f, field in (
            ("q", "joint_pos"),
            ("dq", "joint_vel"),
            ("wxyz", "root_quat_w"),
          ):
            np.testing.assert_array_equal(
              motion[field][: controller.end + 1], original[f]
            )
        np.savez_compressed(
          out / f"{case}.npz",
          trace=trace,
          state=state,
          vel=vel,
          action=acted,
          target=target,
          raw=raw,
          names=spec["names"],
          root=motion["root_pos_w"],
          wxyz=motion["root_quat_w"],
          q=motion["joint_pos"],
          dq=motion["joint_vel"],
        )
        meta["cases"][case] = stats
      print(
        case,
        scenario,
        stats["reason"],
        "tracked/30",
        stats["above_one_deg"],
        "RMSE/pos/peak/root/home/maxspeed",
        np.round(
          [
            stats[k]
            for k in (
              "active_rmse_deg",
              "position_rmse_deg",
              "pd_effort_ratio",
              "root_xy_max_m",
              "end_home_rad",
              "max_applied_speed",
            )
          ],
          4,
        ),
        stats["home_ok"],
        flush=True,
      )
  meta.update(
    enabled=False,
    profile="hybrid-bench",
    ground=ground,
    return_frames=RETURN,
    sha256={f.name: digest(f) for f in out.iterdir() if "-" not in f.name},
  )
  (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
  (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("source", type=Path)
  p.add_argument("out", type=Path)
  p.add_argument("--ground", action="store_true")
  evaluate(**vars(p.parse_args()))
