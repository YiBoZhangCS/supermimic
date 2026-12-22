"""Timed x86 verification of mixed-drive packets. No command IPC or motor API."""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

if __package__:
  from k2.simple.hybrid import CASES, Hybrid
  from k2.simple.online import simulate_packets
else:
  from hybrid import CASES, Hybrid
  from online import simulate_packets

LEG_KP = [400, 250, 200, 200, 60, 60]
LEG_KD = [30, 30, 15, 30, 10, 10]
KP = np.array(LEG_KP * 2 + [100, 100, 100, 60, 0, 0, 0] * 2 + [100, 200])
KD = np.array(LEG_KD * 2 + [10, 10, 10, 8, 0, 0, 0] * 2 + [10, 15])
MODES = np.where(KP == 0, 8, 9)


def decode_command(packet, order):
  if not np.array_equal(np.sort(order), np.arange(30)):
    raise ValueError("joint mapping")
  if len(packet) != 708:
    raise ValueError("packet length")
  motors = np.frombuffer(packet[:672], dtype="<f4").reshape(28, 6)
  h = struct.unpack("<idddd", packet[672:])
  if (
    not np.isfinite(motors).all()
    or not np.isfinite(h).all()
    or not np.array_equal(motors[:, 0], MODES)
    or not np.array_equal(motors[:, 4], KP)
    or not np.array_equal(motors[:, 5], KD)
    or np.any(motors[:, [1, 3]])
    or h[0] != 3
    or h[2] != 500
    or h[4] != 500
  ):
    raise ValueError("wrong gain, mode, head, velocity or feedforward")
  result = np.empty(30)
  result[order] = np.r_[motors[:, 2], h[1], h[3]]
  return result


def verify(folder, case, profile, *, paced=True):
  if profile not in ("support", "unloaded", "ground"):
    raise ValueError("unknown support")
  scenario = "suspension_proxy" if profile == "unloaded" else "nominal"
  weights = "support" if profile == "ground" else profile
  with np.load(folder / "trials" / (weights + ".npz"), allow_pickle=False) as f:
    gains = dict(f)
  with np.load(folder / "trials" / f"{case}-{scenario}.npz", allow_pickle=False) as f:
    state = f["trace"][:-1]
    velocity = f["vel"]
    expected = f["target"]
    net = f["raw"]
  if not all(np.isfinite(a).all() for a in (state, velocity, expected, net)):
    raise ValueError("invalid reference data")
  ctrl = Hybrid(folder / "raw", case, gains, unloaded=profile == "unloaded")
  if (ctrl.sole_rp is not None) != (profile == "ground"):
    raise ValueError("unexpected entry profile")
  if len(state) != len(ctrl.reference["q"]) - 1:
    raise ValueError("incomplete or truncated trial")
  packets = [
    simulate_packets(q[7:], v[6:], q[3:7], v[3:6], ctrl.codec.order)
    for q, v in zip(state, velocity, strict=True)
  ]
  # Warm up a separate controller without polluting policy history.
  warm = Hybrid(folder / "raw", case, gains, unloaded=profile == "unloaded")
  previous = np.zeros(30)
  for i in range(10):
    ns = i * 20_000_000
    a, b = warm.step(
      *packets[i], sample_ns=ns, imu_ns=ns, now_ns=ns, previous_action=previous
    )
    decode_command(b, ctrl.codec.order)
    previous = a
  prior = np.zeros(30)
  elapsed = []
  late = 0
  max_diff = 0.0
  max_actor = 0.0
  begin = time.monotonic_ns()
  for i, packet in enumerate(packets):
    stamp = i * 20_000_000
    if paced:
      remain = begin + stamp - time.monotonic_ns()
      if remain > 0:
        time.sleep(remain * 1.0e-9)
    t = time.monotonic_ns()
    action, encoded = ctrl.step(
      *packet, sample_ns=stamp, imu_ns=stamp, now_ns=stamp, previous_action=prior
    )
    target = decode_command(encoded, ctrl.codec.order)
    prior = (target - ctrl.codec.rest) / ctrl.codec.scale
    end = time.monotonic_ns()
    elapsed.append((end - t) * 1.0e-6)
    late += int(end > begin + stamp + 20_000_000) if paced else 0
    max_diff = max(max_diff, float(np.max(np.abs(target - expected[i]))))
    max_actor = max(max_actor, float(np.max(np.abs(ctrl.raw - net[i]))))
    if not np.isfinite(action).all() or max_diff > 1.0e-4 or max_actor > 1.0e-4:
      raise ValueError(f"output mismatch frame {i} {max_diff} {max_actor}")
  return dict(
    case=case,
    profile=profile,
    motor_output=False,
    frames=len(elapsed),
    pd=22,
    position=8,
    target_max_error_rad=max_diff,
    raw_max_error=max_actor,
    elapsed_ms_p50_p95_max=np.percentile(elapsed, [50, 95, 100]).tolist(),
    missed_deadlines=late if paced else None,
    period_ms=20,
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("case", choices=CASES)
  p.add_argument("profile", choices=("support", "unloaded", "ground"))
  args = p.parse_args()
  result = verify(Path(__file__).resolve().parent, args.case, args.profile)
  print(json.dumps(result, allow_nan=False), flush=True)
  if result["missed_deadlines"]:
    raise SystemExit("板端计时未通过，未写入电机")
