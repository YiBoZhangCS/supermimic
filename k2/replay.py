"""Portable CPU replay of a recorded K2 simulation. No device, network or control API."""

import argparse
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(history, state, vel, previous, reference, t, zero):
  base = Rotation.from_quat(state[[4, 5, 6, 3]])
  frame = np.concatenate(
    (base.inv().apply([0.0, 0.0, -1.0]), vel[3:6], state[7:] - zero, vel[6:], previous)
  )
  if (
    frame.shape != (96,)
    or not np.isfinite(frame).all()
    or abs(np.linalg.norm(state[3:7]) - 1) > 1e-3
  ):
    raise ValueError("bad proprioception or orientation")
  history.append(frame)
  while len(history) < 10:
    history.append(frame)
  indices = np.minimum(t + 5 * np.arange(10), len(reference["q"]) - 1)
  future = np.concatenate([reference["q"][indices], reference["dq"][indices]], axis=1)
  orientation = base.inv() * Rotation.from_quat(
    reference["wxyz"][indices][:, [1, 2, 3, 0]]
  )
  terms = np.split(np.asarray(history), [3, 6, 36, 66], axis=1)
  x = np.concatenate(
    [v.ravel() for v in terms]
    + [future.ravel(), orientation.as_matrix()[:, :, :2].ravel()]
  )
  if x.shape != (1620,) or not np.isfinite(x).all():
    raise ValueError("invalid motion window")
  return x[None].astype(np.float32)


def verify(folder):
  manifest = json.loads((folder / "manifest.json").read_text())
  if (
    manifest["mode"] != "offline"
    or manifest["policy_hz"] != 50
    or manifest["enabled"] is not False
  ):
    raise ValueError("offline 50 Hz bundle required")
  for name, sha in manifest["sha256"].items():
    if Path(name).name != name or digest(folder / name) != sha:
      raise ValueError("checksum: " + name)
  cfg = json.loads((folder / "config.json").read_text())
  if (
    cfg["sha"] != manifest["train_sha"] or cfg["contract"]["names"] != manifest["names"]
  ):
    raise ValueError("source or joint mapping")
  names = manifest["names"]
  zero = np.array(manifest["rest"])
  scale = np.array([cfg["drives"][key]["scale"] for key in names])
  low, high = np.asarray(cfg["contract"]["bounds"]).T
  options = ort.SessionOptions()
  options.intra_op_num_threads = 2
  options.inter_op_num_threads = 1
  session = ort.InferenceSession(
    str(folder / "motion.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
  )
  if [(v.name, v.shape) for v in session.get_inputs()] != [("input", [1, 1620])] or [
    v.shape for v in session.get_outputs()
  ] != [[1, 30]]:
    raise ValueError("unexpected ONNX signature")
  times = []
  errors = []
  target_errors = []
  for name, case in manifest["cases"].items():
    with np.load(folder / (name + ".npz"), allow_pickle=False) as clip:
      r = dict(clip)
    count = case["frames"] - 1
    if (
      count < 1
      or r["action"].shape != (count, 30)
      or list(r["names"]) != names
      or len(r["q"]) != case["reference_frames"]
    ):
      raise ValueError("trace mismatch: " + name)
    history = deque(maxlen=10)
    prev = np.zeros(30)
    for i in range(count):
      start = time.perf_counter_ns()
      x = observation(history, r["state"][i], r["vel"][i], prev, r, i, zero)
      y = session.run(None, {"input": x})[0][0]
      target = zero + scale * y
      times.append((time.perf_counter_ns() - start) / 1e6)
      if not np.isfinite(y).all() or (y < low - 1e-5).any() or (y > high + 1e-5).any():
        raise ValueError("target limits")
      errors.append(np.max(np.abs(y - r["action"][i])))
      target_errors.append(np.max(np.abs(target - r["target"][i])))
      # Replay the action the simulator actually applied, never a new command.
      prev = r["action"][i]
    print(name, count, case["reason"], flush=True)
  if (
    not np.isfinite(errors + target_errors).all()
    or max(errors) > 1e-4
    or max(target_errors) > 1e-4
  ):
    raise ValueError("replay mismatch")
  return dict(
    step=manifest["step"],
    enabled=False,
    frames=len(times),
    action_error=float(max(errors)),
    target_error_rad=float(max(target_errors)),
    runtime=ort.__version__,
    latency_ms_p50_p95_p99_max=np.percentile(times, [50, 95, 99, 100]).tolist(),
    over_20ms=sum(t > 20 for t in times),
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("bundle", type=Path)
  print(json.dumps(verify(p.parse_args().bundle), allow_nan=False))
