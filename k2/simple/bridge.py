"""Controller-side codec and offline test, no shared memory or motion authority."""

import ctypes as ct
import json
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

LEG = "hip_roll hip_yaw hip_pitch knee_pitch ankle_pitch ankle_roll".split()
ARM = "shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_yaw wrist_pitch wrist_yaw".split()
WIRE = [
  f"{side}_{name}"
  for group in (LEG, ARM)
  for side in ("left", "right")
  for name in group
] + ["waist_yaw", "waist_roll", "head_yaw", "head_pitch"]


class Codec:
  def __init__(self, folder):
    cfg = json.loads((folder / "config.json").read_text())
    names = cfg["contract"]["names"]
    if (
      len(names) != 30 or set(names) != set(WIRE) or cfg["profile"] != "simple-bones-v1"
    ):
      raise ValueError("model contract")
    self.order = np.array([names.index(n) for n in WIRE])
    self.low, self.high = np.asarray(cfg["contract"]["bounds"]).T
    channels = [cfg["drives"][n] for n in names]
    self.scale = np.array([d["scale"] for d in channels])
    self.rest = np.array(json.loads((folder / "manifest.json").read_text())["rest"])
    self.gains = [
      np.asarray([d[k] if d["mode"] == "pd" else 0.0 for d in channels], dtype="d")
      for k in ("kp", "kd")
    ]
    self.lib = ct.CDLL(str((folder / "codec.so").resolve()))
    doubles = np.ctypeslib.ndpointer(dtype="d", ndim=1, flags="C_CONTIGUOUS")
    self.lib.decode.argtypes = [ct.c_char_p, ct.c_char_p] + [doubles] * 4
    self.lib.encode.argtypes = [doubles] * 3 + [ct.c_void_p]

  def encode(self, action):
    if (
      action.shape != (30,)
      or not np.isfinite(action).all()
      or (action > self.high + 1.0e-5).any()
      or (action < self.low - 1.0e-5).any()
    ):
      raise ValueError("invalid output")
    target = self.rest + self.scale * action
    buf = ct.create_string_buffer(708)
    if self.lib.encode(target, *self.gains, buf):
      raise ValueError("failed to pack")
    return buf.raw

  def decode(self, feedback, imu):
    if len(feedback) != 568 or len(imu) != 36:
      raise ValueError("unexpected state packet")
    q, dq, rpy, gyro = [np.empty(n) for n in (30, 30, 3, 3)]
    if self.lib.decode(feedback, imu, q, dq, rpy, gyro):
      raise ValueError("failed to unpack")
    return q, dq, rpy, gyro

  def check_packet(self, packet, action):
    motors = np.frombuffer(packet[:672], dtype="<f4").reshape(28, 6)
    word, yaw, ys, pitch, ps = struct.unpack("<idddd", packet[672:])
    if word != 3 or not (ys > 0 and ps > 0):
      raise ValueError("head defaults")
    np.testing.assert_array_equal(
      motors[:, 0], [9] * 12 + ([9] * 4 + [8] * 3) * 2 + [9, 9]
    )
    np.testing.assert_array_equal(motors[:, [1, 3]], np.zeros((28, 2)))
    np.testing.assert_array_equal(
      motors[:, 4:], np.stack(self.gains, axis=1)[self.order[:28]]
    )
    np.testing.assert_allclose(
      np.r_[motors[:, 2], yaw, pitch],
      (self.rest + self.scale * action)[self.order],
      atol=1e-6,
    )


def main(folder):
  import onnxruntime as ort
  from replay import digest, observation

  meta = json.loads((folder / "manifest.json").read_text())
  if meta["enabled"] is not False or any(
    digest(folder / f) != h for f, h in meta["sha256"].items()
  ):
    raise ValueError("bundle integrity")
  codec = Codec(folder)
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  sess = ort.InferenceSession(
    str(folder / "motion.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
  )
  report = {}
  for name in meta["cases"]:
    with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
      x = dict(z)
    last = np.zeros(30)
    previous = None
    hist = deque(maxlen=10)
    durations, errors = [], []
    for i, (s, v) in enumerate(zip(x["state"], x["vel"], strict=True)):
      q, dq = s[7:][codec.order], v[6:][codec.order]
      wire = np.zeros((28, 5), dtype="<f4")
      wire[:, 1] = q[:28]
      wire[:, 2] = dq[:28]
      state = wire.tobytes() + np.degrees(q[28:]).astype("<f4").tobytes()
      ori = Rotation.from_quat(s[[4, 5, 6, 3]]).as_euler("xyz")
      imu = np.r_[np.zeros(3), v[3:6], ori].astype("<f4").tobytes()
      start = time.perf_counter_ns()
      recovered, speed, rpy, omega = codec.decode(state, imu)
      speed[14:16] = 0 if not i else (recovered[14:16] - previous[14:16]) * 50
      previous = recovered
      quat = Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
      obs = observation(
        hist,
        np.r_[np.zeros(3), quat, recovered],
        np.r_[np.zeros(3), omega, speed],
        last,
        x,
        i,
        codec.rest,
      )
      y = sess.run(None, {"input": obs})[0][0]
      packet = codec.encode(y)
      durations.append((time.perf_counter_ns() - start) / 1.0e6)
      codec.check_packet(packet, y)
      np.testing.assert_allclose(recovered, s[7:], atol=1e-6)
      errors.append(np.max(abs((y - x["action"][i]) * codec.scale)))
      last = x["action"][i]
    report[name] = dict(
      frames=len(durations),
      latency_ms_p50_p99_max=np.percentile(durations, [50, 99, 100]).tolist(),
      target_difference_rad_p95_max=np.percentile(errors, [95, 100]).tolist(),
      late=sum(t > 20 for t in durations),
    )
  print(
    json.dumps(
      dict(enabled=False, source="simulated packets", step=meta["step"], cases=report),
      allow_nan=False,
    )
  )


if __name__ == "__main__":
  main(Path(__file__).resolve().parent)
