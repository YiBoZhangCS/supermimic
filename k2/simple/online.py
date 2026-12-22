"""SIMPLE policy step: timestamped feedback in, candidate SDK bytes out.

No bus access, state transitions, control lease or enable requests. A deployment
host must own the feedback clock and confirm the command that was applied.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

if __package__:
  from k2.replay import digest, observation
  from k2.simple.bridge import Codec
else:
  from bridge import Codec
  from replay import digest, observation


class Controller:
  def __init__(self, folder, case, *, shared=None):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["enabled"] is not False or case not in manifest["cases"]:
      raise ValueError("invalid bundle or case")
    for file, sha in manifest["sha256"].items():
      if Path(file).name != file or digest(folder / file) != sha:
        raise ValueError("checksum: " + file)
    self.codec = Codec(folder)
    with np.load(folder / (case + ".npz"), allow_pickle=False) as a:
      self.reference = {k: a[k] for k in ("q", "dq", "wxyz")}
      if list(a["names"]) != manifest["names"]:
        raise ValueError("joint names")
    self.hist = deque(maxlen=10)
    self.t = 0
    self.previous_q = None
    self.previous_ns = None
    self.imu_ns = None
    self.yaw_offset = None
    self.failed = False
    self.model_hash = manifest["sha256"]["motion.onnx"]
    if shared is not None:
      if shared.model_hash != self.model_hash:
        raise ValueError("cannot share different sessions")
      self.session = shared.session
      return
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    self.session = ort.InferenceSession(
      str(folder / "motion.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    self.session.run(None, {"input": np.zeros((1, 1620), np.float32)})

  def step(self, state, imu, *, sample_ns, imu_ns, now_ns, previous_action):
    """One-shot ordered stream. Abort on stale/invalid inputs. No frozen last packet."""
    if self.failed:
      raise RuntimeError("controller stopped")
    try:
      if self.t >= len(self.reference["q"]) - 1:
        raise StopIteration
      if any(not isinstance(v, int) or v < 0 for v in (sample_ns, imu_ns, now_ns)):
        raise ValueError("timestamps")
      if not (
        0 <= now_ns - sample_ns < 20_000_000 and 0 <= now_ns - imu_ns < 20_000_000
      ):
        raise ValueError("feedback older than the policy period")
      if self.imu_ns is not None and imu_ns <= self.imu_ns:
        raise ValueError("old imu stamp")
      if self.previous_ns is not None and not (
        10_000_000 < sample_ns - self.previous_ns < 30_000_000
      ):
        raise ValueError("non-monotonic or missed frame")
      prev = np.asarray(previous_action, dtype=float)
      if prev.shape != (30,) or not np.isfinite(prev).all():
        raise ValueError("previous action")
      if self.t == 0 and np.any(prev != 0):
        raise ValueError("history must begin at reset")
      q, dq, rpy, w = self.codec.decode(state, imu)
      if self.previous_ns is None:
        dq[14:16] = 0.0
        # Align only initial heading. Preserve measured roll and pitch.
        self.yaw_offset = (
          rpy[2]
          - Rotation.from_quat(self.reference["wxyz"][0, [1, 2, 3, 0]]).as_euler("xyz")[
            2
          ]
        )
      else:
        dq[14:16] = (
          (q[14:16] - self.previous_q[14:16]) * 1.0e9 / (sample_ns - self.previous_ns)
        )
      rpy[2] -= self.yaw_offset
      quat = Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
      obs = observation(
        self.hist,
        np.r_[np.zeros(3), quat, q],
        np.r_[np.zeros(3), w, dq],
        prev,
        self.reference,
        self.t,
        self.codec.rest,
      )
      action = self.session.run(None, {"input": obs})[0][0]
      packet = self.codec.encode(action)
      self.measurement = q, dq, rpy, w
      self.previous_q = q
      self.previous_ns = sample_ns
      self.imu_ns = imu_ns
      self.t += 1
      return action, packet
    except Exception:
      self.failed = True
      raise


def simulate_packets(q, dq, quat, gyro, order):
  wire = np.zeros((28, 5), dtype="<f4")
  wire[:, 1] = q[order[:28]]
  wire[:, 2] = dq[order[:28]]
  state = wire.tobytes() + np.degrees(q[order[28:]]).astype("<f4").tobytes()
  ori = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_euler("xyz")
  return state, np.r_[np.zeros(3), gyro, ori].astype("<f4").tobytes()


def loopback(folder):
  """Test the controller adapter without opening a hardware endpoint."""
  import time

  folder = Path(folder)
  manifest = json.loads((folder / "manifest.json").read_text())
  report = {}
  for name in manifest["cases"]:
    c = Controller(folder, name)
    elapsed = []
    with np.load(folder / (name + ".npz"), allow_pickle=False) as clip:
      q = clip["state"]
      v = clip["vel"]
      applied = clip["action"]
    for i in range(len(applied)):
      state, imu = simulate_packets(
        q[i, 7:], v[i, 6:], q[i, 3:7], v[i, 3:6], c.codec.order
      )
      stamp = i * 20_000_000
      start = time.perf_counter_ns()
      y, packet = c.step(
        state,
        imu,
        sample_ns=stamp,
        imu_ns=stamp,
        now_ns=stamp,
        previous_action=applied[i - 1] if i else np.zeros(30),
      )
      elapsed.append((time.perf_counter_ns() - start) * 1e-6)
      c.codec.check_packet(packet, y)
    report[name] = dict(
      frames=len(elapsed),
      ms_p50_p95_p99_max=np.percentile(elapsed, [50, 95, 99, 100]).tolist(),
      late=sum(x > 20 for x in elapsed),
    )
  for mode in ("late", "repeat", "nan", "short", "bad_imu"):
    c = Controller(folder, name)
    state, imu = simulate_packets(
      q[0, 7:], v[0, 6:], q[0, 3:7], v[0, 3:6], c.codec.order
    )
    args = dict(sample_ns=0, imu_ns=0, now_ns=0, previous_action=np.zeros(30))
    if mode == "repeat":
      c.step(state, imu, **args)
    if mode == "late":
      args["now_ns"] = 21_000_000
    if mode == "nan":
      args["previous_action"][0] = np.nan
    if mode == "short":
      state = state[:-1]
    if mode == "bad_imu":
      imu = imu[:-4] + np.float32(np.nan).tobytes()
    try:
      c.step(state, imu, **args)
    except ValueError:
      pass
    else:
      raise AssertionError(mode)
    if not c.failed:
      raise AssertionError("unlatched fault")
  print(
    json.dumps(
      dict(enabled=False, case_stats=report, fault_injection=5), allow_nan=False
    )
  )


if __name__ == "__main__":
  loopback(Path(__file__).resolve().parent)
