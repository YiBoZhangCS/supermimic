"""Constrained, two-foot SIMPLE position commissioning with the 30k actor."""

import json
import os
import struct
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
  from k2.replay import digest, observation
  from k2.simple.online import Controller
else:
  from online import Controller
  from replay import digest, observation

BUNDLE_HASH = "e9b95924f4bf5c88d2c4def8b518c43b41744c4aa14c2fdb121b6a81d25099fc"
ACTOR_HASH = "dbbac28a981155fac3126035f14120ca4d25f574c950129b82408e147b913adb"
CAP = np.array([0.040, 0.075, 0.060, 0.075, 0.060])
SLEW = np.array([0.027, 0.052, 0.043, 0.052, 0.043])
PAIR_CAP = np.array([0.0, 0.045, 0.035, 0.045, 0.035])
MOVED = [2, 3, 4, 8, 9, 10, 12, 15, 19, 22]


def check(ok, msg):
  if not ok:
    raise RuntimeError(msg)


def wire_angles(command):
  motors = np.frombuffer(command[:672], dtype="<f4").reshape(28, 6)
  check(
    np.all(motors[:, 0] == 8.0) and np.isfinite(motors[:, 2]).all(),
    "position mode required",
  )
  head = struct.unpack("<idddd", command[672:])
  check(head == (3, 0.0, 500.0, 0.0, 500.0), "head must stay in initial hold")
  return np.r_[motors[:, 2].astype(float), 0.0, 0.0]


def targets(start, g):
  out = start.copy()
  out[MOVED] += np.r_[np.tile([-0.5 * g[0], g[0], -0.5 * g[0]], 2), g[1:]]
  return out


class PositionPolicy:
  def __init__(self, folder, name):
    folder = Path(folder)
    self.pair = name == "pair"
    if self.pair:
      name = "bend"
    check(name in ("bend", "alternate"), "not a stationary reference")
    check(
      digest(folder / "manifest.json") == BUNDLE_HASH
      and digest(folder / "motion.onnx") == ACTOR_HASH,
      "wrong release",
    )
    c = Controller(folder, name)
    self.codec = c.codec
    self.ref = c.reference
    self.session = c.session
    self.worker = None

    # Use a second single-threaded inference for the neutral observation.
    # Keep the serialized path for development hosts without this CPU layout.
    if os.environ.get("K2_POSITION_PARALLEL") == "1":
      self.worker = ThreadPoolExecutor(
        max_workers=1, initializer=lambda: os.sched_setaffinity(0, {3})
      )
      self.worker.submit(self.infer, np.zeros((1, 1620), dtype=np.float32)).result(
        timeout=1
      )
    self.frames = len(self.ref["q"]) - 1
    check(self.frames == {"bend": 280, "alternate": 380}[name], "reference length")
    self.hold = np.tile(np.r_[self.ref["q"][0], np.zeros(30)], 10)
    check(np.allclose(self.ref["wxyz"], [1, 0, 0, 0]), "non-stationary base reference")
    self.hist = deque(maxlen=10)
    self.goal = np.zeros(5)
    self.start = None
    self.last_q = None
    self.stamp = None
    self.origin = None
    self.frame = 0
    self.commit_ns = None
    self.home = np.asarray(
      json.loads((folder / "config.json").read_text())["contract"]["stand"]
    )
    check(
      np.allclose(self.ref["q"][[0, -1]], self.home, atol=1e-6),
      "unexpected action endpoints",
    )

  def infer(self, x):
    return self.session.run(None, {"input": x})[0][0]

  def step(self, stamp, s, imu, cmd):
    q, dq, rpy, w = self.codec.decode(s, imu)
    target = wire_angles(cmd)
    if self.start is None:
      self.start = target.copy()
      self.origin = rpy[2]
      check(np.max(abs(q - self.home)) < 0.008, "not at initial pose")
    check(
      np.max(abs(target - targets(self.start, self.goal))) < 1e-6,
      "unconfirmed prior target",
    )
    dt = (stamp - self.stamp) * 1e-9 if self.stamp is not None else 0.02
    check(0.010 < dt < 0.030, "missed sample period")
    dq[14:16] = 0 if self.last_q is None else (q[14:16] - self.last_q[14:16]) / dt
    rpy[2] -= self.origin
    check(np.max(abs(rpy)) < 0.08 and np.max(abs(w)) < 0.4, "IMU guard")
    quat = Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]
    previous = np.empty(30)
    previous[self.codec.order] = target
    previous = (previous - self.codec.rest) / self.codec.scale
    if self.frame == 0:
      previous.fill(0.0)
    self.last_q = q.copy()
    self.stamp = stamp
    if self.frame < self.frames:
      x = observation(
        self.hist,
        np.r_[np.zeros(3), quat, q],
        np.r_[np.zeros(3), w, dq],
        previous,
        self.ref,
        self.frame,
        self.codec.rest,
      )
      # Same measured history, different motion conditioning. Never reinterpret
      # the training PD equilibrium as an absolute position setpoint.
      baseline = x.copy()
      baseline[0, 960:1560] = self.hold
      if self.worker is None:
        act, stay = self.infer(x), self.infer(baseline)
      else:
        future = self.worker.submit(self.infer, baseline)
        act = self.infer(x)
        stay = future.result(timeout=0.016)
      for v in (act, stay):
        check(
          v.shape == (30,)
          and np.isfinite(v).all()
          and (v >= self.codec.low - 1e-5).all()
          and (v <= self.codec.high + 1e-5).all(),
          "invalid ONNX output",
        )
      delta = (act - stay) * self.codec.scale
      # Symmetric shallow flexion; hip/ankle compensation preserves sole pitch.
      request = np.clip(
        np.r_[0.5 * (delta[3] + delta[9]), delta[[16, 19, 23, 26]]], 0.0, CAP
      )
      if self.pair:
        # Isolate shoulder and elbow pitch from the small bilateral reference.
        request = np.minimum(request, PAIR_CAP)
    else:
      request = np.zeros(5)
    if self.frame == 0:
      request.fill(0.0)
    # Do not allocate time used by the preceding inference to actuator travel.
    since_ack = dt if self.commit_ns is None else (stamp - self.commit_ns) * 1e-9
    check(since_ack > 0, "prior acknowledgement is not earlier than this observation")
    limit = SLEW * min(since_ack + 0.007, dt, 0.02)
    self.goal = np.clip(
      self.goal + np.clip(request - self.goal, -limit, limit), 0.0, CAP
    )
    self.frame += 1
    return self.goal.copy(), target, q[self.codec.order]
