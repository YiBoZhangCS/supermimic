"""Quasi-static, two-axis adaptation of the K2 actor. No hardware access."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from k2.replay import digest, observation
from k2.simple.lift_limits import (
  AXES,
  EPS,
  RADIUS,
  SPAN,
  require,
  validate_step,
  within,
)

FOLDER = Path(__file__).resolve().parents[4] / "runtime/simple-1222/ckpt-30000"
MANIFEST = "6c3ccd26a7b9e4fc7f6c02341ada4bf627571dc446d1d930d1e0c0e689502b88"


class Actor:
  def __init__(self, folder=FOLDER):
    require(digest(folder / "manifest.json") == MANIFEST, "unreviewed package")
    meta = json.loads((folder / "manifest.json").read_text())
    for file in ("config.json", "motion.onnx"):
      require(digest(folder / file) == meta["sha256"][file], "checkpoint integrity")
    cfg = json.loads((folder / "config.json").read_text())
    self.stand = np.array(cfg["contract"]["stand"])
    self.home = self.stand[AXES]
    self.names = meta["names"]
    require(
      [self.names[i] for i in AXES] == ["left_shoulder_pitch", "left_elbow_pitch"],
      "joint order",
    )
    self.rest = np.array(meta["rest"])
    self.scale = np.array([cfg["drives"][n]["scale"] for n in self.names])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    self.model = ort.InferenceSession(
      str(folder / "motion.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    self.predict(np.tile(self.stand, (10, 1)), self.stand, "lift")

  def predict(self, history, last, direction):
    q = np.asarray(history, dtype=float)
    prev = np.asarray(last, dtype=float)
    require(
      q.shape == (10, 30)
      and np.isfinite(q).all()
      and prev.shape == (30,)
      and np.isfinite(prev).all(),
      "expected 10 finite Body30 observations and one previous target",
    )
    current = within(q[-1, AXES], self.home)
    end = self.home + (SPAN if direction == "lift" else 0)
    error = end - current
    if np.max(abs(error)) <= EPS:
      return None
    # STAND task endpoints only. Base upright / at rest, no gyro or angular
    # velocity observations. The 10 joint samples are measured, not simulated.
    # Per-axis output differences remove the actor's standing offset.
    inputs = []
    previous = (prev - self.rest) / self.scale
    for target in (current, end):
      pose = self.stand.copy()
      pose[AXES] = target
      ref = {
        "q": np.tile(pose, (46, 1)),
        "dq": np.zeros((46, 30)),
        "wxyz": np.tile([1.0, 0, 0, 0], (46, 1)),
      }
      hist = deque(maxlen=10)
      for row in q:
        x = observation(
          hist,
          np.r_[np.zeros(3), 1.0, 0.0, 0.0, 0.0, row],
          np.zeros(36),
          previous,
          ref,
          0,
          self.rest,
        )
      inputs.append(x)
    a, b = (self.model.run(None, {"input": x})[0][0] for x in inputs)
    raw = ((b - a) * self.scale)[AXES]
    require(np.isfinite(raw).all(), "nonfinite actor response")
    sign = 1 if direction == "lift" else -1
    # Smooth rate limit, one waypoint at a time. No motion if the actor
    # disagrees with remaining travel. No other axis can be proposed.
    delta = np.where(sign * error > EPS, np.maximum(sign * raw, 0.0), 0.0)
    delta = delta / np.sqrt(1 + np.dot(delta, delta) / RADIUS**2)
    goal = current + sign * np.minimum(delta, np.maximum(sign * error, 0.0))
    if np.max(abs(end - goal)) < 0.005 and np.linalg.norm(error) <= RADIUS:
      goal = np.where((delta > 0) & (sign * error > 0), end, goal)
    return validate_step(current, goal, self.home, direction)
