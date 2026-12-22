"""Shared bounds for one STAND left-arm experiment. All angles are radians."""

import numpy as np

AXES = [16, 19]
SPAN = np.array([0.32, 0.19])
RADIUS = 0.025
EPS = 0.002
TRACK = 0.0025
MAX_SEGMENTS = 30


def require(ok, why):
  if not ok:
    raise RuntimeError(why)


def within(angles, home):
  current = np.asarray(angles, dtype=float)
  require(
    current.shape == (2,) and np.isfinite(current).all(),
    "invalid shoulder/elbow angles",
  )
  delta = current - home
  require(
    (delta >= -EPS).all() and (delta <= SPAN + EPS).all(), "outside the lift corridor"
  )
  return current


def validate_step(current, desired, home, direction):
  require(direction in ("lift", "lower"), "direction")
  now = within(current, home)
  goal = within(desired, home)
  change = goal - now
  require(0.0005 <= np.linalg.norm(change) <= RADIUS + 1e-7, "invalid step length")
  require(
    np.all(change * (1 if direction == "lift" else -1) >= -1e-7), "reverse command"
  )
  require(np.all(goal >= home - EPS) and np.all(goal <= home + SPAN + EPS), "goal")
  return goal
