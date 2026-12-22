"""Common clip, measured return and 708-byte packet checks. No device I/O."""

import numpy as np

if __package__:
  from k2.simple.hybrid import LENGTHS, RETURN
  from k2.simple.hybrid_check import decode_command
else:
  from hybrid import LENGTHS, RETURN
  from hybrid_check import decode_command


def schedule(case):
  """Map cumulative packet indices to a sequence of standing-to-standing clips."""
  names = case.split(",")
  if not 1 <= len(names) <= 8 or not all(k in LENGTHS for k in names):
    raise ValueError("expected one to eight known references")
  start = 0
  cuts = {}
  for name in names:
    cuts[start] = name
    start += LENGTHS[name] + RETURN
  return cuts, start


def return_stats(positions, home, v):
  a = np.asarray(positions)
  if a.shape != (25, 30):
    raise ValueError("incomplete return window")
  err = float(abs(a - home).max())
  span = float(np.ptp(a, axis=0).max())
  speed = float(np.max(abs(v)))
  return dict(
    error_rad=err,
    range_rad=span,
    speed_rad_s=speed,
    settled=bool(err < 0.008 and span < 0.003 and speed < 0.01),
  )


def inspect(packet, codec, prev):
  target = decode_command(packet, codec.order)
  a = (target - codec.rest) / codec.scale
  if not (np.all(a >= codec.low - 1e-5) and np.all(a <= codec.high + 1e-5)):
    raise ValueError("proposal bounds")
  if prev is not None and abs(target - prev).max() > 0.035001:
    raise ValueError("proposal step")
  return target
