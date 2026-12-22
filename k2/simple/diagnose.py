"""Compare held and moving observations without connecting to the robot."""

import argparse
import json
from pathlib import Path

import numpy as np

from k2.simple.online import Controller, simulate_packets

RECORD = np.dtype([("ns", "<i8"), ("state", "V568"), ("imu", "V36")])


def compare(folder: Path, recording: Path):
  if recording.stat().st_size % RECORD.itemsize:
    raise ValueError("truncated sample")
  data = np.fromfile(recording, dtype=RECORD)
  if not 2 <= len(data) <= 550:
    raise ValueError("expected 2..550 consecutive 50 Hz records")
  with np.load(folder / "hold.npz", allow_pickle=False) as clip:
    q, dq, names = clip["state"], clip["vel"], clip["names"]
  result = {}
  for case in ("measured", "frozen", "moving", "measured_hold_history"):
    c = Controller(folder, "hold")
    prev = np.zeros(30)
    delta = []
    for i, sample in enumerate(data):
      stamp = int(sample["ns"])
      if case.startswith("measured"):
        wire, imu = sample["state"].tobytes(), sample["imu"].tobytes()
      else:
        j = 0 if case == "frozen" else i
        wire, imu = simulate_packets(
          q[j, 7:], dq[j, 6:], q[j, 3:7], dq[j, 3:6], c.codec.order
        )
      if i and case == "measured_hold_history":
        # Sensitivity control only. No actual applied command in this recording.
        prev = (c.previous_q - c.codec.rest) / c.codec.scale
      prev, _ = c.step(
        wire, imu, sample_ns=stamp, imu_ns=stamp, now_ns=stamp, previous_action=prev
      )
      delta.append(np.abs(c.codec.rest + c.codec.scale * prev - c.previous_q))
    delta = np.array(delta)
    maxima = delta.max(axis=1)
    result[case] = dict(
      frames=len(delta),
      first_rad=maxima[0],
      median_rad=np.median(maxima),
      max_rad=maxima.max(),
      peak_axis=names[delta.max(axis=0).argmax()],
      ankle_median_rad=np.median(delta[:, list(names).index("right_ankle_pitch")]),
    )
  return result


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("folder", type=Path)
  p.add_argument("recording", type=Path)
  print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))
