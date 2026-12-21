import numpy as np
import pytest
import torch
from supersonic.asset import BODY30, REST

from k2.contract import Envelope, lag_batch
from k2.replay import observation


def test_applied_history_and_gradient():
  env = Envelope({"bounds": [[-1, 1]] * 30})
  x = torch.ones((6, 30), requires_grad=True)
  prev = torch.zeros_like(x)
  alpha = lag_batch(6, "cpu")
  applied = env.simulate(x * 0.8, prev, alpha)
  torch.testing.assert_close(
    applied[:, 0], torch.tensor([0.8, 0.8, 0.8, 0.8, 0.56, 0.4])
  )
  applied.sum().backward()
  torch.testing.assert_close(x.grad, 0.8 * alpha.expand_as(x))
  assert env.simulate(-10 * x, prev, alpha).max() == -1
  assert env(10 * x).min() == 1


def test_history_layout_and_clip_boundary():
  from collections import deque

  q = np.arange(31 * 30).reshape(31, 30)
  ref = dict(q=q, dq=-q, wxyz=np.tile([1.0, 0, 0, 0], (31, 1)))
  hist = deque(maxlen=10)
  s = np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, REST]
  x = observation(hist, s, np.zeros(36), np.ones(len(BODY30)), ref, 29, REST)
  assert x.shape == (1, 1620)
  np.testing.assert_array_equal(x[0, 660:960], np.ones(300))
  np.testing.assert_array_equal(x[0, 960:990], q[29])
  np.testing.assert_array_equal(x[0, 1500:1530], q[-1])
  np.testing.assert_array_equal(x[0, -6:], [1, 0, 0, 1, 0, 0])
  s[3] = 0.2
  with pytest.raises(ValueError):
    observation(hist, s, np.zeros(36), np.ones(30), ref, 0, REST)


def test_invalid_limits():
  with pytest.raises(ValueError):
    Envelope({"bounds": [[0, 1]] * 29})
  with pytest.raises(ValueError):
    Envelope({"bounds": [[0, np.nan]] * 30})


def test_head_geometry_pitch():
  from scipy.spatial.transform import Rotation

  from k2.pitch import corrected

  for angle in [-0.15, 0.0, 0.33]:
    n = 8
    rot = Rotation.from_euler("y", angle)

    def batch(v, rot=rot, n=n):
      return np.tile(rot.apply(v), (n, 1))

    p = dict(
      Head=batch([0, 0, 0]),
      HeadEnd=batch([0, 0, 0.16]),
      LeftEye=batch([0.08, 0.03, 0.044]),
      RightEye=batch([0.08, -0.03, 0.044]),
    )
    y = corrected(p, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)), np.zeros((n, 2)))
    np.testing.assert_allclose(y[:, 0], angle, atol=1e-6)
    np.testing.assert_allclose(y[:, 1], 0.0, atol=1e-6)


def test_ranking_penalizes_head_error():
  from k2.evaluate import deployment_score

  cfg = dict(step=500, score=0.9, finished=64)
  rows = [
    dict(name=n, reason="motion_end", pitch_rmse_deg=2, wrist_p95_m=0.10)
    for n in ["hold", "arm_probe", "standwalk"] + [str(i) for i in range(10)]
  ]
  platform = dict(step=500, matched=False, rows=rows)
  s = deployment_score(cfg, platform)
  assert (s["demo_finished"], s["combined_finished"]) == (3, 77)
  for r in rows[:3]:
    r["pitch_rmse_deg"] = 32
  assert deployment_score(cfg, platform)["ranking"] < s["ranking"]
