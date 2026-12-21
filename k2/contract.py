"""K2 simulation target limits in joint space. No shared memory or driver API."""

import torch
from torch import nn

# Research proxy. Not a claim about firmware or the installed motor mapping.
LOWER = {
  "left_hip_roll": -0.1,
  "right_hip_roll": -0.1,
  "left_knee_pitch": 0.1,
  "right_knee_pitch": 0.1,
  "right_hip_pitch": -0.54,
}
ALPHAS = (1.0, 1.0, 1.0, 1.0, 0.7, 0.5)


def specification(model, names, rest, drives):
  if len(names) != 30 or list(drives) != list(names) or not LOWER.keys() <= set(names):
    raise ValueError("K2 joint order")
  result = []
  for name, zero in zip(names, rest, strict=True):
    lo, hi = map(float, model.joint(name).range)
    lo = max(lo, LOWER.get(name, lo))
    scale = drives[name]["scale"]
    if not (lo <= zero <= hi and scale > 0 and model.joint(name).limited[0]):
      raise ValueError(name)
    result.append([float((lo - zero) / scale), float((hi - zero) / scale)])
  return dict(names=list(names), bounds=result, lag_mix=ALPHAS)


class Envelope(nn.Module):
  def __init__(self, spec):
    super().__init__()
    limits = torch.tensor(spec["bounds"], dtype=torch.float32)
    if (
      limits.shape != (30, 2)
      or not torch.isfinite(limits).all()
      or (limits[:, 0] > 0).any()
      or (limits[:, 1] < 0).any()
    ):
      raise ValueError("invalid normalized target limits")
    self.register_buffer("low", limits[:, 0].contiguous())
    self.register_buffer("high", limits[:, 1].contiguous())

  def forward(self, action):
    return torch.maximum(self.low, torch.minimum(self.high, action.float()))

  def simulate(self, action, prev, alpha):
    # Filter the proposed target, then enforce limits. The previous applied
    # action is already present in both the replay and the simulated sensor.
    return self(prev + alpha * (action.float() - prev))


def lag_batch(size, device):
  # Fixed strata within each batch, with independent shuffled replay starts.
  index = torch.arange(size, device=device) % len(ALPHAS)
  return torch.tensor(ALPHAS, device=device)[index, None]


class MotionPolicy(nn.Module):
  """Deployment graph emits bounded normalized actions, without injected lag."""

  def __init__(self, network, spec):
    super().__init__()
    self.network = network
    self.envelope = Envelope(spec)

  def forward(self, x):
    return self.envelope(self.network(x))
