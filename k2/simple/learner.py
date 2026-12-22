"""Reference plus learned residual, using upstream GenCoord and K2 task registration."""

import json
import random

import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from supersonic.asset import BODY30
from supersonic.task import register

from k2.contract import Envelope, lag_batch
from k2.simple.plant import HOME, SCALE, TRAIN_SRC, plant, sha
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.scripts.train import TrainConfig, create_env, setup_device

MAX_STEPS = 90000
SAVE = 2000
DECAY = 28500
LR = 0.00015
FLOOR = 0.000012


class Targets(torch.nn.Module):
  def __init__(self, contract):
    super().__init__()
    self.envelope = Envelope(contract)
    for field in ("ff", "home", "scale", "active"):
      self.register_buffer(field, torch.tensor(contract[field], dtype=torch.float32))

  def forward(self, proposal, reference):
    center = (reference - self.home + self.ff) / self.scale
    return self.envelope((center + proposal.float().tanh()) * self.active)


class Export(torch.nn.Module):
  def __init__(self, network, contract):
    super().__init__()
    self.network = network
    self.head = Targets(contract)

  def forward(self, x):
    return self.head(self.network(x), x[:, 960:990])


class SimpleRunner(SuperMimicRunner):
  def configure(self, spec):
    self.targets = Targets(spec).to(self.device)
    self.alpha = lag_batch(self.env.num_envs, self.device)
    self.imagined_alpha = lag_batch(self.cfg.policy.batch_size, self.device)
    self.policy_learner._rollout_actor = self.imagined
    # Start from the statically balanced command, without changing graph identity.
    with torch.no_grad():
      self.policy_learner.actor.decoder[-1].weight.mul_(0.05)
      self.policy_learner.actor.decoder[-1].bias.zero_()

  def imagined(self, obs):
    actor = self.policy_learner.actor
    proposal = actor(obs).float()
    ref = obs["goal_motion"][:, :30]
    target = self.targets(proposal, ref)
    error = (self.wm_env.joint_state[:, :30] - ref) * self.targets.active
    # Discourage excessive compensations without removing the stabilizing gradient.
    actor._aux_loss = (
      actor._aux_loss
      + 0.1 * error.square().mean(-1)
      + 0.00012 * proposal.square().mean(-1)
    )
    return self.wm_env.last_actions + self.imagined_alpha * (
      target - self.wm_env.last_actions
    )

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    ref = actor_td["goal_motion"][:, :30]
    proposed = actions + 0.035 * torch.randn_like(actions)
    target = self.targets(proposed, ref)
    prev = self.action_manager.action
    applied = prev + self.alpha * (target - prev)
    self.bound_fraction = (
      ((target == self.targets.envelope.low) | (target == self.targets.envelope.high))
      .float()
      .mean()
    )
    self.qerr = (curr_states[:, 7:37] - ref).abs().mean()
    self.correction = (
      (proposed.tanh() * self.targets.scale * self.targets.active).abs().mean()
    )
    result = super()._step_and_store(applied, curr_states, actor_td, extra_fields)
    self.last_reward = result[1]
    return result


def prepare(args):
  src = args.motion
  info = json.loads((src / "manifest.json").read_text())
  if info["source"] != TRAIN_SRC or info["frames"] != 186329 or info["train"] != 370:
    raise ValueError("expected SIMPLE reference pack")
  for key, value in info["hashes"].items():
    if sha(src / key) != value:
      raise ValueError(key)
  drives, spec = plant(args.asset)
  if json.loads((src / "plant.json").read_text())["joints"] != drives:
    raise ValueError("inconsistent actuator profile")
  return info, drives, spec


def build_simple(args, drives, spec):
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  device = setup_device("cuda:0")
  register(args.asset, args.motion / "plant.json")
  task = "SuperMimic-GenCoord-K2"
  c = TrainConfig.from_task(task)
  c.env.seed = args.seed
  cmd = c.env.commands["motion"]
  cmd.motion_file = str(args.motion.resolve())
  cmd.sampling_mode = "external"
  cmd.pose_range = {
    "roll": (-0.018, 0.018),
    "pitch": (-0.018, 0.018),
    "yaw": (-0.02, 0.02),
  }
  cmd.velocity_range = {k: (-0.045, 0.045) for k in ("x", "y", "roll", "pitch", "yaw")}
  cmd.joint_position_range = (-0.015, 0.015)
  c.env.sim.mujoco.timestep = 0.001
  c.env.decimation = 20
  cfg = c.env.scene.entities["robot"]
  cfg.init_state.joint_pos = dict(zip(BODY30, HOME.tolist(), strict=True))
  cfg.init_state.pos = (0.0, 0.0, spec["height"])
  cfg.sort_actuators = True
  acts = []
  for name, current in zip(BODY30, cfg.articulation.actuators, strict=True):
    j = drives[name]
    if j["mode"] == "position_hold":
      current = BuiltinPositionActuatorCfg(
        target_names_expr=(name,),
        stiffness=j["kp"],
        damping=j["kd"],
        effort_limit=j["effort"],
        armature=j["armature"],
      )
    acts.append(current)
  cfg.articulation.actuators = tuple(acts)
  c.env.events["base_com"].params["ranges"] = {
    0: (-0.012, 0.012),
    1: (-0.012, 0.012),
    2: (-0.02, 0.02),
  }
  c.env.events["encoder_bias"].params["bias_range"] = (-0.005, 0.005)
  c.env.rewards["action_rate_l2"].weight = -0.04
  rc = c.runner
  rc.actor_obs = "proprio"
  rc.history_length = 10
  rc.actor_hidden_dims = (1024, 512, 256)
  rc.buffer_size = 384
  rc.max_iterations, rc.save_interval = MAX_STEPS, SAVE
  rc.latent_bc_weight = 0.0
  env = create_env(c.env, 4096, device)
  runner = SimpleRunner(env, rc, task, device=device)
  runner.configure(spec)
  for value, want in [
    (runner._dynamics.action_offset, HOME),
    (runner._dynamics.action_scale, SCALE),
  ]:
    np.testing.assert_allclose(value.flatten()[:30].cpu().numpy(), want, atol=1.0e-6)
  return runner
