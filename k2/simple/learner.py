"""Whole-corpus SIMPLE training. The demo generator is never called by this module."""

import json
import random

import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from supersonic.asset import BODY30, REST, SHA
from supersonic.rapid import verify_pack
from supersonic.task import register

from k2.pitch import sha
from k2.simple.plant import plant
from supermimic.scripts.train import TrainConfig, create_env, setup_device

MAX_STEPS = 320000
SAVE = 2500
DECAY = 31250
LR = 4e-5
FLOOR = 6e-6
WARMUP = 300
PARENT = "f183c805c04b49e90121b0db86129d2d28b61d689f9f024a462582f309671e39"
SOURCE = "fe624601f4e61f032371da596a8e0725c8c44108"


def prepare(args):
  info = verify_pack(args.motion)
  drives, spec = plant(args.asset)
  file = args.out / "plant.json"
  payload = dict(
    asset_sha256=SHA,
    evidence="SIMPLE candidate; 22 PD, 8 position servo models",
    joints=drives,
  )
  if not args.resume:
    file.write_text(json.dumps(payload, indent=2))
  elif json.loads(file.read_text()) != payload:
    raise ValueError("actuator mismatch")
  return info, drives, spec


def build_simple(args, drives, spec, runner_cls):
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  device = setup_device("cuda:0")
  register(args.asset, args.out / "plant.json")
  task = "SuperMimic-GenCoord-K2"
  c = TrainConfig.from_task(task)
  c.env.seed = args.seed
  cmd = c.env.commands["motion"]
  cmd.motion_file = str(args.motion.resolve())
  cmd.sampling_mode = "external"
  c.env.sim.mujoco.timestep = 0.001
  c.env.decimation = 20
  cfg = c.env.scene.entities["robot"]
  cfg.sort_actuators = True
  acts = []
  for name, current in zip(BODY30, cfg.articulation.actuators, strict=True):
    j = drives[name]
    if j["mode"] == "position":
      current = BuiltinPositionActuatorCfg(
        target_names_expr=(name,),
        stiffness=j["kp"],
        damping=j["kd"],
        effort_limit=j["effort"],
        armature=j["armature"],
      )
    acts.append(current)
  cfg.articulation.actuators = tuple(acts)
  rc = c.runner
  rc.actor_obs = "proprio"
  rc.history_length = 10
  rc.max_iterations, rc.save_interval = MAX_STEPS, SAVE
  env = create_env(c.env, 4096, device)
  runner = runner_cls(env, rc, task, device=device)
  runner.configure(spec)
  scale = np.array([drives[n]["scale"] for n in BODY30])
  for value, want in [
    (runner._dynamics.action_offset, REST),
    (runner._dynamics.action_scale, scale),
  ]:
    np.testing.assert_allclose(value.flatten()[:30].cpu().numpy(), want, atol=1.0e-6)
  return runner


def warm_actor(r, path, identity):
  if sha(path) != PARENT:
    raise ValueError("actor digest mismatch")
  ck = torch.load(path, map_location="cpu", weights_only=True)
  prev = ck["identity"]
  if (
    ck["step"] != 4396
    or prev["sha"] != SOURCE
    or prev["asset"] != SHA
    or prev["data"] != identity["data"]
  ):
    raise ValueError("source or corpus changed")
  if any(prev["drives"][n]["scale"] != identity["drives"][n]["scale"] for n in BODY30):
    raise ValueError("action scale changed")
  if prev["contract"]["bounds"] != identity["contract"]["bounds"] or prev["contract"][
    "names"
  ] != list(BODY30):
    raise ValueError("incompatible deployment interface")
  r.policy_learner.actor.load_state_dict(ck["actor"], strict=True)
