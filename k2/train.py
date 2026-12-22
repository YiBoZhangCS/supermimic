"""K2 GenCoord constrained fine-tune. Uses the frozen K2 task, replay and checkpoint I/O."""

import argparse
import json
import math
import os
import signal
import subprocess
import time
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from supersonic.actuation import profile
from supersonic.asset import BODY30, REST, SHA
from supersonic.ik import model
from supersonic.rapid import verify_pack
from supersonic.smoke import build, update
from supersonic.train import optimizers, paper_adam, resume, save

from k2.contract import Envelope, lag_batch, specification
from k2.pitch import HIGH, LOW, PITCH, sha
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner

PARENT = "322e89a79ec17fab69203a1e25d3d839d98d2c83f04aebdd9dfb049378c597aa"
STEPS, DECAY, INTERVAL = 120000, 80000, 5000
LR, MIN_LR = 3e-5, 5e-6


PITCH_WEIGHT = 0.04
STAGE_B = "fe624601f4e61f032371da596a8e0725c8c44108"


def pitch_data(folder, meta):
  info = json.loads((folder / "receipt.json").read_text())
  path = folder / "pitch.npy"
  if (
    info["pack"] != meta["sha256"]
    or info["frames"] != meta["frames"]
    or info["train"] != meta["train"]
    or sha(path) != info["sha256"]
  ):
    raise ValueError("wrong pitch payload")
  channel = np.load(path, allow_pickle=False)
  if (
    channel.shape != (meta["frames"], 2)
    or channel.dtype != np.float32
    or not np.isfinite(channel).all()
    or channel[:, 0].min() < LOW - 1e-6
    or channel[:, 0].max() > HIGH + 1e-6
    or np.max(abs(channel[:, 1])) > 25
  ):
    raise ValueError("pitch data failed checks")
  return info, channel


@torch.no_grad()
def adapt_pitch_norm(r, channel, scale, actor_only=False):
  # Only the revised dimension and its velocity/action history change.
  # Retain the learned dynamics' sensitivity to the position/target difference.
  mu, sigma = (
    channel.mean(axis=0, dtype=np.float64),
    channel.std(axis=0, dtype=np.float64),
  )

  def set_moment(normalizer, index, value, std=None):
    normalizer._mean[0, index] = float(value)
    if std is not None:
      normalizer._std[0, index] = float(std)
      normalizer._var[0, index] = float(std**2)

  actor = r.policy_learner.actor
  for i in range(10):
    for j in (0, 1):
      set_moment(
        actor.goal_normalizers["motion"], 60 * i + 30 * j + PITCH, mu[j], sigma[j]
      )
  set_moment(actor.obs_normalizer, 6 + PITCH, mu[0], sigma[0])
  set_moment(actor.obs_normalizer, 36 + PITCH, mu[1], sigma[1])
  set_moment(actor.obs_normalizer, 66 + PITCH, mu[0] / scale, sigma[0] / scale)
  if actor_only:
    return
  set_moment(r._dynamics.state_normalizer, 10 + PITCH, mu[0])
  set_moment(r._dynamics.action_normalizer, PITCH, mu[0])


class Runner(SuperMimicRunner):
  pitch_scale = None

  def configure(self, contract):
    self.envelope = Envelope(contract).to(self.device)
    self.alpha = lag_batch(self.env.num_envs, self.device)
    self.imagined_alpha = lag_batch(self.cfg.policy.batch_size, self.device)
    self.policy_learner._rollout_actor = self.imagined

  def imagined(self, obs):
    actor = self.policy_learner.actor
    proposed = actor(obs)
    if self.pitch_scale is not None:
      # Auxiliary loss in radians on the unconstrained proposal. No reference
      # substitution at collection or deployment. All 30 actions stay learned.
      diff = (
        proposed[:, PITCH].float() * self.pitch_scale - obs["goal_motion"][:, PITCH]
      )
      actor._aux_loss = actor._aux_loss + PITCH_WEIGHT * diff.square()
    return self.envelope.simulate(
      proposed, self.wm_env.last_actions, self.imagined_alpha
    )

  def _step_and_store(self, actions, *args, **kwargs):
    prev = self.action_manager.action
    proposed = actions + 0.1 * torch.randn_like(actions)
    applied = self.envelope.simulate(proposed, prev, self.alpha)
    self.bound_fraction = (
      ((applied == self.envelope.low) | (applied == self.envelope.high)).float().mean()
    )
    result = super()._step_and_store(applied, *args, **kwargs)
    self.last_reward = result[1]
    return result


def plain(value):
  return json.loads(json.dumps(value, allow_nan=False))


def initialize(r, path, identity):
  with path.open("rb") as f:
    if file_digest(f, "sha256").hexdigest() != identity["parent"]["sha256"]:
      raise ValueError("unexpected training parent")
  src = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
  if src["step"] != identity["parent"]["step"]:
    raise ValueError("parent step")
  if "pitch" in identity and (
    src["identity"]["sha"] != STAGE_B
    or src["identity"]["contract"] != identity["contract"]
    or src["step"] < 5000
  ):
    raise ValueError("expected constrained phase B")
  for key in ("asset", "drives", "data", "torch"):
    if identity[key] != src["identity"][key]:
      raise ValueError("parent mismatch: " + key)
  for key, value in identity["cfg"].items():
    if (
      key not in ("max_iterations", "save_interval")
      and src["identity"]["cfg"][key] != value
    ):
      raise ValueError("changed configuration: " + key)
  r._wm.load_bundle(src["wm"])
  r.policy_learner.actor.load_state_dict(src["actor"])
  r.policy_learner.critic.load_state_dict(src["critic"])
  for opt, params in zip(optimizers(r), src["optim"], strict=True):
    opt.load_state_dict(params)
    opt.param_groups[0]["lr"] = opt.param_groups[0]["lr"].to(r.device)
  # Start a fresh constrained distribution. Do not reuse unconstrained histories,
  # transitions, simulation state, sampler, RNG or the parent learning-rate clock.
  print("parent", src["identity"]["sha"], src["step"], flush=True)


@torch.no_grad()
def snapshot(r):
  obs = r.env.get_observations()
  return {name: obs[name].detach().cpu() for name in ("actor", "full_state")}


@torch.no_grad()
def refresh_observation(r, out, step):
  # mjlab caches get_observations() until compute(update_history=True).
  # Rebind a fresh snapshot of the restored state before inserting any replay.
  e = r.env.unwrapped
  stale = snapshot(r)
  e.sim.sense()
  e.obs_buf = e.observation_manager.compute(update_history=True)
  refreshed = snapshot(r)
  expected = torch.load(
    out / f"obs-{step:06}.pt", weights_only=True, map_location="cpu"
  )
  diff = {
    label: {k: float((value[k] - expected[k]).abs().max()) for k in expected}
    for label, value in [("cached", stale), ("refreshed", refreshed)]
  }
  print("resume observation max absolute error", diff, flush=True)
  (out / f"resume-check-{step:06}.json").write_text(json.dumps(diff, allow_nan=False))
  for key in expected:
    torch.testing.assert_close(refreshed[key], expected[key], atol=2e-5, rtol=1e-5)


def run(args):
  if torch.cuda.device_count() != 1:
    raise RuntimeError("select exactly one authorized GPU")
  steps, interval, decay, lr0, lr1 = STEPS, INTERVAL, DECAY, LR, MIN_LR
  out = args.out
  out.mkdir(exist_ok=args.resume)
  if args.simple:
    from k2.simple import learner

    steps, interval, decay, lr0, lr1 = (
      learner.MAX_STEPS,
      learner.SAVE,
      learner.DECAY,
      learner.LR,
      learner.FLOOR,
    )
    if not args.pitch or args.seed != 1222:
      raise ValueError("incompatible SIMPLE configuration")
    meta, drives, contract = learner.prepare(args)
  else:
    meta = verify_pack(args.motion)
  r = (
    learner.build_simple(args, drives, contract, Runner)
    if args.simple
    else build(args, Runner)
  )
  paper_adam(r)
  r.cfg.max_iterations, r.cfg.save_interval = steps, interval
  e = r.env.unwrapped
  robot = e.scene["robot"]
  if tuple(robot.joint_names) != BODY30 or abs(e.step_dt - 0.02) > 1e-8:
    raise ValueError("joint order or control interval")
  if not args.simple:
    m = model(args.asset)
    drives = profile(m)
    contract = specification(m, BODY30, REST, drives)
    r.configure(contract)
  limits = torch.tensor([v["effort"] for v in drives.values()], device=r.device)
  feet = [i for i, n in enumerate(robot.geom_names) if "_foot" in n]
  if len(feet) != 8:
    raise ValueError("missing foot points")
  identity = plain(
    dict(
      data=meta,
      asset=SHA,
      drives=drives,
      seed=args.seed,
      sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
      k2_adapter=os.environ["K2_ADAPTER_SHA"],
      cfg=asdict(r.cfg),
      gpu=torch.cuda.get_device_name(),
      torch=str(torch.__version__),
      parent={
        "step": 230000,
        "sha256": PARENT,
        "transfer": ["wm", "actor", "critic", "optim"],
      },
      contract=contract,
      profile="k2-limited",
      envs=r.env.num_envs,
      ratio=0.4,
      cosine_steps=decay,
      lr=lr0,
      min_lr=lr1,
      save_interval=interval,
    )
  )
  if args.simple:
    identity.update(
      profile="simple-bones-v1",
      parent=dict(
        sha=learner.SOURCE, step=4396, sha256=learner.PARENT, transfer=["actor"]
      ),
      noise=0.1,
      wm_warmup=learner.WARMUP,
      wm_lr=0.0002,
      wm_cosine=250000,
      sim_dt=0.001,
      decimation=20,
    )
  if args.pitch:
    info, channel = pitch_data(args.pitch, meta)
    identity["pitch"] = info
    identity["pitch_loss_weight"] = PITCH_WEIGHT
    if not args.simple:
      identity["profile"] = "k2-face-axis"
      identity["parent"].update(
        sha=STAGE_B, step=args.transfer_step, sha256=args.transfer_sha
      )
    r.pitch_scale = drives["head_pitch"]["scale"]
    with torch.inference_mode():
      if r.motion is not r.motion_cmd.motion or r.motion.time_step_total != len(
        channel
      ):
        raise ValueError("unshared motion loader")
      r.motion.joint_pos[:, PITCH].copy_(torch.from_numpy(channel[:, 0]))
      r.motion.joint_vel[:, PITCH].copy_(torch.from_numpy(channel[:, 1]))
  ratio = Ratio(0.4)
  r.env.reset()
  r._seed_sim_history()
  if args.resume:
    if json.loads((out / "config.json").read_text()) != identity:
      raise ValueError("config mismatch")
    start = resume(r, out / "resume.pt", identity, ratio)
    if args.simple and args.from_step and start != args.from_step:
      raise ValueError("wrong recovery step")
    refresh_observation(r, out, start)
    rows = (out / "metrics.jsonl").read_text().splitlines()
    if json.loads(rows[-1])["step"] != start:
      raise ValueError("archive uncheckpointed tail before resume")
  else:
    if args.simple:
      learner.warm_actor(r, args.parent, identity)
    else:
      initialize(r, args.parent, identity)
    if args.pitch:
      adapt_pitch_norm(r, channel, r.pitch_scale, actor_only=args.simple)
      del channel
    start = 0
    (out / "config.json").write_text(json.dumps(identity, indent=2))
  print(
    "begin",
    start,
    "envs",
    r.env.num_envs,
    "frames",
    r.motion.time_step_total,
    flush=True,
  )
  modules = {
    "world": r._dynamics,
    "actor": r.policy_learner.actor,
    "critic": r.policy_learner.critic,
  }
  before = {
    k: [p.detach().clone() for p in mod.parameters()] for k, mod in modules.items()
  }
  stopping = []
  for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda signum, frame: stopping.append(str(signum)))
  window, logs = [], {}
  wm_lr = 0.0002
  then, last = time.monotonic(), start
  for step in range(start, steps):
    r.step()
    lr = lr1 + (lr0 - lr1) * (1 + math.cos(math.pi * min(step / decay, 1))) / 2
    if ratio(step) and r.replay_buffer.num_transitions >= 8:
      for opt in optimizers(r):
        opt.param_groups[0]["lr"].fill_(lr)
      if args.simple:
        wm_lr = 0.0002 * (
          0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(step / 250000, 1)))
        )
        optimizers(r)[0].param_groups[0]["lr"].fill_(wm_lr)
      if args.simple and step < learner.WARMUP:
        cfg = r.cfg.wm
        logs = r.world_model_learner.update(
          r.replay_buffer.sample(cfg.horizon, cfg.batch_size)
          for _ in range(cfg.num_batches)
        )
      else:
        logs = update(r)
        if args.pitch:
          logs["pitch_aux_loss"] = logs.pop("Policy/bc_loss")
    with torch.no_grad():
      data = robot.data
      contact = data.geom_pos_w[:, feet, 2] < 0.008
      slip = data.geom_lin_vel_w[:, feet, :2].norm(dim=-1)
      window.append(
        torch.stack(
          [
            r.last_reward.mean(),
            e.termination_manager.terminated.float().mean(),
            r.motion_cmd.metrics["error_body_pos"].mean(),
            (data.actuator_force.abs() >= 0.99 * limits).float().mean(),
            (slip * contact).sum() / contact.sum().clamp_min(1),
            r.bound_fraction,
          ]
        )
      )
    it = step + 1
    if it == (max(start, learner.WARMUP) if args.simple else start) + 50:
      delta = {
        name: float(
          torch.stack(
            [
              (p.detach() - q).abs().max()
              for p, q in zip(mod.parameters(), before[name], strict=True)
            ]
          ).max()
        )
        for name, mod in modules.items()
      }
      if not all(math.isfinite(v) and v > 0 for v in delta.values()):
        raise RuntimeError(delta)
      (out / f"parameter-delta-{it}.json").write_text(json.dumps(delta))
      print("parameter delta", delta, flush=True)
      before.clear()
    if it >= args.until or time.time() >= args.deadline - 90 or (out / "STOP").exists():
      stopping.append("limit")
    if it % 100 == 0 or it - start in (1, 10, 20, 50, 250) or it == steps or stopping:
      v = torch.stack(window).mean(0).tolist()
      window.clear()
      now = time.monotonic()
      row = dict(
        step=it,
        lr=lr,
        loss=float(logs["Loss/state"]) if logs else None,
        physical_step_reward=v[0],
        termination_rate=v[1],
        body_error_m=v[2],
        torque_limit_fraction=v[3],
        near_floor_slip_m_s=v[4],
        target_bound_fraction=v[5],
        env_steps_s=(it - last) * r.env.num_envs / (now - then),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        **{k: float(value) for k, value in logs.items()},
      )
      if args.simple:
        row.update(wm_lr=wm_lr, time=time.time())
      text = json.dumps(row, allow_nan=False)
      with (out / "metrics.jsonl").open("a") as f:
        f.write(text + "\n")
      print(text, flush=True)
      last, then = it, now
    if it % interval == 0 or it in (500, steps) or stopping:
      torch.save(snapshot(r), out / f"obs-{it:06}.pt")
      save(r, out, it, identity, ratio)
      if args.simple or it % 20000 == 0 or stopping or it == steps:
        os.link(out / "resume.pt", out / f"resume-{it:06}.pt")
      if stopping:
        print("stopped", it, stopping, flush=True)
        break
  r.env.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  for key in ("motion", "asset", "parent", "out"):
    parser.add_argument(key, type=Path)
  parser.add_argument("--simple", action="store_true")
  parser.add_argument("--seed", type=int, default=1213)
  parser.add_argument("--pitch", type=Path)
  parser.add_argument("--transfer-step", type=int)
  parser.add_argument("--transfer-sha")
  parser.add_argument("--deadline", type=int, required=True)
  parser.add_argument("--until", type=int, default=STEPS)
  parser.add_argument("--from-step", type=int)
  parser.add_argument("--resume", action="store_true")
  parser.set_defaults(robot="K2", calibration=None, formal=True, seed=1213)
  run(parser.parse_args())
