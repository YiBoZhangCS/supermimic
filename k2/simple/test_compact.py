"""CPU-only tests for interruptibility, input geometry and command lifetime."""

import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from k2.simple.compact import standing_motions
from k2.simple.continuous import tick
from k2.simple.online import Controller
from k2.simple.physics import rollout, scene
from k2.simple.plant import HOME


@pytest.fixture(scope="module")
def inputs():
  folder = Path(__file__).resolve().parents[4] / "runtime/simple-1222/compact-30000/v2"
  if not folder.is_dir() or not os.environ.get("K2_XML"):
    pytest.skip("needs the local K2 and selected ONNX package")
  cfg = json.loads((folder / "config.json").read_text())
  asset = Path(os.environ["K2_XML"])
  return folder, cfg, asset, dict(standing_motions(cfg["contract"], asset))


@pytest.mark.parametrize("name", ["bend", "alternate"])
def test_no_step_reference(inputs, name):
  folder, cfg, asset, refs = inputs
  ref = refs[name]
  q = ref["joint_pos"]
  np.testing.assert_allclose(q[0], HOME, atol=1e-6)
  np.testing.assert_allclose(q[-1], HOME, atol=1e-6)
  np.testing.assert_array_equal(q[:, :6], q[:, 6:12])
  assert np.max(np.abs(ref["root_pos_w"][:, :2])) < 0.01
  assert np.max(abs(ref["joint_vel"][[0, -1]])) < 1e-6
  with np.load(folder / (name + ".npz"), allow_pickle=False) as a:
    np.testing.assert_array_equal(a["q"], q)
  assert np.max(q[:, 3]) < 0.60


@pytest.mark.parametrize("instant", [0, 5, 103])
def test_interrupt_while_inference_in_flight(inputs, instant):
  folder, cfg, asset, refs = inputs
  net = Controller(folder, "bend")
  # Raise STOP between the policy calculation and simulated application.
  trace, info = rollout(
    scene(asset, cfg["drives"]),
    None,
    cfg["drives"],
    refs["bend"],
    controller=net,
    stop_requested=lambda: net.t > instant,
  )
  assert info["reason"] == "operator_stop"
  assert net.t == instant + 1
  assert info["physics_steps"] == 20 * instant
  np.testing.assert_allclose(
    trace, np.load(folder / "bend-nominal.npy")[: instant + 1], atol=1e-7
  )


def test_stop_is_latched():
  stop = threading.Event()
  stop.set()
  assert tick(stop, 0, float("inf"))
  assert tick(stop, 1, 0.0)
