"""Offline tests. Never imports the robot SDK."""

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from k2.simple import single_arm as a


@pytest.mark.parametrize("failure", ["transient", "nonfinite", "fault", "persistent"])
def test_settle(monkeypatch, failure):
  reads = []

  def check(*args):
    reads.append(True)
    if failure == "fault":
      raise RuntimeError("fault")
    if failure != "transient" or len(reads) == 1:
      raise RuntimeError("invalid or moving joint")

  monkeypatch.setattr(a.arm, "verify", check)
  j = NS(
    measured=[NS(value=np.nan if failure == "nonfinite" else 0.2)],
    joint_names=["ankle"],
  )
  streams = ([(0, j)] * 20, [])
  if failure == "transient":
    a.settle(None, streams, None, None, None)
    assert len(reads) == 2
  else:
    with pytest.raises(RuntimeError):
      a.settle(None, streams, None, None, None, timeout=0.0)
    assert len(reads) == 1


@pytest.mark.parametrize("mode", ["check", "cancel", "ok", "timeout", "failed"])
def test_home_one_command(monkeypatch, mode):
  log = []
  names = list(map(str, range(30)))
  home = np.zeros(30)
  home[[16, 19]] = [0.052, 0.1]
  q = home.copy()
  q[[16, 19]] = [0.151, 0.175]
  monkeypatch.setattr(a.arm, "endpoints", lambda _: (names, home, None))
  monkeypatch.setattr(a.arm, "arm_deg", lambda names, q: np.degrees(q[16:23]).tolist())
  monkeypatch.setattr(
    a.arm,
    "window",
    lambda *x: [
      NS(measured=[NS(axis_name=n, value=v) for n, v in zip(names, q, strict=True)])
    ],
  )
  monkeypatch.setattr(a, "settle", lambda *x: None)
  monkeypatch.setattr(a.time, "sleep", lambda _: None)
  monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
  monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
  monkeypatch.setattr("builtins.input", lambda _: "" if mode == "cancel" else "K2 HOME")

  def move(side, target, **kw):
    assert side == "left" and kw["detect_mode"] == "collision_stop"
    np.testing.assert_allclose(target, np.degrees(home[16:23]))
    log.append("move")

    def wait(**kw):
      if mode == "timeout":
        raise TimeoutError()
      return NS(
        phase="FAILED" if mode == "failed" else "SUCCEEDED",
        error_code=0,
        error_message="",
      )

    return NS(wait=wait, request_id="test")

  r = NS(
    api_version=lambda: NS(major=2, minor=12, server_instance_id="123"),
    stream_joints=lambda _: None,
    stream_actuators=lambda _: None,
    fk=lambda *args, **kw: NS(success=True, workable=True, position_m=(0, 0, 0)),
    acquire_control=lambda **kw: log.append("lease"),
    control_lease_active=lambda: True,
    move_arm=move,
  )
  if mode in ("cancel", "timeout", "failed"):
    with pytest.raises((RuntimeError, TimeoutError)):
      a.run(r, "123", "home", True)
  else:
    a.run(r, "123", "home", mode == "ok")
  assert log == ([] if mode in ("check", "cancel") else ["lease", "move"])
