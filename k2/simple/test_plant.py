import os
from pathlib import Path

import numpy as np
from supersonic.asset import BODY30, REST

from k2.simple.plant import demos, plant


def test_simple_joint_contract():
  table, spec = plant(Path(os.environ["K2_XML"]))
  assert tuple(table) == BODY30
  for side in ("left_", "right_"):
    names = [
      side + s
      for s in (
        "hip_roll",
        "hip_yaw",
        "hip_pitch",
        "knee_pitch",
        "ankle_pitch",
        "ankle_roll",
      )
    ]
    names += ["waist_roll", "waist_yaw"]
    names += [
      side + s
      for s in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch")
    ]
    assert [table[n]["kp"] for n in names] == [
      400,
      250,
      200,
      200,
      60,
      60,
      200,
      100,
      100,
      100,
      100,
      60,
    ]
    assert [table[n]["kd"] for n in names] == [
      30,
      30,
      15,
      30,
      10,
      10,
      15,
      10,
      10,
      10,
      10,
      8,
    ]
    assert all(table[n]["mode"] == "pd" for n in names)
  assert {n for n, j in table.items() if j["mode"] == "position"} == {
    "head_yaw",
    "head_pitch",
    "left_wrist_yaw",
    "right_wrist_yaw",
    "left_wrist_pitch",
    "right_wrist_pitch",
    "right_elbow_yaw",
    "left_elbow_yaw",
  }
  for _, demo in demos(spec):
    q = demo["joint_pos"]
    assert not np.allclose(q[0], REST)
    np.testing.assert_allclose(q[0], q[-1])
    assert np.max(np.abs(demo["joint_vel"][[0, -1]])) < 1.0e-6
