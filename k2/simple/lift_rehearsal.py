"""Local terminal drill. No SDK import, network, ROS, task or lease."""

import json
import time

import numpy as np

from k2.simple.lift_board import Stop, ask
from k2.simple.lift_limits import AXES, EPS, MAX_SEGMENTS, SPAN, require, validate_step
from k2.simple.lift_policy import FOLDER


def rehearse():
  cfg = json.loads((FOLDER / "config.json").read_text())
  q = np.asarray(cfg["contract"]["stand"], dtype=float)
  home = q[AXES].copy()
  print("本机按键演练，无机器人连接。每段按 0.5 秒演示，模拟到位。", flush=True)
  try:
    require(ask("ready", 60, direction="lift").get("start") is True, "start")
    for i in range(MAX_SEGMENTS):
      if np.max(abs(q[AXES] - home - SPAN)) <= EPS:
        print("演练到达终点", flush=True)
        return
      response = ask(
        "pose",
        0.6,
        history=np.tile(q, (10, 1)).tolist(),
        last=q.tolist(),
        names=cfg["contract"]["names"],
        direction="lift",
      )
      target = validate_step(q[AXES], response["goal"], home, "lift")
      require(ask("grant", 0.25, segment=i).get("permit") is True, "permit")
      print("演练提交", i + 1, flush=True)
      time.sleep(0.5)
      q[AXES] = target
      print("演练完成", i + 1, flush=True)
    raise RuntimeError("did not converge")
  except Stop:
    print("演练已停止，后续段未提交。", flush=True)


if __name__ == "__main__":
  rehearse()
