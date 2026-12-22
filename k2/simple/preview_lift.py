"""Kinematic check of the STAND two-joint adapter. No robot connection."""

import json
import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from supersonic.ik import model
from supersonic.rollout import scene

from k2.simple.arm_trial import endpoints
from k2.simple.lift_limits import AXES, EPS, MAX_SEGMENTS, SPAN
from k2.simple.lift_policy import FOLDER, Actor


def plan(a, direction, start, noise=None):
  q = start.copy()
  path = [q.copy()]
  for _ in range(MAX_SEGMENTS):
    h = np.tile(q, (10, 1))
    if noise is not None:
      h += noise.uniform(-0.0003, 0.0003, h.shape)
    result = a.predict(h, q, direction)
    if result is None:
      return np.array(path)
    q[AXES] = result
    path.append(q.copy())
  raise ValueError("bounded adapter did not converge")


def check(a):
  m = model(Path(os.environ["K2_XML"]))
  d = mj.MjData(m)
  assert list(m.joint(i).name for i in range(1, 31)) == a.names

  def wrist(q):
    d.qpos[7:] = q
    mj.mj_forward(m, d)
    if d.ncon or not ((q >= m.jnt_range[1:, 0]) & (q <= m.jnt_range[1:, 1])).all():
      raise ValueError("collision or joint bound")
    return d.body("left_wrist_yaw").xpos.copy()

  start = wrist(a.stand)
  lift = plan(a, "lift", a.stand)
  paths = [lift] + [plan(a, "lower", q) for q in lift[1:]]
  rng = np.random.default_rng(1222)
  for _ in range(10):
    path = plan(a, "lift", a.stand, rng)
    paths.extend((path, plan(a, "lower", path[-1], rng)))
  count = 0
  peak_step = 0
  for path in paths:
    goal = a.stand.copy()
    if np.allclose(path[0], goal):
      goal[AXES] += SPAN
    assert np.max(abs(path[-1] - goal)) <= EPS + 0.00031
    for first, last in zip(path[:-1], path[1:], strict=True):
      for q in np.linspace(first, last, 11):
        wrist(q)
        count += 1
      peak_step = max(peak_step, np.linalg.norm(wrist(first) - wrist(last)))
  return lift, dict(
    samples=count,
    lift_steps=len(lift) - 1,
    lower_steps=len(paths[len(lift) - 1]) - 1,
    partial_returns=len(lift) - 1,
    noise_pairs=10,
    angles=np.degrees(lift[-1, AXES]).tolist(),
    wrist_shift_m=(wrist(lift[-1]) - start).tolist(),
    max_wrist_segment_m=float(peak_step),
  )


def draw(path, out):
  m = scene(
    Path(os.environ["K2_XML"]),
    json.loads((FOLDER / "config.json").read_text())["drives"],
  )
  m.vis.quality.shadowsize = 512
  m.vis.quality.offsamples = 2
  d = mj.MjData(m)
  opt = mj.MjvOption()
  opt.geomgroup[3] = 0
  cam = mj.MjvCamera()
  cam.distance = 2.38
  cam.azimuth = 248
  cam.elevation = -9
  cam.lookat[:] = [0.08, 0.09, 1.16]
  f = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
  big, normal, small = [ImageFont.truetype(f, x, index=2) for x in (30, 22, 17)]
  img = Image.new("RGB", (1280, 674), "#0a1622")
  pen = ImageDraw.Draw(img)
  pen.text((24, 16), "K2    /    STAND      左臂前抬", font=big, fill="#f5f9fc")
  pen.text(
    (1256, 24), "姿态预览   ·   运动学估算", anchor="ra", font=normal, fill="#68dfc7"
  )
  _, stand, old = endpoints(FOLDER)
  with mj.Renderer(m, width=400, height=460) as renderer:
    for j, (name, q) in enumerate(
      [("起始站姿", stand), ("上次微抬", old), ("本次前抬", path[-1])]
    ):
      d.qpos[:3] = [0, 0, 0.975]
      d.qpos[7:] = q
      mj.mj_forward(m, d)
      renderer.update_scene(d, camera=cam, scene_option=opt)
      x = 20 + j * 420
      img.paste(Image.fromarray(renderer.render()), (x, 111))
      color = "#72e0cb" if j == 2 else "#edf4fa"
      pen.text((x, 72), name, font=normal, fill=color)
      shoulder, elbow = np.degrees(q[AXES])
      pen.text(
        (x, 583),
        f"左肩  {shoulder:.1f}°     左肘  {elbow:.1f}°",
        font=normal,
        fill=color,
      )
  pen.text(
    (20, 637),
    "实机分段执行，速度由厂商规划器决定。示意图仅显示起点和预计终点。",
    font=small,
    fill="#acbdcd",
  )
  img.save(out / "arm-plan.png")


if __name__ == "__main__":
  out = Path(sys.argv[1])
  poses, report = check(Actor())
  print(report, flush=True)
  (out / "arm-plan.json").write_text(json.dumps(report, indent=2))
  np.save(out / "arm-plan.npy", poses)
  draw(poses, out)
