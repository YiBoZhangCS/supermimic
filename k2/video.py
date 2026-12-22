"""Render already integrated traces, never feed rendered states into the simulator."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from supersonic.rollout import scene

TITLES = {
  "hold": "站立保持",
  "arm_probe": "双肩小幅前抬",
  "standwalk": "站立到迈步",
  "reach": "向远处伸手",
  "walk": "连续向前走",
  "down_fail": "向下探取",
}


def grid(scn, center):
  for axis in range(2):
    for offset in range(-6, 7):
      p = np.r_[np.floor(center[:2] * 2) * 0.5, 0.001]
      p[axis] += offset * 0.5
      geom = scn.geoms[scn.ngeom]
      mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_LINE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([0.26, 0.34, 0.40, 1.0], dtype=np.float32),
      )
      p[1 - axis] -= 3
      q = p.copy()
      q[1 - axis] += 6
      mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 1.0, p, q)
      scn.ngeom += 1


def movie(m, folder, name, meta, out, *, coordination=False, stride=1):
  step = meta["step"]
  hybrid = meta.get("profile") == "hybrid-bench"
  with np.load(folder / (name + ".npz"), allow_pickle=False) as x:
    trace = x["trace"]
    reference = np.c_[x["root"], x["wxyz"], x["q"]]
  stats = meta["cases"][name]
  sections = stats.get("sections")
  assert len(trace) == stats["frames"] and len(reference) == stats["reference_frames"]
  bodies = [m.body(side + "_wrist_yaw").id for side in ("left", "right")]
  font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
  small, large = [ImageFont.truetype(font, size, index=2) for size in (17, 21)]
  cam = mj.MjvCamera()
  cam.distance = 3.25
  cam.azimuth = 137
  cam.elevation = -12
  opt = mj.MjvOption()
  opt.geomgroup[3] = 0
  data = mj.MjData(m)
  dest = out / (name + ".mp4")
  temp = out / ("." + name + "-partial.mp4")
  proc = subprocess.Popen(
    [
      "ffmpeg",
      "-v",
      "error",
      "-n",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      "960x560",
      "-r",
      str(50 // stride),
      "-i",
      "-",
      "-c:v",
      "libx264",
      "-preset",
      "fast",
      "-crf",
      "19",
      "-threads",
      "2",
      "-pix_fmt",
      "yuv420p",
      "-movflags",
      "+faststart",
      str(temp),
    ],
    stdin=subprocess.PIPE,
  )
  try:
    with mj.Renderer(m, width=480, height=448) as render:
      for i in range(0, len(trace), stride):
        actual = trace[i]
        title = TITLES[name]
        if sections:
          part = next(s for s in sections if s["start"] <= i <= s["end"])
          title = part["title"]
        frame = Image.new("RGB", (960, 560), "#0c1723")
        draw = ImageDraw.Draw(frame)
        draw.text(
          (17, 7),
          f"K2   /   {title}    ·    参考动作",
          font=large,
          fill="#dae5ef",
        )
        draw.text(
          (498, 7),
          (
            f"全身闭环仿真  /  22 PD + 8 位置  ·  {step:,}"
            if hybrid
            else f"物理闭环    ·    SuperMimic   +{step:,}"
          ),
          font=large,
          fill="#72e0cb",
        )
        center = (reference[i, :3] + actual[:3]) / 2
        cam.lookat[:] = [*center[:2], 0.88]
        cam.distance = 3.25 + float(np.linalg.norm(reference[i, :2] - actual[:2]))
        wrists = []
        for j, pose in enumerate((reference[i], actual)):
          data.qpos[:] = pose
          mj.mj_forward(m, data)
          wrists.append(data.xpos[bodies].copy())
          render.update_scene(data, camera=cam, scene_option=opt)
          grid(render.scene, center)
          frame.paste(Image.fromarray(render.render()), (480 * j, 46))
        draw.line((480, 46, 480, 494), fill="#101f2b", width=2)
        error = 100 * np.linalg.norm(wrists[0] - wrists[1], axis=1)
        detail = f"双腕误差  {error[0]:.1f} / {error[1]:.1f} cm"
        if coordination:
          knee = np.degrees(actual[7 + np.array([3, 9])])
          excursion = np.linalg.norm(actual[:2] - trace[0, :2]) * 100
          detail = f"左膝 {knee[0]:.1f}°    右膝 {knee[1]:.1f}°    ·    骨盆水平位移 {excursion:.1f} cm"
        draw.text(
          (18, 504),
          f"{i / 50:05.2f} / {(len(reference) - 1) / 50:.2f} s     ·     {detail}",
          font=small,
          fill="#dbebf4",
        )
        label = (
          "完整仿真"
          if stats["reason"] == "motion_end"
          else f"提前终止   {stats['reason']}"
        )
        if sections:
          label = "双脚支撑回位" if i >= part["return_at"] else "轨迹跟踪"
        elif hybrid and stats["reason"] == "motion_end":
          label = (
            "接管"
            if i < 25
            else ("轨迹跟踪" if i < stats["motion_frames"] - 1 else "双脚支撑回位")
          )
        draw.text(
          (940, 504),
          label + "     ·     50 Hz",
          font=small,
          fill="#72e0cb" if stats["reason"] == "motion_end" else "#ffbd86",
          anchor="ra",
        )
        draw.rectangle((18, 542, 942, 546), fill="#32465a")
        draw.rectangle(
          (18, 542, 18 + 924 * i / (len(reference) - 1), 546), fill="#72e0cb"
        )
        proc.stdin.write(frame.tobytes())
  finally:
    proc.stdin.close()
    if proc.wait():
      raise RuntimeError("ffmpeg")
  stream = json.loads(
    subprocess.check_output(
      [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames,r_frame_rate",
        "-of",
        "json",
        str(temp),
      ]
    )
  )["streams"][0]
  if (
    int(stream["nb_read_frames"]) != len(trace[::stride])
    or stream["r_frame_rate"] != f"{50 // stride}/1"
  ):
    raise ValueError(stream)
  temp.rename(dest)
  print(name, stream, stats["reason"], flush=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("package", type=Path)
  p.add_argument("out", type=Path)
  args = p.parse_args()
  cfg = json.loads((args.package / "config.json").read_text())
  meta = json.loads((args.package / "manifest.json").read_text())
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  if cfg.get("profile") == "simple-bones-v1":
    TITLES.update(arm_probe="左臂微抬", reach="双臂抬起与回收", turn="双臂配合转腰")
    m.vis.quality.shadowsize = 1024
    m.vis.quality.offsamples = 2
  args.out.mkdir(parents=True, exist_ok=False)
  for name in meta["cases"]:
    movie(m, args.package, name, meta, args.out)


if __name__ == "__main__":
  main()
