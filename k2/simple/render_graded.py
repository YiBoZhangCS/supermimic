"""Side-by-side playback of the original reference and measured rollout."""

import json
import os
import sys
from pathlib import Path

from k2.video import TITLES, movie, scene

if __name__ == "__main__":
  source, out = map(Path, sys.argv[1:])
  metadata = json.loads((source / "manifest.json").read_text())
  cfg = json.loads((source / "config.json").read_text())
  m = scene(Path(os.environ["K2_XML"]), cfg["drives"])
  m.vis.quality.shadowsize = 512
  m.vis.quality.offsamples = 1
  out.mkdir(exist_ok=False)
  cases = {"lift": "左臂前抬", "dance": "原地萨尔萨", "jog": "起步慢跑"}
  if "bend" in metadata["cases"]:
    cases = {"bend": "原地屈膝 · 双臂前摆", "alternate": "原地屈膝 · 交替摆臂"}
  if "reach_turn" in metadata["cases"]:
    cases = {"reach_turn": "转腰交替前伸", "open_close": "屈膝展臂前推"}
  if "shift_press" in metadata["cases"]:
    cases = {"shift_press": "移重转体推掌", "wave_arc": "屈膝交替挥手"}
  TITLES.update(cases)
  for name in cases:
    movie(
      m,
      source,
      name,
      metadata,
      out,
      coordination=bool({"bend", "reach_turn"} & cases.keys()),
      stride=2 if ("reach_turn" in cases or "shift_press" in cases) else 1,
    )
