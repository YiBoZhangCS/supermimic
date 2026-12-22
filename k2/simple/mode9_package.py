"""Build the policy component for the reviewed x86 K2 using an existing release."""

import argparse
import hashlib
import shutil
from pathlib import Path

SOURCE_MANIFEST = "d590077c5c270aa992f2210cf89fe4790fccb904d1779cdb3de1ac2b94662dd7"
FILES = (
  "bridge",
  "ground_readback",
  "health_stream",
  "hybrid",
  "hybrid_check",
  "mode",
  "mode9_prepare",
  "mode9_session",
  "mode9_worker",
  "online",
  "pd_contract",
  "rollout_monitor",
)


def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


def build(base, dest):
  src = Path(__file__).resolve().parent
  manifest = base / "checksums"
  if sha(manifest) != SOURCE_MANIFEST:
    raise ValueError("unrecognized policy release")
  entries = []
  for line in manifest.read_text().splitlines():
    expected, name = line.split("  ", 1)
    if name.startswith("raw/") or name == "support.npz":
      if sha(base / name) != expected:
        raise ValueError(f"asset mismatch {name}")
      entries.append(line)
  dest.mkdir(exist_ok=False, parents=True)
  sources = [src / (name + ".py") for name in FILES] + [
    src.parent / "replay.py",
    src / "rollout_monitor.sh",
    src / "abi.cpp",
    src / "mode9_client.hpp",
    src / "mode9_dispatch.hpp",
    src / "mode9_dispatch_test.cpp",
    src / "mode9_dispatch_test.sh",
    src / "mode9_host.hpp",
    src / "mode9_contract_test.cpp",
    src / "mode9_build.sh",
  ]
  for source in sources:
    target = dest / source.name
    shutil.copyfile(source, target)
    entries.append(f"{sha(target)}  {target.name}")
  (dest / "checksums").write_text("\n".join(entries) + "\n")
  print(sha(dest / "checksums"))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("base", type=Path)
  p.add_argument("dest", type=Path)
  build(**vars(p.parse_args()))
