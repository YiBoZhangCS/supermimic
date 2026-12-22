"""Round-trip presence check. No robot APIs, commands or credentials."""

import argparse
import os
import re
import secrets
import select
import struct
import subprocess
import sys
import time
from pathlib import Path


def path_for(token):
  if not re.fullmatch(r"[a-f0-9]{32}", token):
    raise ValueError("session id")
  return Path(__file__).resolve().parent / (".present-" + token)


def recent(file):
  data = os.pread(file.fileno(), 8, 0)
  if (
    len(data) != 8
    or not 0 <= time.monotonic_ns() - struct.unpack("<q", data)[0] < 200_000_000
  ):
    raise RuntimeError("operator link timeout")


def serve(token):
  path = path_for(token)
  with path.open("xb", buffering=0) as f:
    try:
      while True:
        mark = time.monotonic_ns()
        nonce = secrets.token_hex(8).encode() + b"\n"
        os.write(1, nonce)
        if (
          not select.select([0], [], [], 0.18)[0]
          or sys.stdin.buffer.readline(64) != nonce
        ):
          return
        if time.monotonic_ns() - mark >= 180_000_000:
          return
        os.pwrite(f.fileno(), struct.pack("<q", mark), 0)
        time.sleep(0.04)
    finally:
      path.unlink(missing_ok=True)


def session(folder, case, live):
  if not re.fullmatch(r"/home/kepler/zyb/simple-1222/pos-[a-f0-9]{12}", folder):
    raise ValueError("board package")
  if live and not (sys.stdin.isatty() and sys.stdout.isatty()):
    raise SystemExit("interactive operator required")
  token = secrets.token_hex(16)
  ssh = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "UpdateHostKeys=no",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ServerAliveInterval=1",
    "-o",
    "ServerAliveCountMax=2",
    "-o",
    "ConnectTimeout=7",
  ]
  prefix = f"cd {folder} && sha256sum --quiet -c sources.sha256 && "
  presence = subprocess.Popen(
    ssh
    + [
      "-T",
      "kepler",
      prefix + f"umask 077 && exec /usr/bin/python3 -sB presence.py --serve {token}",
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    bufsize=0,
  )
  runner = None
  try:
    while runner is None or runner.poll() is None:
      if not select.select([presence.stdout], [], [], 9 if runner is None else 1)[0]:
        raise RuntimeError("heartbeat delayed")
      challenge = presence.stdout.readline(64)
      if not re.fullmatch(rb"[0-9a-f]{16}\n", challenge):
        raise RuntimeError("heartbeat disconnected")
      presence.stdin.write(challenge)
      if runner is None:
        operation = "live" if live else "check"
        runner = subprocess.Popen(
          ssh
          + [
            "-t" if live else "-T",
            "kepler",
            prefix + f"exec bash position.sh {case} {operation} {token}",
          ]
        )
    return runner.returncode
  finally:
    presence.stdin.close()
    presence.stdout.close()
    if runner is not None and runner.poll() is None:
      runner.terminate()
    try:
      presence.wait(timeout=1)
    except subprocess.TimeoutExpired:
      presence.terminate()


if __name__ == "__main__":
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--serve")
  p.add_argument("--folder")
  p.add_argument("--case", choices=("bend", "alternate", "pair"))
  p.add_argument("--live", action="store_true")
  args = p.parse_args()
  if args.serve:
    serve(args.serve)
  else:
    raise SystemExit(session(args.folder, args.case, args.live))
