"""Single-user SDK host adapter. Private inherited socket only, no motor endpoint."""

import argparse
import os
import socket
import struct
import time
from pathlib import Path

if __package__:
  from k2.simple.mode9_session import Acceptance, Feedback, Mode9Session, require
  from k2.simple.pd_contract import inspect
else:
  # Isolated Python does not import files from the current working directory.
  import sys

  sys.path.insert(0, str(Path(__file__).resolve().parent))
  from mode9_session import Acceptance, Feedback, Mode9Session, require
  from pd_contract import inspect

# ABI v1. Messages are local to one x86 host. No remote clients or pickle.
REQUEST = struct.Struct("<4sQqQQQ")
RESPONSE = struct.Struct("<4sQqQQ")
SIZE = REQUEST.size + 708 + 568 + 36
MAGIC = b"K2H1"


def unpack(data, seq):
  require(len(data) == SIZE, "wrong request length")
  tag, t, index, accepted_ns, sample_ns, imu_ns = REQUEST.unpack_from(data)
  require(tag == MAGIC and t == seq, "wrong session sequence")
  raw = data[REQUEST.size :]
  return Acceptance(index, raw[:708], accepted_ns), Feedback(
    raw[708:1276], raw[1276:], sample_ns, imu_ns
  )


def respond(pipe, data):
  require(pipe.send(data, socket.MSG_DONTWAIT) == len(data), "short host response")


def serve(pipe, session):
  require(
    pipe.family == socket.AF_UNIX and pipe.type == socket.SOCK_SEQPACKET,
    "local message socket required",
  )
  _, uid, _ = struct.unpack(
    "3i", pipe.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
  )
  require(os.geteuid() != 0 and uid == os.geteuid(), "unexpected peer identity")
  startup = []
  prior = None
  previous_ns = 0
  seq = 0
  respond(pipe, RESPONSE.pack(b"RDY1", 0, -1, 0, 0))
  try:
    while True:
      data = pipe.recv(SIZE + 1)
      if not data or data == b"STOP":
        return
      accepted, frame = unpack(data, seq)
      require(
        0 <= time.monotonic_ns() - min(frame.sample_ns, frame.imu_ns) < 14_000_000,
        "expired request",
      )
      if seq < 25:
        # The incumbent stays in closed-loop control. Its changing targets
        # remain valid during the stationary observation window.
        require(
          accepted.index == -1
          and accepted.accepted_ns > previous_ns
          and 0 <= frame.sample_ns - accepted.accepted_ns < 30_000_000,
          "missing or stale hold acceptance",
        )
        prior = inspect(accepted.packet, session.codec, prior)
        previous_ns = accepted.accepted_ns
        startup.append(frame)
        if len(startup) < 25:
          respond(pipe, RESPONSE.pack(b"OBS1", seq, -1, 0, 0))
          seq += 1
          continue
        proposal = session.acquire(startup, accepted)
      else:
        proposal = session.advance(frame, accepted)
      if proposal is None:
        require(session.phase == "returned", "unconfirmed completion")
        respond(pipe, RESPONSE.pack(b"END1", seq, -1, 0, 0))
        return
      require(time.monotonic_ns() < proposal.valid_until_ns, "expired during delivery")
      respond(
        pipe,
        RESPONSE.pack(
          b"PD91", seq, proposal.index, proposal.proposed_ns, proposal.valid_until_ns
        )
        + proposal.packet,
      )
      seq += 1
  finally:
    if session.phase != "returned":
      session.stop()


if __name__ == "__main__":
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("sequence")
  args = p.parse_args()
  root = Path(__file__).resolve().parent
  with socket.socket(fileno=3) as channel:
    serve(channel, Mode9Session(root, args.sequence))
