"""Read existing SIMPLE segments read-only. No command mapping with write access."""

import ctypes as ct
import json
import struct
import time
from contextlib import contextmanager

import numpy as np

SHM_RDONLY = 0o10000  # Linux sys/shm.h
SIZES = (708, 568, 36)


@contextmanager
def read_segments():
  """Attach the three existing SDK segments as read-only mappings."""
  lib = ct.CDLL(None, use_errno=True)
  lib.shmat.restype = ct.c_void_p
  pointers = []
  try:
    for key_number in range(1, 4):
      key = lib.ftok(b"/home/", key_number)
      if key == -1:
        raise OSError("missing SDK key")
      sid = lib.shmget(key, 1600, 0o400)
      if sid < 0:
        raise OSError("missing SIMPLE segment or no read access")
      p = lib.shmat(sid, None, SHM_RDONLY)
      if not p or p == ct.c_void_p(-1).value:
        raise OSError("could not attach read-only")
      pointers.append(ct.c_void_p(p))

    def read():
      return tuple(ct.string_at(p, n) for p, n in zip(pointers, SIZES, strict=True))

    yield read
  finally:
    for ptr in pointers:
      lib.shmdt(ptr)


def snapshots(count=500):
  data = []
  with read_segments() as read:
    for _ in range(count):
      a = read()
      # Best effort only. The ABI has no source sequence number.
      if a == read():
        data.append(a)
      time.sleep(0.005)
  return data


def summarize(records):
  if len(records) < 400:
    raise ValueError("稳定读数不足")
  commands, states, imus = zip(*records, strict=True)
  if len(set(commands)) != 1 or len(set(states)) < 100 or len(set(imus)) < 100:
    raise ValueError("保持目标发生变化或反馈未刷新")
  cmd = np.frombuffer(commands[0][:672], dtype="<f4").reshape(28, 6)
  word, yaw, ys, pitch, ps = struct.unpack("<idddd", commands[0][672:])
  if not np.all(cmd[:, 0] == 8) or (word, yaw, ys, pitch, ps) != (3, 0, 500, 0, 500):
    raise ValueError("不在 SIMPLE 位置保持")
  fb = np.frombuffer(b"".join(states), dtype="<f4").reshape(-1, 142)
  body = fb[:, :140].reshape(-1, 28, 5)
  imu = np.frombuffer(b"".join(imus), dtype="<f4").reshape(-1, 9)
  delta = abs(body[:, :, 1] - cmd[:, 2])
  if (
    not np.isfinite(body[:, :, :3]).all()
    or not np.isfinite(imu).all()
    or not np.max(delta) < 0.003
    or not np.max(abs(np.deg2rad(fb[:, 140:]))) < 0.003
    or not np.max(np.ptp(body[:, :, 1], axis=0)) < 0.003
  ):
    raise ValueError("静止反馈存在异常，请核查，未写电机")
  knee = [3, 9]
  effort = body[:, knee, 0].astype(float)
  # At target = measured q and target speed = 0 the position term vanishes.
  predicted = -30.0 * body[:, knee, 2]
  return dict(
    motor_output=False,
    mode8_position_commands=int(np.count_nonzero(cmd[:, 0] == 8)),
    mode9_pd_commands=int(np.count_nonzero(cmd[:, 0] == 9)),
    static_samples=len(states),
    max_tracking_error_rad=float(delta.max()),
    imu_rp_mean_rad=imu[:, 6:8].mean(axis=0, dtype=float).tolist(),
    knee_effort_median_lr=np.median(effort, axis=0).tolist(),
    knee_pd_at_measured_q_lr=np.median(predicted, axis=0).tolist(),
    knee_effort_difference_lr=np.median(predicted - effort, axis=0).tolist(),
  )


if __name__ == "__main__":
  samples = snapshots()
  result = summarize(samples)
  print(
    f"SIMPLE 命令区 · 主关节模式 8 位置 {result['mode8_position_commands']} 轴，"
    f"模式 9 PD {result['mode9_pd_commands']} 轴，头部 2 轴另计。当前为位置保持。"
  )
  print("左、右膝顺序。effort 为 SDK 原始读数，非足底力。仅诊断，不代表允许接管。")
  print(json.dumps(dict(result, discarded=500 - len(samples)), allow_nan=False))
