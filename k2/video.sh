#!/bin/bash
set -euo pipefail
umask 077
source k2/env.sh
export MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=3
nice -n 10 "$PY" -u -m k2.video "$@"
