#!/bin/bash
# No mode request, command SHM or actuator writer. One foreground keyboard session.
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID != 0 && $(pwd -P) == /home/kepler/zyb/simple-1222/keys-* ]]
sha256sum --quiet -c sources.sha256
case "$1" in
  reach_turn|open_close) bundle=medium-030000-49e12a1d93ee; sha=49e12a1d93ee34147c4abadffaa4c9f33895bb0c8c9cd8fb2ee58f7a7e0d6d99 ;;
  bend|alternate) bundle=compact-030000-e9b95924f4bf; sha=e9b95924f4bf5c88d2c4def8b518c43b41744c4aa14c2fdb121b6a81d25099fc ;;
  lift|dance|jog) bundle=graded-030000-32d08fa8c17a; sha=32d08fa8c17a50e17faf5b71626010b9c5e5d547b030a27a694a9b01e74ff6ab ;;
  hold|arm_probe|reach|turn) bundle=step-030000-dbbac28a98; sha=6c3ccd26a7b9e4fc7f6c02341ada4bf627571dc446d1d930d1e0c0e689502b88 ;;
  *) exit 2 ;;
esac
case "$2" in shadow|replay) ;; *) exit 2 ;; esac
base=/home/kepler/zyb/simple-1222/$bundle
(
  cd "$base"
  test "$(pwd -P)" = "$base"
  echo "$sha  manifest.json" | sha256sum --quiet -c -
  sha256sum --quiet -c native.sha256
)
export HOME=$PWD TMPDIR=$PWD XDG_CACHE_HOME=$PWD/cache PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
exec nice -n 15 /home/kepler/miniconda3/envs/supersonic/bin/python -B -c '
import sys
from pathlib import Path
from continuous import shadow
shadow(Path(sys.argv[1]),sys.argv[2],sys.argv[3]=="replay")
' "$base" "$1" "$2"
