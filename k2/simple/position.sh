#!/bin/bash
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID == 1000 && $(pwd -P) == /home/kepler/zyb/simple-1222/pos-* ]]
sha256sum --quiet -c sources.sha256
sha256sum --quiet -c build.sha256
case "$1" in
  bend|alternate) [[ -x position_gate && ! -e pair_gate ]] ;;
  pair) [[ -x pair_gate && ! -e position_gate ]] ;;
  *) exit 2 ;;
esac
exec 9>../.position-rollout.lock
flock -n 9 || { echo '已有策略进程'; exit 2; }
export K2_POSITION_PARALLEL=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
p=/home/kepler/miniconda3/envs/supersonic/bin/python
case "$2" in
  check) exec taskset -c 1 "$p" -B physical.py "$1" --link "$3" ;;
  live)
    [[ -t 0 && -t 1 ]]
    echo '即将进入真机带动力流程。sudo 仅为打开厂商同步对象。'
    /usr/bin/sudo -v
    exec taskset -c 1 "$p" -B physical.py "$1" --link "$3" --execute ;;
  *) exit 2 ;;
esac
