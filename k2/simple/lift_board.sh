#!/bin/bash
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID != 0 && $(pwd -P) == /home/kepler/zyb/simple-1222/lift-* ]]
sha256sum --quiet -c checksums.sha256
exec 9>.lift.lock
flock -n 9 || { echo "Another lift client is running" >&2; exit 3; }
export ROS_LOG_DIR="$PWD/roslog" PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
source /kepler/setup.bash
source /kepler/application/kpl_control_sdk_k2/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
exec /usr/bin/python3 -sB ./lift_board.py "$@"
