#!/bin/bash
# Run locally on the Orin, not as root. No service or state changes.
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
[[ $EUID != 0 && $(pwd -P) == /home/kepler/zyb/* ]]
sha256sum -c checksums.sha256
exec 9>.single.lock
flock -n 9 || exit 3
export ROS_LOG_DIR="$PWD/roslog" PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
source /kepler/setup.bash
source /kepler/application/kpl_control_sdk_k2/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
exec /usr/bin/python3 -sB ./single_arm.py "$@"
