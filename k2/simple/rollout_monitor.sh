#!/bin/bash
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
export ROS_LOG_DIR="$PWD/roslog" PYTHONDONTWRITEBYTECODE=1
source /opt/ros/humble/setup.bash
source /kepler/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_IPV4_INTERFACE=enp6s0 CYCLONEDDS_URI=file:///home/kepler/.ros/cyclonedds.xml ROS_DOMAIN_ID=48
exec /usr/bin/python3 -sB rollout_monitor.py
