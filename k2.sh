#!/bin/bash
# Developer workstation. Only explicit, interactive arm and mode actions can move K2.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
ssh_cmd=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=7)
mode() {
  local code
  code=$(python3 -c 'import pathlib,shlex;print(shlex.quote(pathlib.Path("k2/simple/mode.py").read_text()))')
  "${ssh_cmd[@]}" "$1" kepler "set -eo pipefail
    cd /home/kepler/zyb/simple-1222
    umask 077
    export ROS_LOG_DIR=\$PWD/ros-verify-logs PYTHONDONTWRITEBYTECODE=1
    source /opt/ros/humble/setup.bash
    source /kepler/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_IPV4_INTERFACE=enp6s0 CYCLONEDDS_URI=file:///home/kepler/.ros/cyclonedds.xml ROS_DOMAIN_ID=48
    exec /usr/bin/python3 -sB -c $code $2"
}
[[ $# == 1 || ( $# == 2 && ( $1 == run || $1 == policy || $1 == rehearse || $1 == replay ) ) ]] || { echo '用法 ./k2.sh status | home-check | home | run|rehearse [bend|alternate|reach_turn|open_close|dance|jog] | lift-check | lift | lower | arm-check | arm-out | arm-return | simple | policy|replay [动作名] | stand';exit 2; }
case "$1" in
  status)
    "${ssh_cmd[@]}" -T kepler 'for s in ethercat kepler-imu kepler-k2-control-node kepler-control-api kepler-humanoid-rl; do echo "$s $(systemctl is-active "$s.service")"; done
      ps -C control_node,full_body_stream,humanoid_rl_node,upper_body_tcp_,full_body_tcp_s -o comm=
      if systemctl is-active --quiet ethercat; then ethercat slaves | awk "{print \$3,\$4}" | sort | uniq -c; fi'
    mode -T status ;;
  home-check|home|lower|lift|lift-check)
    mode -T status
    dir=/home/kepler/zyb/simple-1222/single-f3feef587e1a
    case "$1" in
      home-check) exec "${ssh_cmd[@]}" -T kepler-orin "cd $dir && bash single_arm.sh home" ;;
      lift-check) exec "${ssh_cmd[@]}" -T kepler-orin "cd $dir && bash single_arm.sh lift" ;;
      lift) exec "${ssh_cmd[@]}" -t kepler-orin "cd $dir && bash single_arm.sh lift --execute" ;;
      home|lower)
        "${ssh_cmd[@]}" -t kepler-orin "cd $dir && bash single_arm.sh home --execute"
        mode -T check-home ;;
    esac ;;
  rehearse|run)
    case "${2:-bend}" in
      bend|alternate) pack=compact-30000/v2 ;;
      reach_turn|open_close) pack=medium-30000/final ;;
      dance|jog) pack=graded-30000/bundle ;;
      *) exit 2 ;;
    esac
    export PYTHONPATH="$PWD/../../references/supersonic:$PWD/src"
    export K2_XML="$PWD/../../references/pilot/resources/models/full_body/1230-URDF-version-fixed.xml"
    export K2_COMPACT="$PWD/../../runtime/simple-1222/$pack"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    kind=simulation
    if [[ "$1" == run ]]; then kind=run; fi
    exec ../../runtime/supersonic/pc-env/bin/python -B -m k2.simple.continuous "$kind" "${2:-bend}" ;;
  arm-check|arm-out|arm-return)
    mode -T status
    dir=/home/kepler/zyb/simple-1222/arm-030000-b1ace1fd76
    case "$1" in
      arm-check) exec "${ssh_cmd[@]}" -T kepler-orin "cd $dir && bash arm_trial.sh out" ;;
      arm-out) exec "${ssh_cmd[@]}" -t kepler-orin "cd $dir && bash arm_trial.sh out --execute" ;;
      arm-return) exec "${ssh_cmd[@]}" -t kepler-orin "cd $dir && bash arm_trial.sh return --execute" ;;
    esac ;;
  simple|stand) mode -t "$1" ;;
  policy|replay)
    probe="${2:-hold}"
    case "$probe" in hold|arm_probe|reach|turn|lift|dance|jog|bend|alternate|reach_turn|open_close) ;; *) exit 2 ;; esac
    if [[ "$1" == policy ]]; then
      mode -T check-simple
      source_mode=shadow
    else
      source_mode=replay
    fi
    exec "${ssh_cmd[@]}" -t kepler "cd /home/kepler/zyb/simple-1222/keys-80dd52cf7b8d && bash shadow_keys.sh $probe $source_mode" ;;
  *) echo "未知命令"; exit 2 ;;
esac
