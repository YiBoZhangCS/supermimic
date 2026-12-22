#!/bin/bash
# Developer workstation. Arm, mode and legacy rollout actions require interaction.
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
ssh_cmd=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=7)
mode() {
  local code module=mode
  if [[ $2 == boot-check || $2 == prepare ]]; then module=boot; fi
  if [[ $2 == ground-check ]]; then module=ground_readback; fi
  code=$(python3 -c 'import pathlib,shlex,sys;print(shlex.quote(pathlib.Path(sys.argv[1]).read_text()))' "k2/simple/$module.py")
  "${ssh_cmd[@]}" "$1" kepler "set -eo pipefail
    cd /home/kepler/zyb/simple-1222
    umask 077
    export ROS_LOG_DIR=\$PWD/ros-verify-logs PYTHONDONTWRITEBYTECODE=1
    source /opt/ros/humble/setup.bash
    source /kepler/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_IPV4_INTERFACE=enp6s0 CYCLONEDDS_URI=file:///home/kepler/.ros/cyclonedds.xml ROS_DOMAIN_ID=48
    exec /usr/bin/python3 -sB -c $code $2"
}
[[ $# == 1 || ( $# == 2 && ( $1 == mode9-prepare || $1 == pd-check || $1 == hybrid-check || $1 == rollout || $1 == rollout-check || $1 == run || $1 == policy || $1 == rehearse || $1 == replay ) ) ]] || { echo '用法 ./k2.sh boot-check | prepare | status | ground-check | mode9-prepare [动作名或series] | pd-check 动作名或series | hybrid-check shift_press|wave_arc | rollout-check [pair|bend|alternate] | rollout pair|bend|alternate | home-check | home | run|rehearse [bend|alternate|reach_turn|open_close|dance|jog] | lift-check | lift | lower | arm-check | arm-out | arm-return | simple | policy|replay [动作名] | stand';exit 2; }
case "$1" in
  boot-check) mode -T boot-check ;;
  prepare) mode -t prepare; mode -T status ;;
  ground-check)
    mode -T check-simple
    mode -T ground-check
    mode -T check-simple ;;
  status)
    "${ssh_cmd[@]}" -T kepler 'for s in ethercat kepler-imu kepler-k2-control-node kepler-control-api kepler-humanoid-rl; do echo "$s $(systemctl is-active "$s.service")"; done
      ps -C control_node,full_body_stream,humanoid_rl_node,upper_body_tcp_,full_body_tcp_s -o comm=
      if systemctl is-active --quiet ethercat; then ethercat slaves | awk "{print \$3,\$4}" | sort | uniq -c; fi
      if systemctl is-active --quiet kepler-humanoid-rl; then
        echo "厂商 RL 在运行。先 ./k2.sh boot-check 确认空闲，再 ./k2.sh prepare"
        exit 1
      fi'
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
  mode9-prepare|pd-check)
    clips="${2:-}"
    if [[ $1 == mode9-prepare && $# == 1 ]]; then clips=series; fi
    if [[ $clips == series ]]; then
      clips=bend,alternate,open_close,reach_turn,shift_press,lift,wave_arc
    fi
    if [[ ! $clips =~ ^[a-z_]+(,[a-z_]+){0,7}$ ]]; then
      echo '指定一个动作、series 或用英文逗号分隔的 1 至 8 个动作名' >&2
      exit 2
    fi
    IFS=, read -r -a selected <<< "$clips"
    for clip in "${selected[@]}"; do
      case "$clip" in
        neutral|lift|bend|alternate|reach_turn|open_close|shift_press|wave_arc) ;;
        *) echo '动作名未收录' >&2; exit 2 ;;
      esac
    done
    if [[ $1 == mode9-prepare ]]; then
      mode -T check-simple
      echo '加载实机策略组件，读取现场关节、IMU 和驱动状态。不会切换模式或发动作。'
      "${ssh_cmd[@]}" -T kepler "set -eo pipefail
        cd /home/kepler/zyb/simple-1222/mode9-2e5b1ff618bb
        test \$(pwd -P) = /home/kepler/zyb/simple-1222/mode9-2e5b1ff618bb
        echo '2e5b1ff618bb5655eec3838a02504defb9c239276ca1d15ae5640938aeaf8d3b  checksums' | sha256sum --quiet -c -
        sha256sum --quiet -c checksums
        umask 077
        exec 9>../.position-rollout.lock
        flock -n 9 || { echo '已有策略进程' >&2; exit 2; }
        unset PYTHONPATH
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
        exec taskset -c 0,1,3 /home/kepler/miniconda3/envs/supersonic/bin/python -B mode9_prepare.py $clips" |
        python3 -c 'import json,sys
r=json.load(sys.stdin)
print("模型 {policy_step} 步 · {frames} 帧现场反馈 · 策略 {policy_pd_axes} PD + {policy_position_axes} 位置".format(**r))
print("现场命令区 · 模式 8 共 {robot_mode8_command_axes} 轴 · 模式 9 共 {robot_mode9_command_axes} 轴 · 头部另计".format(**r))
print("未接管。没有输出电机指令。")'
      mode -T check-simple
      exit 0
    fi
    echo '全身 PD 板端隔离测试。使用落地静态样本初始化，反馈来自板载 MuJoCo，不写电机。'
    "${ssh_cmd[@]}" -T kepler "set -eo pipefail
      cd /home/kepler/zyb/simple-1222/pd-d590077c5c27
      test \$(pwd -P) = /home/kepler/zyb/simple-1222/pd-d590077c5c27
      echo 'd590077c5c270aa992f2210cf89fe4790fccb904d1779cdb3de1ac2b94662dd7  checksums' | sha256sum --quiet -c -
      sha256sum --quiet -c checksums
      umask 077
      exec 9>../.position-rollout.lock
      flock -n 9 || { echo '已有策略进程'; exit 2; }
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
      unset PYTHONPATH
      exec taskset -c 0,1,3 /home/kepler/miniconda3/envs/supersonic/bin/python -B pd_station.py $clips complete --paced" ;;
  hybrid-check)
    case "${2:-}" in shift_press|wave_arc) ;; *) echo '指定 shift_press 或 wave_arc' >&2; exit 2 ;; esac
    mode -T check-simple
    echo '双脚承重仿真记录，22 PD + 8 位置。板端仅复算，不写电机。'
    "${ssh_cmd[@]}" -T kepler "set -eo pipefail
      cd /home/kepler/zyb/simple-1222/hybrid-0d567ed93e8f
      test \$(pwd -P) = /home/kepler/zyb/simple-1222/hybrid-0d567ed93e8f
      echo '0d567ed93e8f65dc065fa3ce08adad581714f8613faf0775f166892f2487ade1  checksums' |sha256sum --quiet -c -
      sha256sum --quiet -c checksums
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1
      unset PYTHONPATH
      p=/home/kepler/miniconda3/envs/supersonic/bin/python
      exec taskset -c 1 \$p -B hybrid_check.py $2 ground" ;;
  rollout|rollout-check)
    if [[ "$1" == rollout && $# != 2 ]]; then
      echo "真机动作必须明确指定。落地双臂为 pair" >&2
      exit 2
    fi
    case "${2:-bend}" in
      pair)
        dir=/home/kepler/zyb/simple-1222/pos-6c83650146ed
        "${ssh_cmd[@]}" -T kepler "cd $dir && test \$(pwd -P) = $dir && sha256sum --quiet -c - <<'PIN'
6c83650146ed7f75f6e3864027844730b046f80f9fdb56cf6df9b0329e50954f  sources.sha256
77d041f0d3487b9672d67c55b68362ec7a3dff4b282cd082fa088db060f86104  pair_gate
426068e5f3d76eaa4b33c50596437306facdee3b582f2bc1f325d3b7d4bd9d9e  pair_fixture
PIN"
        ;;
      bend|alternate) dir=/home/kepler/zyb/simple-1222/pos-fb5e88ff026c ;;
      *) echo "全身落地动作尚未开放电机写入。" >&2; exit 2 ;;
    esac
    mode -T check-simple
    if [[ "$1" == rollout-check ]]; then
      exec python3 -B -m k2.simple.presence --folder "$dir" --case "${2:-bend}"
    fi
    [[ -t 0 && -t 1 ]] || { echo "真机需要交互终端" >&2; exit 2; }
    if [[ $2 == pair ]]; then
      mode -T ground-check
      mode -T check-simple
      echo '仅限双脚承重、可靠防跌、独立急停值守。单次双臂，腿腰头目标保持。'
    else
      echo 'SIMPLE 真机试验。双腿、双臂将运动。仅在可靠承载吊挂及独立急停值守下继续。'
    fi
    python3 -B -m k2.simple.presence --folder "$dir" --case "$2" --live
    mode -T check-simple
    echo "已确认 SIMPLE 初始位。下一条需单独启动。"
    ;;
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
