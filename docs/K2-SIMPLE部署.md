# K2 启动与六动作复现

在开发机运行。服务全关时先看文末冷启动。

```bash
cd /home/zyb/research/projects/supermimic
./k2.sh status
```

## 1. 左臂连续回收 · 会驱动真机

仅在 STAND、上次任务已结束且没有其他控制端时操作。确认吊挂、清场、空手、整条路径无障碍、独立急停有人值守。右踝反复跳变或机器人异常时停止试验。**单次任务提交后 W、断网、退出终端都无法取消。** 遇险用独立急停，结果未知禁止重发。

| 命令 | 目的 |
|---|---|
| `./k2.sh home-check` | 只读检查当前位置和回程。必须看到 CHECK ONLY 和 ROS closed |
| `./k2.sh home` | 输入 `K2 HOME` 并回车，左臂一次连续回到肩约 2.98°、肘约 5.73°。完成后复查站姿 |
| `./k2.sh lift-check` | 可选，检查从初始站姿前抬的路径 |
| `./k2.sh lift` | 输入 `K2 LIFT`，执行已核对的模型规划端点，手端约前移 22 cm、上移 6.7 cm。用 home 回收 |

不再逐段下发。只在起点、终点检查反馈。手臂任务调用厂商位置规划器，未接管腿部。已在本机真实反馈下预检回收，单次连续大幅动作尚未带动力验收。

## 2. 一条命令跑 Policy · 无电机输出

`run` 立即加载 30,000 步 ONNX，在本机 MuJoCo 里用实时仿真反馈跑完整动作并核对轨迹，不需要按 W、SSH 或切换模式。录像左侧为参考，右侧为模型闭环结果。

| 难度 | 动作和录像 | 直接复现 | 控制机离线推理 |
|---|---|---|---|
| 简单 | [浅屈膝双臂前摆](../../../runtime/simple-1222/compact-30000/video/bend.mp4) | `./k2.sh run bend` | `./k2.sh replay bend` |
| 简单 | [屈膝交替摆臂](../../../runtime/simple-1222/compact-30000/video/alternate.mp4) | `./k2.sh run alternate` | `./k2.sh replay alternate` |
| 中等 | [转腰交替前伸](../../../runtime/simple-1222/medium-30000/selected/reach_turn.mp4) | `./k2.sh run reach_turn` | `./k2.sh replay reach_turn` |
| 中等 | [屈膝展臂、前推、再展臂](../../../runtime/simple-1222/medium-30000/selected/open_close.mp4) | `./k2.sh run open_close` | `./k2.sh replay open_close` |
| 困难 | [原地萨尔萨](../../../runtime/simple-1222/graded-30000/video/dance.mp4) | `./k2.sh run dance` | `./k2.sh replay dance` |
| 困难 | [起步慢跑](../../../runtime/simple-1222/graded-30000/video/jog.mp4) | `./k2.sh run jog` | `./k2.sh replay jog` |

`replay` 用机载 CPU 和录制的仿真反馈。看到提示后按 W 连续开始，再按 W 结束。无需切 SIMPLE。若要在本机按 W 演练，把 `run` 换成 `rehearse`。小场地先看前四条。慢跑约 5.6 m，末帧仍在前进。

## 3. SIMPLE 真实反馈推理 · 不写电机

STAND 是启动回零后的站立模式，手臂仍可运动。SIMPLE 是全身共享内存控制模式。只有这组真实反馈测试需要切换。切模式本身涉及电机，保护条件同第 1 节。

| 命令 | 目的 |
|---|---|
| `./k2.sh status` | 确认 STAND、40 OP + 和「初始站姿检查通过」 |
| `./k2.sh simple` | 输入 `K2 SIMPLE`，厂商重新下发保持目标 |
| `./k2.sh policy reach_turn` | 按 W 启动真实反馈影子推理，可把动作名换成表中任一项。再次按 W 结束 |
| `./k2.sh stand` | 确认推理结束、允许回零后输入 `K2 STAND`，切回站立并回零，仍使能 |

`enabled=false` 表示策略输出被丢弃。六动作未开放全身带动力写入。SIMPLE 可重复执行旧目标，W 只能停推理，无法保证电机停止。

## 冷启动 · 仅当服务全关时

已在 STAND 且服务正常时跳过。不要启动 `kepler-humanoid-rl`。

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `ssh -t kepler 'sudo systemctl start ethercat kepler-imu'` | 启动总线和 IMU |
| 2 | `ssh kepler 'ethercat master; ethercat slaves'` | 等待主站 Idle、40 个从站 PREOP 且无故障。已有其他主站时停在这里 |
| 3 | `ssh -t kepler 'sudo systemctl start kepler-k2-control-node'` | **使能并自动回零**，等站姿稳定 |
| 4 | `ssh -t kepler 'sudo systemctl start kepler-control-api'` | 启动 Orin 要用的接口。该服务也会拉起控制节点，勿提前启动 |
| 5 | `./k2.sh status` | 确认前四项 active、腿部 RL inactive、40 OP +、STAND |

[仿真结果与续训](K2-SIMPLE评估与续训.md)
