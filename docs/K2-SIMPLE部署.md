# K2 现场命令 · 30,000 步

在开发机执行。**W 能中断连续推理，不能保证电机停下。** 实机需吊挂、清场、空手、独立急停有人值守，关闭其他控制端。遇到危险按现场规程使用独立急停，不要靠 W、断网、切模式或回零救险。

```bash
cd /home/zyb/research/projects/supermimic
./k2.sh status
```

## 当前在 STAND，左臂停在半程

仅限上次左臂正常暂停、没有进行中的任务，且其余关节都在起始位置。异常或上一条命令结果未知时不要重发。

| 命令 | 目的 |
|---|---|
| `./k2.sh home-check` | 只读核对左臂回程和驱动状态，等到 `CHECK ONLY`、`ROS closed` |
| `./k2.sh home` | **会动左臂。** 确认回程净空，等提示轻按 W，恢复到左肩约 2.98°、左肘约 5.73°。最后自动复查 30 轴 |
| `./k2.sh status` | 确认 STAND 和「初始站姿检查通过」。未通过时看具体关节，勿强行切换 |

`home` 只收回本次左肩、左肘。它复用厂商分段任务，第二次 W 只能取消后续段，当前段可能继续。原来的 `lift`、`lower` 也受此限制。

## STAND 和 SIMPLE

| 模式 | 作用 |
|---|---|
| STAND | 控制服务启动使能、回零后进入的站立模式。厂商维持腿部站姿，手臂可独立运动。左臂策略和回收都在这里运行 |
| SIMPLE | 厂商全身共享内存控制模式。本项目读取真实全身反馈的 50 Hz 策略用它。进入该模式只建立保持目标，不自动启动策略 |

`stand` 用于从 SIMPLE 返回 STAND，会触发回零。已经处于 STAND 时再次调用只报告状态。要恢复暂停的左臂用 `home`。

## 连续 W 测试 · 无电机输出

选 [原地浅屈膝、双臂前摆](../../../runtime/simple-1222/compact-30000/video/bend.mp4) 或 [原地屈膝、左右交替摆臂](../../../runtime/simple-1222/compact-30000/video/alternate.mp4)。下表的 `bend` 可换成 `alternate`。提示出现后**轻按 W 开始，再按 W 结束**。不用回车，不逐段等待，不自动重启。

| 命令 | 目的 |
|---|---|
| `./k2.sh rehearse bend` | 开发机 MuJoCo 闭环，完全不连机器人 |
| `./k2.sh replay bend` | x86 用录制的仿真反馈连续推理，无需切换模式 |
| `./k2.sh simple` | **会切换控制模式**。确认初始站姿及唯一控制端后输入 `K2 SIMPLE`，厂商重新设置全身保持目标 |
| `./k2.sh policy bend` | 在 SIMPLE 用真实反馈做影子推理。看到 `operator_stop` 只表示推理中断，`enabled=false` 表示策略没有写电机 |
| `./k2.sh stand` | 推理已退出、姿态符合要求且现场允许回零后输入 `K2 STAND`。**会自动回零，仍使能** |

本机 SIMPLE 会继续读取最后的目标。控制端没有经过验证的撤权和制动确认，当前未开放全身带动力 Policy。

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
