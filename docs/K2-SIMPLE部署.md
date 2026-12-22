# K2 真机启动命令

在开发机执行，模型和脚本已装到两块板子。先确认吊挂、清场、独立急停有人值守，无 VLA、手柄、TCP 主站或其他控制端。逐条运行，异常时停止操作，结果未知不要重发。断开 SSH 不会急停。

```bash
cd /home/zyb/research/projects/supermimic
```

## 1. 从服务全关启动

已在 STAND 且服务正常时跳到第 2 节。不要启动 `kepler-humanoid-rl`。

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `ssh -t kepler 'sudo systemctl start ethercat kepler-imu'` | 启动总线和 IMU |
| 2 | `ssh kepler 'ethercat master; ethercat slaves'` | 等待主站 Idle、40 个从站 PREOP 且无故障。已有其他主站时停在这里 |
| 3 | `ssh -t kepler 'sudo systemctl start kepler-k2-control-node'` | **使能并自动回零**，等站姿稳定 |
| 4 | `ssh -t kepler 'sudo systemctl start kepler-control-api'` | 启动 Orin 要用的接口。该服务也会拉起控制节点，勿提前启动 |
| 5 | `./k2.sh status` | 确认前四项 active、腿部 RL inactive、40 OP +、STAND |

## 2. 实机前抬与回收 · 保持 STAND

**这一组会让左臂运动，无需切 SIMPLE。** 30,000 步模型在开发机按实测关节角逐段推理，Orin 只允许左肩、左肘运动。上次手端约 6 cm，本次预计约 23 cm。先检查整个路径净空，双手空载。新版已做真机只读预检，首次带动力仍需现场验证。

| 命令 | 目的 |
|---|---|
| `./k2.sh status` | 确认 STAND、40 OP +、起点左肩约 3°、左肘约 5.7° |
| `./k2.sh rehearse` | 本机演练按键，不连接机器人。轻按 W 开始，再按 W 停止 |
| `./k2.sh lift-check` | 只读检查真机反馈、模型和手端范围，等到 `CHECK ONLY` 和 `ROS closed` |
| `./k2.sh lift` | 等待提示，轻按一次 W，左臂分段前抬。预计终点左肩 21.3°、左肘 16.6° |
| `./k2.sh lower` | 确认上条命令已退出、姿态稳定且回程无障碍，再按 W 分段回收 |
| `./k2.sh status` | 复查是否回到起点，STAND 仍使能 |

**W 只能阻止后续段，不能撤销当前段，不能替代独立急停。** 不用回车，不要长按。运动期间终端保持焦点。第二次按 W 后等待当前段结束和 `CONTROL released`、`ROS closed`。首次建议前抬一小段就按 W，确认停止后再单独回收。异常或结果未知时按现场应急规程处理，不要自动回收或重试。

[左臂起止姿态](../../../runtime/simple-1222/graded-30000/arm-plan.png) · [旧版微抬命令](K2左臂现场首试.md)

## 3. 全身仿真与真机只读推理

先看 [左臂前抬](../../../runtime/simple-1222/graded-30000/video/lift.mp4) · [原地萨尔萨](../../../runtime/simple-1222/graded-30000/video/dance.mp4) · [起步慢跑](../../../runtime/simple-1222/graded-30000/video/jog.mp4)。左半是参考，右半是全身策略闭环。第 2 节只驱动两轴，节奏与全身仿真不同。

以下 `policy` 命令在 x86 做 50 Hz 影子推理，**不驱动电机**。跑步片段结束时仍在前进。全身失联保护和接管尚未验证，不提供真机跳舞、跑步写入命令。

| 命令 | 目的 |
|---|---|
| `./k2.sh simple` | 先回收至初始站姿。确认吊挂、无其他写端后输入 `K2 SIMPLE`，厂商重新下发保持目标 |
| `./k2.sh policy lift` | 用左臂前抬参考测试全身推理 |
| `./k2.sh policy dance` | 换成原地萨尔萨参考 |
| `./k2.sh policy jog` | 换成慢跑参考 |
| `./k2.sh stand` | 确认推理退出、现场允许回零后输入 `K2 STAND`，**自动回零** |

[模型评估与续训](K2-SIMPLE评估与续训.md)
