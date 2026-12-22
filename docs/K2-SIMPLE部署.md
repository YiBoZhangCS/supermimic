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

## 2. 让左臂实际前抬、回收

保持 STAND。执行 30,000 步模型仿真提取的两个位置端点，手端主要向前移动约 6 cm。若已在前抬终点，核对状态后只做回收。

| 命令 | 目的 |
|---|---|
| `./k2.sh status` | 看模式和左肩、左肘角。站姿约 2.98°、5.73°，前抬约 7.85°、8.44° |
| `./k2.sh arm-check` | 从站姿只读检查起点和驱动状态 |
| `./k2.sh arm-out` | 输入 `K2 LEFT OUT`，前抬一次 |
| `./k2.sh arm-return` | 确认前抬到位且现场稳定后输入 `K2 LEFT RETURN`，回收一次 |

每次运动应看到 `SUCCEEDED`、`CONTROL released` 和 `ROS closed`。厂商接口不支持软件取消，异常时按现场急停规程处理。

## 3. 切到 SIMPLE 跑全身 Policy

先回收到初始站姿，确认没有其他写端。**此处用真实反馈做 50 Hz 推理，丢弃动作输出，机器人不会跟随策略运动。** 全身写入和失联回退尚未通过验证。

| 命令 | 目的 |
|---|---|
| `./k2.sh simple` | 输入 `K2 SIMPLE`，切到 SIMPLE，厂商控制器会重新下发保持目标 |
| `./k2.sh policy hold` | 用机载 30,000 步 ONNX 做 11 秒站立影子推理，正常结束显示第 549 帧和 `enabled=false` |
| `./k2.sh policy arm_probe` | 可选，改用左臂参考。也可选 `reach` 或 `turn` |
| `./k2.sh stand` | 确认推理退出、现场允许回零后输入 `K2 STAND`，切回 STAND，**会自动回零** |
| `./k2.sh status` | 确认 STAND。此时仍使能，按现场规程收机 |

[更换 checkpoint、评估与续训](K2-SIMPLE评估与续训.md)
