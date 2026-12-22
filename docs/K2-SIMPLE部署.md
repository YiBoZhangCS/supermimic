# K2 单主站 · SIMPLE 全身实机部署

**当前只能完成前两步。全身策略写端、停机确认和整身回位尚未联调，暂时没有可执行的全身动作命令。** 现场先按[厂商接口与验收清单](K2-SIMPLE联调.md)核对。已在 SIMPLE 且站姿合格时，跳过启动与切换，保持现场值守。

## 1. 启动服务

在开发机执行。确认防跌吊挂、清场、独立急停值守和唯一控制端。已有服务正常运行时跳过冷启动。不要启动 `kepler-humanoid-rl` 或其他主站。

```bash
cd /home/zyb/research/projects/supermimic
ssh kepler 'systemctl is-active ethercat kepler-imu kepler-k2-control-node kepler-control-api kepler-humanoid-rl'
```

按输出顺序，前四项为 active、末项为 inactive 时直接执行 `./k2.sh status`。仅在服务全关、确认没有其他主站时按下表启动。部分启动或状态不明时先核查，不重复使能。

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `ssh -t kepler 'sudo systemctl start ethercat kepler-imu'` | 启动总线和 IMU |
| 2 | `ssh kepler 'ethercat master; ethercat slaves'` | 等待主站 Idle、40 个从站 PREOP 且无故障。已有其他主站时停在这里 |
| 3 | `ssh -t kepler 'sudo systemctl start kepler-k2-control-node'` | **使能并自动回零**，等站姿稳定 |
| 4 | `ssh -t kepler 'sudo systemctl start kepler-control-api'` | 启动 Orin 要用的接口。该服务也会拉起控制节点，勿提前启动 |
| 5 | `./k2.sh status` | 确认前四项 active、腿部 RL inactive、40 OP +、STAND |

## 2. 切换到 SIMPLE

从 STAND 初始站姿执行。切换会由厂商控制器重新下发保持目标。按提示确认 `K2 SIMPLE`。

```bash
./k2.sh simple
./k2.sh status
```

应看到 `SIMPLE`、`40 OP +`、初始站姿检查通过。这里的 SIMPLE 来自底层状态，公开 API 本次同时报 UNKNOWN。**这只确认模式和姿态，不能证明策略已取得控制权。当前停在这里。**

## 3. 启动一条全身策略动作 · 待联调

厂商确认独占写入、过期命令处置和受控停止后，由我们接通 30 轴策略写端。首条选 `bend`。接管、首帧采纳和持续跟踪都需要控制侧反馈。现有 `policy` 不写电机，不能用来执行此步。

## 4. 正常结束并回到初始站姿 · 待联调

参考末帧到达后停止推进轨迹，按厂商确认的交接流程恢复全身初始姿态。核对实际关节角、速度、基座姿态、故障和旧命令已撤销。现有 `home` 仅收左臂，不能在这里用。是否必须退出 SIMPLE 由厂商确认。

## 5. 启动下一条动作 · 待联调

只有收到停稳和可重新接管的确认后，清空上一轮策略历史与待发指令，重新采集起始状态。操作员单独启动 `alternate`。正常情况下不重启服务。

**异常时不得自动回位、重试或续跑。** W、关闭终端和切回 STAND 都不能替代独立急停。按现场应急规程处理。

## 结束本次联调

仅当没有策略写端、已确认处于稳定初始位且允许再次回零时，可执行 `./k2.sh stand`。按提示确认 `K2 STAND` 后会自动回零，仍然使能。再用 `./k2.sh status` 复查，按现场规程收机。
