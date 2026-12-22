# K2 真机部署 · SIMPLE 连续动作与回位

本机使用第 30,000 步 ONNX。**真机动作入口是 `rollout`。** `bend` 已在吊挂、脚下无负载时实测一次。使用 30 轴反馈和 IMU，双腿、双臂共 10 个关节做小幅协调运动，其余轴保持初始目标。当前为位置控制，未验收落地平衡、行走或全身 PD。

仅限可靠吊挂承载、双脚卸载、运动区清空、独立急停有人值守且没有其他控制端。逐条执行。不要同时启动厂商腿部策略或 TCP 主站。

## 1. 检查服务

在开发机进入目录。若输出为 `SIMPLE`、`40 OP +`、初始站姿检查通过，**直接到第 3 步**。若是正常 STAND，到第 2 步。

```bash
cd /home/zyb/research/projects/supermimic
./k2.sh status
```

冷启动仅在服务全关、没有其他主站时进行。服务部分运行或状态未知时先查明原因。

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `ssh -t kepler 'sudo systemctl start ethercat kepler-imu'` | 启动 EtherCAT 和 IMU |
| 2 | `ssh kepler 'ethercat master; ethercat slaves'` | 确认主站 Idle、40 个从站 PREOP 无故障 |
| 3 | `ssh -t kepler 'sudo systemctl start kepler-k2-control-node'` | **使能并自动回零**，等待稳定 |
| 4 | `ssh -t kepler 'sudo systemctl start kepler-control-api'` | 启动驱动状态反馈接口。该服务会联动控制节点 |
| 5 | `./k2.sh status` | 前四项 active、腿部 RL inactive、40 OP +、STAND、初始位通过 |

## 2. 从 STAND 切入 SIMPLE

初始位通过后执行。按提示输入 `K2 SIMPLE`，厂商控制器会重新设置全身保持目标。已经在 SIMPLE 时跳过。

```bash
./k2.sh simple
./k2.sh status
```

## 3. 启动策略，浅屈膝并双臂前摆

```bash
./k2.sh rollout bend
```

若提示 sudo，请在终端输入控制机密码。自动执行无动作计时预检。看到 `CHECK PASSED` 后，再核对吊挂、急停和净空，按提示手输 **`K2 BEND`** 并回车。约 6 秒连续动作，无需逐段确认。要单独检查而不启动运动，可用 `./k2.sh rollout-check bend`。

## 4. 自动回位

正常完成后等到 **`RETURN VERIFIED` 和「已确认 SIMPLE 初始位」**，并由现场人员确认稳定。程序已恢复本轮开始时的目标并检查了末尾 25 拍实测位置。无需执行 `home`、`stand` 或重新启动服务。

## 5. 下一条动作

只有上一步确认成功、现场重新确认允许运动时才能继续。可重复第 3 步，或使用下列交替摆臂动作。该动作仅通过无电机预检，尚未带动力验证。

```bash
./k2.sh rollout alternate
```

按提示输入 **`K2 ALTERNATE`**。每条单独启动，重建策略历史，正常结束后同样核对回位。

## 中断与收机

- 运动中按 W 或其他普通键停止后续下发。**当前目标可能继续执行，按键不是急停。** 遇险使用独立急停。超时、断连、状态异常或中断时不自动回位，不重试，不强切模式。
- 缺少任一回位确认时，不开始下一轮。用 `./k2.sh status` 只读检查，保持现场保护，由控制人员处置。`home` 只用于 STAND 的左臂，不能恢复全身。
- 全部试验结束且处于稳定初始位、没有写端、允许回零时，才运行 `./k2.sh stand`，输入 `K2 STAND`。切回后仍然使能，按现场规程收机。

[执行范围与现场证据](K2-SIMPLE联调.md) · [本次实测角度曲线](../../../runtime/simple-1222/live-simple/bend-measured.png)
