# K2 从重启到 SIMPLE 落地预检

**验收条件为双脚落地承重，绳子防跌。** 目标为 22 轴 PD 加 8 轴位置。**全身 PD 尚未上电机。当前可执行到第 5 步。** 机器在 SIMPLE 仍使能，请保持清场、独立急停值守和单一控制端。

在开发机执行。已经处于 SIMPLE 时直接从第 4 步开始。

```bash
cd /home/zyb/research/projects/supermimic
```

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `./k2.sh boot-check` | 只读检查自启服务。厂商 RL 运行时需显示 STAND、控制未启用 |
| 2 | `./k2.sh prepare` | 只停空闲的厂商 RL。提示时输入控制机 sudo 密码。已退出则跳过 |
| 3 | `./k2.sh status` | 确认 `40 OP +`、STAND、初始站姿通过。现场允许切换时才执行下行 |
| 3a | `./k2.sh simple` | 输入 `K2 SIMPLE`，厂商会重新写入全身保持目标。已在 SIMPLE 跳过 |
| 4 | `./k2.sh ground-check` | 只读确认 SIMPLE 位置保持、关节、IMU 和双膝负载读数 |
| 5 | `./k2.sh pd-check bend` | 控制机运行 22 PD + 8 位置双进程测试。站姿来自落地采样，物理反馈来自板载 MuJoCo |

第 5 步没有电机输出。若 `hold_from` 有值，代表执行中途提前进入保持。若 `late` 大于零、末尾未回位或程序退出码非零，本次测试失败。通过也不代表电机已接管。

动作名可换成 `neutral`、`lift`、`alternate`、`reach_turn`、`open_close`、`shift_press` 或 `wave_arc`。详见[全身 PD 的实现和实测缺口](K2-全身混合控制.md)。

- 普通重启保留 EtherCAT、control_node、IMU 和 API。不要执行替换主站用的整套停服脚本，也不要并行启动 kepler_tcp。自启服务缺失时见[备用流程](K2-SIMPLE联调.md#全部服务已关闭时的备用流程)。
- STAND 是厂商站姿控制。SIMPLE 是供外部策略接管的模式，进入后仍由厂商保持位置。`stand` 会从 SIMPLE 自动回零，`home` 只回收 STAND 的左臂。两者都不能用作运动中止。
- 落地时不要执行旧的 `rollout bend` 或 `rollout alternate`。这两条是卸载位控。全身 PD 中断后需要持续平衡，单纯停发会留下旧目标。W 尚未接入真机全身控制。单独做过的双臂位控也不属于全身 PD 验收。

[落地仿真、停止试验与待验收项](K2-全身混合控制.md) · [历史位控记录](K2-SIMPLE联调.md)
