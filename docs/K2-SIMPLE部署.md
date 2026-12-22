# K2 SIMPLE 部署 | 2026-12-22

**预计 17:15 停止更新，GPU 6 硬截止 17:16:09，均为北京时间。** [训练与评估看板](http://127.0.0.1:17872/) · [部署入口](../k2/simple/deploy.py) · [训练与数据说明](K2架构.md)

本次 Run 是 `k2-simple-1222-g6`。在开发机只需选一个 `CKPT`，命令就会核对版本、准备 ONNX 和参考动作、传到 x86 控制机，在机载 CPU 上运行 Policy，并按机载 SDK 编解码检查。默认只用录制的仿真反馈，**不申请控制权，不写电机，不切换模式**。带动力演示仍需控制组完成下文的交接验证。

## 1. 从开发机部署

在能用 SSH 别名 `server-zhe`、`kepler` 的这台开发机上执行。无需在 Orin 配 Python、手动复制模型或修改配置文件。

```bash
cd /home/zyb/research/projects/supermimic
CKPT=auto python3 -B -m k2.simple.deploy
```

- `auto` 读取本轮 `selection.json`，通常在 GPU 退出后还需几分钟。选模完成后才有这个文件，录像与 337 条测试可继续在 CPU 上运行。未选出时明确退出，不自动取最后一步。
- 手动选择只改上行中的 `auto`，如 `CKPT=5000`。也接受 `actor-005000.pt` 或 `resume-005000.pt` 作为步号，部署实际用同一步 Actor。必须已有完整恢复包、观测快照、选模集和 52 轴平台报告。训练中的日志末步通常还未保存。
- 对应文件夹是 `kepler:~/zyb/simple-1222/step-<六位步号>-<ONNX哈希前10位>/`。二次执行会核对文件并重测。保留旧版本，程序不改当前控制服务。仅操作本机授权目录及本轮服务器 Run。
- 成功时显示步号、模型哈希、`Kepler offline bundle`、`Logs`。核对 `enabled=false`、四段合计 2,200 拍、`fault_injection=5`。检查 `over_20ms`、`late` 和最大时延，任何超时都要留证排查。部署命令退出 0 只表示软件和离线核验运行完毕。
- 此命令使用服务器上的固定训练源码 `c33c474`、评估 `a48ec79`、打包 `51c1531`；后续若另开 Run、换 SDK 或改变张量契约，应重新核对入口。机上环境为 `/home/kepler/miniconda3/envs/supersonic/bin/python`，没有更改安装包。

## 2. 实机只读影子推理

仅供现场人员在控制组确认**已有厂商 SIMPLE 全身状态、IMU 在刷新、控制权唯一**后执行。脚本先走第 1 节相同的版本核验，再只读映射已有反馈和 IMU，输出的控制包直接丢弃。检测到团队 TCP 主站或缺少厂商 control_node 会退出。进程检查不能证明当前状态为 SIMPLE。不要在现有 VLA 控制服务运行时尝试切换。

```bash
cd /home/zyb/research/projects/supermimic
CKPT=auto python3 -B -m k2.simple.deploy --shadow hold
```

| 参数 | 参考轨迹 | 观察重点 |
|---|---|---|
| `hold` | 厂商站姿保持 | 首拍差值、IMU 方向、脚下稳定性 |
| `arm_probe` | 左臂微抬、停留、回收 | 左右映射、肩肘方向 |
| `reach` | 双臂抬起、停留、回收 | 两臂跟踪及身体补偿 |
| `turn` | 双臂配合小角度转腰 | 腰 yaw/roll 顺序及躯干偏差 |

每段 11 秒，起止均有站立保持。只读影子模式下机器人不会由这个程序带动。日志中的上一拍是影子提议，时钟是读端时间，不能证明驱动采纳或生产者数据新鲜度。未验证实机只读时不要将其计作通过。

## 3. 带动力前仍需确认

- 机上 SIMPLE 可用的依据为厂商反馈和现装代码。本次选用单主站，未采用 MIT。候选为腿 12、腰 2、双肩 6 和双肘 pitch 2 共 22 轴关节 PD。头 2、腕 4 和未获增益的肘 yaw 2 共 8 轴用位置目标。位置伺服的仿真响应只是假设，需实测核对。不要把位置轴的仿真增益写成 PD。
- `online.Controller.step` 接收 568 字节反馈、36 字节 IMU、时间戳和上一拍已施加的动作，计算一个 708 字节候选包。模型 50 Hz，原生全身反馈、策略 Body30 顺序不同，按名称重排。头部角度由度转弧度，头速由相邻观测估计。暂假设 IMU 的三维姿态为 RPY、角速度为机身系 rad/s，首帧对齐航向。机上姿态与观测来源需先核实。
- 操作前核对独立急停、现场保护、旧写端撤权、接管时初始目标和退出后的支撑。SIMPLE 包没有源序号及有效期，应用端丢弃一帧或退出不保证底层会停止执行旧目标。需验证控制侧超时接管、连续目标与失联回退。从 `STAND` 到 PD 的过渡仅有仿真诊断。不得依据预览包直接使能。
- 当前产物包含机载推理、反馈解包、指令构造与只读影子程序，**没有接通真实电机写端**。单改 `CKPT` 能完成机载运行，无法保证机器人实际模仿动作。不要将此模型直接覆盖到原来的 705 → 12 站走服务。

## 4. 检查训练结束与续训

在 server-zhe 上核对。训练截止前约 90 秒预留写盘时间，CPU 选模、最终测试和渲染有各自的退出记录。

```bash
cd ~/research/runtime/supermimic-c33c474
source k2/env.sh
id=k2-simple-1222-g6
run="$SS/runs/$id"
tail -1 "$run/metrics.jsonl"
ls -lh "$run"/resume-*.pt
for f in "$SS/logs/$id".{final,eval-exit,finish-exit}; do
  if test -f "$f"; then echo "$f $(cat "$f")"; else echo "$f 尚未退出"; fi
done
test ! -f "$run/selection.json" || "$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["best"])' "$run/selection.json"
```

如本机隧道已断开，开发机可重新打开 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:17872:127.0.0.1:17872 server-zhe`。与训练和推理进程相互独立。

**仅在另获 GPU 6 时段后**，从原训练目录继续到新的 Run。示例 `CKPT=5000`，需要对应的 `resume-005000.pt` 和 `obs-005000.pt`。也可在选模完成后将 CKPT 设为选中的实际步数。原 Run 必须保留，避免破坏其完整状态的硬链接。

```bash
cd ~/research/runtime/supermimic-c33c474
source k2/env.sh
nvidia-smi -i 6
df -h "$SS"
export GPU_UUID=$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)
export PITCH="$SS/simple-head-1222"
export RUN_ID=k2-simple-cont-$(date +%Y%m%d-%H%M%S)
export DEADLINE=$(($(date +%s)+3600))
CKPT=5000
tmux new-session -d -s "$RUN_ID" -c "$PWD" "export GPU_UUID=$GPU_UUID PITCH=$PITCH RUN_ID=$RUN_ID DEADLINE=$DEADLINE; exec bash k2/simple/run.sh k2-simple-1222-g6 $CKPT >$SS/logs/$RUN_ID.shell 2>&1"
```

上例的新时长为 1 h，按当次授权调整。训练程序要求单次最多 3 h。核查新目录 `continued-from.json`、`resume-check-*.json` 的 refreshed 和 `parameter-delta-*.json`。恢复内容包括世界模型、Actor、Critic、三路优化器、回放池、采样器、仿真状态、历史、随机状态和调度步数。新 Run 不自动继承旧 Run 的选模或部署任务。
