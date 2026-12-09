# r1pro-data-convert

星海图 R1 Pro（2026，SDK v2.5）数采数据工具：**mcap 质量分析** + **转 LeRobot 数据集**（v3.0 / v2.1），
转换字段和顺序由 YAML 配置驱动。

只读本地 mcap，不需要连接机器人、不需要 ROS 环境。

| 文件 | 作用 |
|---|---|
| `analyze_mcap.py` | 话题频率、间隔抖动、画质、时间对齐、跟踪误差 → JSON 报告 |
| `mcap_to_lerobot.py` | 按固定 fps 重建时间轴 → `raw` / **LeRobot v3.0** |
| `mcap_to_lerobot_v21.py` | 同一套时间对齐和配置 → LeRobot v2.1（需独立环境） |
| `conversion_config.py` | 读取/校验布局配置（`--config`） |
| `configs/g05.yaml` | 默认配置：官方 OpenGalaxea G0.5 R1 Pro 布局（16 维 + 3 路相机） |
| `configs/full.yaml` | 完整配置：双臂 + 夹爪 + 腿部 + 全部 4 路相机（20 维） |

## 快速开始

```bash
# 安装
pip install -r requirements.txt

# 1) 质量分析（只读，输出 JSON）
python analyze_mcap.py --bag ~/data/r1pro/episodes --out logs/analysis.json

# 2) 官方 G0.5 布局：16 维 + head_rgb/left_wrist_rgb/right_wrist_rgb
python mcap_to_lerobot.py --config configs/g05.yaml \
    --bag ~/data/r1pro/episodes --out ~/data/r1pro_g05 \
    --format v3.0 --repo-id local/r1pro_g05 --fps 15 \
    --task "pick and place" --image-max-width 640

# 3) 完整布局：双臂 + 夹爪 + 腿部 + 4 路相机（20 维）
python mcap_to_lerobot.py --config configs/full.yaml \
    --bag ~/data/r1pro/episodes --out ~/data/r1pro_full \
    --format v3.0 --repo-id local/r1pro_full --fps 15 \
    --task "pick and place" --image-max-width 640

# 4) raw：npy + jpg，不依赖 lerobot，适合先检查
python mcap_to_lerobot.py --config configs/g05.yaml \
    --bag ~/data/r1pro/episodes --out out/r1pro_ep1 \
    --format raw --fps 15
```

`--bag` 可以传包含 `.mcap` 的目录（自动 `rglob`），也可以直接传 `.mcap` 文件；
重复传多个 `--bag` 就是多 episode。

## 转换配置

`--config` 指定一个 YAML，决定：

- **state/action 包含哪些关节、按什么顺序**（`state` / `action`）；
- **每路相机的源和输出名**（`cameras`）；
- fps 和 `robot_type` 的默认值。

### `configs/g05.yaml`（默认，对齐官方训练）

```yaml
fps: 15
robot_type: galaxea_r1pro

state:
  - source: arm_left
  - source: gripper_left
  - source: arm_right
  - source: gripper_right

cameras:
  - source: head_left
    name: head_rgb
  - source: wrist_left
    name: left_wrist_rgb
  - source: wrist_right
    name: right_wrist_rgb
```

输出 16 维 `observation.state` / `action`：

```text
left_arm_joint1..7.pos, left_gripper.pos,
right_arm_joint1..7.pos, right_gripper.pos
```

以及 3 路相机 `observation.images.{head_rgb,left_wrist_rgb,right_wrist_rgb}`，
可直接配合 `--policy.path=lerobot/g05_base --policy.embodiment=galaxea_r1pro`。

### `configs/full.yaml`（完整数据）

```yaml
fps: 15
robot_type: galaxea_r1pro

state:
  - source: arm_left
  - source: gripper_left
  - source: arm_right
  - source: gripper_right
  - source: legs

action:
  - source: arm_left
  - source: gripper_left
  - source: arm_right
  - source: gripper_right
  - source: legs

cameras:
  - source: wrist_left
  - source: wrist_right
  - source: head_left
  - source: head_right
```

输出 20 维（双臂 7+夹爪、腿部 4）和全部 4 路相机。

### 支持的 `source`

| source | 维度 | 默认字段名 | 说明 |
|---|---|---|---|
| `arm_left` | 7 | `left_arm_joint1..7.pos` | `/hdas/feedback_arm_left` |
| `arm_right` | 7 | `right_arm_joint1..7.pos` | `/hdas/feedback_arm_right` |
| `gripper_left` | 1 | `left_gripper.pos` | `/hdas/feedback_gripper_left` |
| `gripper_right` | 1 | `right_gripper.pos` | `/hdas/feedback_gripper_right` |
| `torso` | 4 | `torso_joint1..4.pos` | `/hdas/feedback_torso` |
| `legs` | 4 | `leg_joint1..4.pos` | 同一个 `feedback_torso` 的 0-3 号关节 |

`action` 使用对应的 `/motion_target/...` 话题；**省略 `action` 时与 `state` 完全一致**。

相机 `source` 可选：`wrist_left`、`wrist_right`、`head_left`、`head_right`。
`name` 会拼成 `observation.images.<name>`，只能包含字母/数字/下划线。

### 自定义内容与顺序

每个分组支持：

- `indices`：选取/重排关节下标；
- `names`：显式指定输出字段名（长度必须和 `indices` 一致）。

例如只保留右臂 3 个关节、倒序，再拼左夹爪，并把头部相机命名为 `top_rgb`：

```yaml
state:
  - source: arm_right
    indices: [6, 5, 4]
  - source: gripper_left
  - source: legs
    indices: [3, 2]

cameras:
  - source: head_left
    name: top_rgb
  - source: wrist_right
```

注意：

- `state` 和 `cameras` 必填；`fps` 不写默认 15；
- 同一向量内字段名不能重复，相机输出名不能重复；
- 配置写错（未知 source、下标越界、顶层键拼错）会直接报错并指出位置。

### 旧参数（显式传入时）

不传 `--config`、也不传下面这些旧参数时，**默认使用 `configs/g05.yaml`**。
显式传入旧参数时走旧逻辑，用于兼容：

| 参数 | 等价配置 |
|---|---|
| `--images all` | 4 路相机 |
| `--images both` | 双腕相机 |
| `--no-torso` | 16 维，4 路相机 |
| `--g05` | `configs/g05.yaml`（16 维 + 官方相机名） |

`--g05` 与 `--config` 不能同时使用。

## 读取的话题

| 用途 | 话题 |
|---|---|
| 状态-臂 | `/hdas/feedback_arm_left`、`/hdas/feedback_arm_right` |
| 状态-夹爪 | `/hdas/feedback_gripper_left`、`/hdas/feedback_gripper_right` |
| 状态-躯干/腿部 | `/hdas/feedback_torso`（腿部是 position[0:4]） |
| 动作-臂 | `/motion_target/target_joint_state_arm_left`、`..._right` |
| 动作-夹爪 | `/motion_target/target_position_gripper_left`、`..._right` |
| 动作-躯干/腿部 | `/motion_target/target_joint_state_torso` |
| 腕部相机 | `/hdas/camera_wrist_{left,right}/color/image_raw/compressed`（JPEG 30 Hz） |
| 头部相机 | `/hdas/camera_head/{left,right}_raw/image_raw_color/compressed`（h264 30 Hz） |

只读取配置实际用到的流；头部 h264 需要 `av`，脚本会逐包解码成帧。

## 安装

一个环境就够：`requirements.txt` 包含核心依赖（mcap / numpy / cv2 / av / PyYAML）和
`lerobot[dataset]`，装完就能跑分析、`raw` 和 v3.0。

```bash
pip install -r requirements.txt
```

推荐 `uv`（比 pip 快很多）：

```bash
pip install uv -i https://pypi.tuna.tsinghua.edu.cn/simple
uv venv venv_lr060 --python 3.12
uv pip install --python venv_lr060/bin/python -r requirements.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

验证：

```bash
python -c "import lerobot, datasets, av, cv2, mcap, yaml; print(lerobot.__version__, datasets.__version__)"
```

`lerobot` 应是 0.6 / 0.7。`lerobot[dataset]` 的 extra 不能省：0.7 起 `datasets`
是可选依赖，只装 `lerobot` 会在 `from lerobot.datasets...` 报错。

### 需要 v2.1 时：另开一个环境

v2.1 的 parquet 元数据必须由 `datasets<=3.6` 写出，和 v3.0 用的 `datasets 4/5`
冲突，只能单独建环境：

```bash
conda create -n lerobot_v21 python=3.11 -y
conda activate lerobot_v21
pip install -r requirements-v21.txt
```

## 时间对齐

源数据频率不统一（状态 200 Hz、夹爪指令 30 Hz、图像 30 Hz），不能“一条消息一帧”，
脚本按固定 fps 重建时间轴：

1. 统一用消息 `header.stamp`（机器人时钟），不用 bag 的 `log_time`；
2. 栅格 `t_k = start + k / fps`，`start = max(各必需流首帧)`，`end = min(各必需流末帧)`；
3. 状态用**线性插值**，插值区间超过 `--max-state-gap-ms` 丢帧；
4. 动作（臂/躯干/夹爪）用**零阶保持**，超过 `--max-target-age-ms` 丢帧；
5. 图像取**最近邻**，偏差超过 `--max-image-age-ms` 丢帧；
6. 丢帧按 `state/action/image` 分类计数，写进 `conversion_report.json`。

## 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--config` | 无 | 布局配置，如 `configs/g05.yaml` / `configs/full.yaml` |
| `--format` | `v3.0` | `raw` / `v3.0`（v2.1 用 `mcap_to_lerobot_v21.py`，没有这个参数） |
| `--fps` | 配置或 15 | 栅格帧率；必须和训练/推理一致 |
| `--image-max-width` | `0` | 保存前按宽等比缩放；**推荐 640** |
| `--no-videos` | — | 改为逐帧 image（默认写 mp4） |
| `--video-codec` | `h264` | 仅 v3.0：`h264` / `hevc` / `libsvtav1` |
| `--video-files-size-mb` | `0` | 仅 v3.0：单文件上限，`0` 用 LeRobot 默认 200MB，`1` 强制每 episode 一个文件 |
| `--max-image-age-ms` | `50` | 图像最近邻最大偏差 |
| `--max-state-gap-ms` | `50` | 状态插值最大间隔 |
| `--max-target-age-ms` | `100` | 动作零阶保持最大陈旧度 |
| `--limit-frames` | `0` | 只转前 N 帧，调试用 |

查看完整参数：

```bash
python mcap_to_lerobot.py --help
python mcap_to_lerobot_v21.py --help
```

## 输出结构

**raw**（`--format raw`）：

```
<out>/<episode>/
├─ state.npy            # (T,D) float32，D 由配置决定
├─ action.npy           # (T,D) float32
├─ timestamps_ns.npy    # (T,) int64
├─ images/<camera_name>/000000.jpg ...
└─ meta.json            # fps、字段名、丢帧统计、图像偏差
```

**v2.1**（`mcap_to_lerobot_v21.py` 产出）：
`data/chunk-000/episode_XXXXXX.parquet` + `meta/{info.json,episodes.jsonl,tasks.jsonl,episodes_stats.jsonl}`
+ `videos/chunk-000/observation.images.<name>/episode_XXXXXX.mp4`（每 episode 每相机一个 mp4）。

**v3.0**：
`data/chunk-000/file-XXXX.parquet` + `meta/episodes/*.parquet`
+ `videos/observation.images.<name>/chunk-000/file-XXXX.mp4`。
v3 按单文件 200MB 打包，头部相机经常被拆成多个 file，这是正常行为。

`conversion_report.json` 记录每个 episode 的源 mcap、有效帧数、栅格帧数、
state/action/image 丢帧数、时长、图像时间偏差，以及本次使用的配置路径和相机映射。

## 分辨率

存储用 640 宽即可（腕 640×360、头 640×512），训练时再 resize 到 224/256：

- 主流 VLA/策略模型输入普遍 224×224，原始分辨率大部分像素不会进网络；
- 640 保留了裁剪/增强余量，体积约为原始分辨率的 1/4；
- 头部源码率仅约 2 Mbps，分辨率再高也不增加有效信息。

## 已知限制

1. **头部 h264 起点不可解**：SPS/PPS 每约 10 帧才出现，录制前几帧没有参数集，脚本会跳过。
2. **没有深度**：SDK 默认 `enable_depth=false`，转换只处理 RGB。
3. **v2.1 必须用 datasets<=3.6 环境**，脚本也是单独的 `mcap_to_lerobot_v21.py`。
4. **v3.0 视频默认 h264**：LeRobot 0.6.x 默认是 AV1，部分播放器/训练工具不兼容。
5. 转换只做时间对齐和格式转换，**不判断数据语义质量**——先用 `analyze_mcap.py` 看 `flags`。
6. **`TorchCodec could not load the FFmpeg libraries` 是警告不是错误**：lerobot 会回退 pyav，
   前提是 `requirements.txt` 里的 `av` 已装。

## 目录

```
r1pro-data-convert/
├─ analyze_mcap.py
├─ mcap_to_lerobot.py            # raw / v3.0
├─ mcap_to_lerobot_v21.py        # v2.1（需单独环境）
├─ conversion_config.py          # 配置解析与校验
├─ configs/
│  ├─ g05.yaml                   # 官方 G0.5 布局（默认）
│  └─ full.yaml                  # 完整布局（含腿部 + 4 路相机）
├─ requirements.txt              # 核心 + lerobot[dataset]，v3.0 用
├─ requirements-v21.txt          # 核心 + datasets 3.6 + lerobot 0.3.3，v2.1 用
└─ .gitignore
```
