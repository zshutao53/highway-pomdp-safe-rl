# Partially Observable Markov Decision Processes for Autonomous Driving

本项目基于 [Farama-Foundation/HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) 仿真环境，针对自动驾驶中的部分可观测决策（POMDP）问题，实现了一套 **FrameStack 时序堆叠 + 决策级安全盾（Safety Shield / Action Masking）+ MaskablePPO** 的强化学习框架，与项目技术报告 [`docs/technical_report.pdf`](docs/technical_report.pdf) 保持完全一致。

> **环境补丁说明**：构建 Docker 或本地运行前，请先克隆上游 `HighwayEnv` 并应用本仓库附带的 2 行自定义环境补丁：
> `git clone https://github.com/Farama-Foundation/HighwayEnv.git && git -C HighwayEnv apply ../patches/highway_env_custom.patch`

---

## 核心方法（与 Report 保持一致）

### 1. POMDP 建模与 6 帧时序堆叠（FrameStack）
在部分可观测环境下，智能体无法直接获取全局真实状态（如周边车辆的隐藏意图与加减速趋势）。本项目采用以下观测设计来近似恢复马尔可夫性：
- **运动学观测 (`Kinematics`)**：感知周围最近的 **8 辆车**（含自车，感知半径 `100 m`，开启 `see_behind=True` 支持后视镜感知），每辆车提取 8 维归一化相对特征：`["presence", "x", "y", "vx", "vy", "cos_h", "sin_h", "lat_off"]`；
- **6 帧堆叠 (`MaskableVecFrameStack`, `n_stack=6`)**：将最近 6 个决策步（`1.2 s`）的观测拼接为复合状态，隐式编码周边车辆的相对速度与航向变化趋势。

### 2. 决策级安全盾（Safety Shield / Action Masking）
通过 `sb3_contrib.common.wrappers.ActionMasker` 与 `highway_action_mask` 在决策前过滤物理不可行或高风险动作，使 `MaskablePPO` 始终在安全动作子空间内探索与学习：
- **安全车距公式**：
  $$d_{\text{safe}}(v_{\text{self}}, v_{\text{other}}) = d_{\min} + \text{TTC}_{\text{thresh}} \cdot \max(0, v_{\text{self}} - v_{\text{other}})$$
  其中静止最小安全间距 $d_{\min} = 18.0\text{ m}$，安全时间余量 $\text{TTC}_{\text{thresh}} = 3.0\text{ s}$。
- **纵向防追尾掩码**：基于车道局部坐标（`lane.local_coordinates`）检测本车道最近前车；若间距小于安全距离，屏蔽加速动作 `FASTER (3)`，并在可减速时屏蔽 `IDLE (1)` 以促使安全减速。
- **横向变道安全掩码**：
  - 变道过渡过程中禁止二次变道（屏蔽 `LANE_LEFT (0)` 与 `LANE_RIGHT (2)`）；
  - 准备变道前同时检查目标车道前方最近车与侧后方（含并排车辆）间距，仅在前后均满足安全距离时才放行变道。

### 3. 奖励函数设计 (`SafetyInfoWrapper`)
保留 `highway-v0` 原生速度激励与碰撞惩罚结构，并在包装器中补充终止碰撞惩罚以抵消 `normalize_reward=True`（`lmap`）的零下界：
- 速度激励权重 $w_s = 0.4$（速度区间 $[20, 30]\text{ m/s}$），右侧车道权重 `0.0`；
- 环境基础碰撞奖励 $c_{\text{env}} = -1.0$（经 `lmap` 归一化后下界为 `0.0`），撞车终止时由 `SafetyInfoWrapper` 额外施加 $c_{\text{wrap}} = -1.5$ 惩罚。

---

## 实验配置与超参数

| 配置项 | 参数值 | 说明 |
| :--- | :--- | :--- |
| **仿真环境** | `highway-v0` | 3 车道，车流密度 `vehicles_density = 1` |
| **频率与回合长度** | 仿真 `15 Hz` / 决策 `5 Hz` / `duration = 40 s` | 每决策步 `0.2 s`，满局上限 `200` 步 |
| **离散动作空间** | `DiscreteMetaAction` (5 动作) | `0: LANE_LEFT`, `1: IDLE`, `2: LANE_RIGHT`, `3: FASTER`, `4: SLOWER` |
| **算法与策略网络** | `MaskablePPO` (`MlpPolicy`) | `pi=[256, 256]`, `vf=[256, 256]`, 激活函数 `ReLU` |
| **核心超参数** | `lr=3e-4`, `n_steps=2048`, `batch_size=128`, `n_epochs=10` | `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01` |
| **训练步数与评估** | `total_timesteps = 100,000` / `n_episodes = 100` | 输出碰撞率、完赛率、平均车速、平均存活步数及动作分布 |
| **对比基线** | `QRDQN` / `Risk-Shaped QRDQN` | 见项目报告 `workspace/report.pages` 第 3.2 节对比实验 |

---

## 项目结构

```text
.
├── HighwayEnv/                 # HighwayEnv 仿真环境源码（可编辑模式安装）
├── workspace/                  # 实验工作区（挂载至容器 /app/workspace）
│   ├── PPO.py                  # 最终算法主脚本（MaskablePPO + 6帧堆叠 + Safety Shield）
│   ├── record_demo.py          # 演示视频录制脚本（加载 PPO.py，叠加实时 HUD 仪表盘）
│   ├── report.pages            # 小组项目最终报告
│   ├── videos/                 # 录制生成的 .mp4 演示视频目录
│   ├── risk_reward.py          # 早期对比/探索版本脚本（保留供参考）
│   └── highway_qrdqn_tensorboard/ # 历史实验 TensorBoard 日志
├── Dockerfile                  # 容器镜像构建文件（Python 3.11, PyTorch, SB3, sb3-contrib, Xvfb）
├── docker-compose.yml          # Docker 服务编排配置（CLI 运行 & JupyterLab）
├── entrypoint.sh               # 容器启动脚本（自动启动 Xvfb 虚拟屏幕）
└── requirements.txt            # Python 依赖清单
```

---

## 运行指南

所有命令均在项目根目录下执行（通过 Docker 容器保证跨平台一致运行）。

### 1. 训练并评估最终模型 (`PPO.py`)
默认训练 `100,000` 步，保存权重至 `workspace/highway_ppo_shield.zip`，随后自动执行 `100` 局定量评估（输出 `collision_rate`、`truncate_rate`、`mean_speed`、`mean_ep_len` 与 5 类动作占比）：
```bash
docker compose run --rm racing-ai python PPO.py
```

常用命令行参数：
```bash
# 仅加载已训练模型进行评估（跳过训练）
docker compose run --rm racing-ai python PPO.py --eval-only

# 仅评估并自定义回合数（例如评估 50 局）
docker compose run --rm racing-ai python PPO.py --eval-only --n-episodes 50

# 从已有权重断点续训
docker compose run --rm racing-ai python PPO.py --resume --total-timesteps 100000
```

### 2. 录制带实时 HUD 仪表盘的演示视频 (`record_demo.py`)
加载 `workspace/highway_ppo_shield.zip`，在顶部叠加实时状态栏（当前步数、实时/平均车速、变道状态、当前动作、Safety Shield 放行掩码与累计奖励），视频输出至 `workspace/videos/`：
```bash
docker compose run --rm racing-ai python record_demo.py
```

可选参数：
```bash
# 指定录制局数与帧率（默认录制 5 局，10 fps 即 2 倍速）
docker compose run --rm racing-ai python record_demo.py --episodes 5 --fps 10
```
