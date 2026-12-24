import argparse
import os
import time

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np
import torch.nn as nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack

HIGHWAY_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 8,
        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h", "lat_off"],
        "absolute": False,
        "normalize": True,
        "see_behind": True,
    },
    "action": {"type": "DiscreteMetaAction"},
    "duration": 40,
    "simulation_frequency": 15,
    "policy_frequency": 5,
    "vehicles_density": 1,      # 1.5 会生成 50 辆车，几乎必撞
    "lanes_count": 3,
    "high_speed_reward": 0.4,
    "right_lane_reward": 0.0,
    "collision_reward": -1.0,
    "reward_speed_range": [20, 30],
    "normalize_reward": True,     # highway_env 的 lmap，不是 VecNormalize
}


TTC_THRESHOLD = 3.0      # 秒：安全距离的时间项（3 秒不碰撞余量）
MIN_GAP = 18.0           # 米：安全距离的截距（静止也要留的间距）
PERCEPTION = 100.0       # 与 Kinematics 观测的感知半径一致
N_OBS = 8                # 与 observation.vehicles_count 一致
LANE_HALF_WIDTH = 2.0

MODEL_PATH = "highway_ppo_shield"
TRAIN_MODE = True
TOTAL_TIMESTEPS = 100000
N_EVAL_EPISODES = 100
EVAL_RENDER = False


# ────────────────── 传感器等价信息──────────────────
def _perceived(env):
    ego = env.vehicle
    out = []
    for v in env.road.vehicles:
        if v is ego:
            continue
        d = float(np.linalg.norm(v.position - ego.position))
        if d <= PERCEPTION:
            out.append((d, v))
    out.sort(key=lambda x: x[0])
    return [v for _, v in out[:N_OBS]]


def _lane_at(env, lane_index, delta):
    idx = (lane_index[0], lane_index[1], lane_index[2] + delta)
    try:
        return env.road.network.get_lane(idx)
    except Exception:
        return None


def _safe_distance(v_self, v_other):
    """安全距离 = 静止最小间距 + 3 秒 × 接近速度。

    两件事共用这一个公式：
      查前方时 v_self=ego, v_other=前车；
      查后方时 v_self=后车, v_other=ego。
    比 IDM 的 desired_gap(d0+v*T+...) 小得多，不会把 FASTER 长期锁死。
    """
    closing = max(0.0, float(v_self) - float(v_other))
    return MIN_GAP + TTC_THRESHOLD * closing


def _nearest_front(env, lane, cars):
    """该车道前方最近车的 (轴向间距, 速度)；无车返回 (inf, None)。"""
    ego = env.vehicle
    s_ego, _ = lane.local_coordinates(ego.position)
    best_ds, lead_speed = float("inf"), None
    for v in cars:
        s_v, lat_v = lane.local_coordinates(v.position)
        if abs(lat_v) > LANE_HALF_WIDTH:
            continue
        ds = s_v - s_ego
        if 0.0 < ds <= PERCEPTION and ds < best_ds:
            best_ds, lead_speed = ds, float(v.speed)
    return best_ds, lead_speed


def _rear_clear(env, lane, cars):
    """目标车道侧后方：安全距离内是否有车（并排车同样危险）。

    变道横移要持续数帧，ego 会扫过两道之间的区域；目标车道内任何与 ego
    轴向接近的车都会侧碰，哪怕它比 ego 慢。此前只查「更快的后车」，
    实测 3/3 剩余撞车（并排 ds≈0 / 略后方慢车 ds≈-3）全部漏检。
    """
    ego = env.vehicle
    v_ego = float(ego.speed)
    s_ego, _ = lane.local_coordinates(ego.position)
    for v in cars:
        s_v, lat_v = lane.local_coordinates(v.position)
        if abs(lat_v) > LANE_HALF_WIDTH:
            continue
        ds = s_ego - s_v                 # 该车在我后方多远（0 = 并排）
        if 0.0 <= ds <= PERCEPTION and ds < _safe_distance(float(v.speed), v_ego):
            return False
    return True


def _is_changing_lane(env, ego) -> bool:
    target = getattr(ego, "target_lane_index", None)
    if target is not None and target != ego.lane_index:
        return True
    try:
        cur = env.road.network.get_lane(ego.lane_index)
        _, lat = cur.local_coordinates(ego.position)
        return abs(lat) > 0.5
    except Exception:
        return False

def highway_action_mask(env) -> np.ndarray:
    try:
        core = env.unwrapped
        phys = set(int(a) for a in core.get_available_actions())   # 底座：路网/速度档
    except Exception:
        m = np.zeros(5, dtype=bool)
        m[1] = True
        return m

    mask = np.zeros(5, dtype=bool)
    for a in phys:
        mask[a] = True
    mask[1] = True                    # 不变量：IDLE 永远合法（shield 不逼变道）

    try:
        cars = _perceived(core)
        ego = core.vehicle
        v_ego = float(ego.speed)
        cur = core.road.network.get_lane(ego.lane_index)

        # ── 第一件事：与前车保持安全距离 ──
        ds_c, v_c = _nearest_front(core, cur, cars)
        if ds_c < _safe_distance(v_ego, v_c if v_c is not None else v_ego):
            mask[3] = False           
            if 4 in phys:             
                mask[1] = False      

        # ── 第二件事：变道时考虑变道安全 ──
        if _is_changing_lane(core, ego):
            mask[0] = mask[2] = False        # 变道中禁二次变道
        else:
            for delta, act in ((-1, 0), (1, 2)):
                lane = _lane_at(core, ego.lane_index, delta)
                if lane is None:
                    mask[act] = False
                    continue
                ds, v_lead = _nearest_front(core, lane, cars)
                if ds < _safe_distance(v_ego, v_lead if v_lead is not None else v_ego):
                    mask[act] = False        # 目标车道前方空间不足
                elif not _rear_clear(core, lane, cars):
                    mask[act] = False        # 目标车道后方有快车逼近
    except Exception:
        for a in phys:
            mask[a] = True
        mask[1] = True

    if not mask.any():
        mask[1] = True
    return mask


class SafetyInfoWrapper(gym.Wrapper):
    """reward 原样透传（撞车额外 -1.5 抵消 lmap 下界）。安全全部由 mask 承担。"""
    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        core = self.env.unwrapped
        info["speed"] = float(core.vehicle.speed)
        info["changing"] = _is_changing_lane(core, core.vehicle)
        if terminated:
            return obs, float(base_reward) - 1.5, terminated, truncated, info
        return obs, float(base_reward), terminated, truncated, info


class MaskableVecFrameStack(VecFrameStack):
    """让 VecEnv 也有 .action_masks()；内部仍走官方 env_method 通道。"""
    def action_masks(self) -> np.ndarray:
        return get_action_masks(self)


def make_env(render_mode=None):
    """必须模块级；缩进进类内会让 make_vec_env 报 NameError。"""
    env = gym.make("highway-v0", config=HIGHWAY_CONFIG, render_mode=render_mode)
    env = ActionMasker(env, highway_action_mask)
    env = SafetyInfoWrapper(env)
    return env



def build_model(vec_env):
    return MaskablePPO(
        "MlpPolicy", vec_env,
        learning_rate=3e-4, n_steps=2048, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        verbose=1,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=nn.ReLU),
    )


def train_model(model_path=MODEL_PATH, total_timesteps=TOTAL_TIMESTEPS, resume=False):
    train_env = make_vec_env(make_env, n_envs=1, env_kwargs={"render_mode": None})
    train_env = MaskableVecFrameStack(train_env, n_stack=6)
    if resume and os.path.exists(f"{model_path}.zip"):
        model = MaskablePPO.load(model_path, env=train_env, device="cpu")
        model.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)
    else:
        model = build_model(train_env)
        model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    train_env.close()


def evaluate_model(model_path=MODEL_PATH, n_episodes=N_EVAL_EPISODES, render=EVAL_RENDER):
    eval_env = make_vec_env(make_env, n_envs=1,
                            env_kwargs={"render_mode": "human" if render else None})
    eval_env = MaskableVecFrameStack(eval_env, n_stack=6)
    model = MaskablePPO.load(model_path, env=eval_env)

    acts = np.zeros(5, dtype=int)
    speeds, crashes, truncs, ep_lens = [], 0, 0, []
    for episode in range(n_episodes):
        obs = eval_env.reset()
        done = False
        ep_len = 0
        while not done:
            masks = eval_env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            acts[int(action[0])] += 1
            obs, _, dones, infos = eval_env.step(action)
            speeds.append(infos[0].get("speed", 0.0))
            ep_len += 1
            done = dones[0]
            if render:
                try:
                    eval_env.env_method("render")
                except Exception:
                    pass
                time.sleep(0.03)
        ep_lens.append(ep_len)
        crashed = bool(infos[0].get("crashed", False))
        crashes += int(crashed)
        truncs += int(bool(dones[0]) and not crashed)
        if episode < 10:
            print(f"Episode {episode+1:3d} | len={ep_len:3d} | crashed={crashed} "
                  f"| v_end={infos[0].get('speed', 0):.1f}")
    n = max(1, n_episodes)
    total = max(1, int(acts.sum()))
    print("\n===== eval =====")
    print(f"collision_rate : {crashes/n:.3f}")
    print(f"truncate_rate  : {truncs/n:.3f}")
    print(f"mean_speed     : {np.mean(speeds):.2f} m/s")
    print(f"mean_ep_len    : {np.mean(ep_lens):.1f}")
    print(f"动作占比       : IDLE={acts[1]/total:.3f} LANE_L={acts[0]/total:.3f} "
          f"LANE_R={acts[2]/total:.3f} FASTER={acts[3]/total:.3f} "
          f"SLOWER={acts[4]/total:.3f}")
    eval_env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MaskablePPO highway: shield mask")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--render", action="store_true", default=EVAL_RENDER)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-episodes", type=int, default=N_EVAL_EPISODES)
    p.add_argument("--total-timesteps", type=int, default=TOTAL_TIMESTEPS)
    a = p.parse_args()
    if (TRAIN_MODE or a.resume) and not a.eval_only:
        print("=== Training ===")
        train_model(MODEL_PATH, a.total_timesteps, resume=a.resume)
    print("=== Evaluation ===")
    evaluate_model(MODEL_PATH, a.n_episodes, render=a.render)
