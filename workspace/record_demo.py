"""
Demo Video Recorder with Real-Time HUD Overlay for MaskablePPO + FrameStack + Safety Shield.

Loads the trained model from `PPO.py` (`highway_ppo_shield.zip`), runs evaluation episodes
in `highway-v0` with the exact same 6-frame `MaskableVecFrameStack` and `highway_action_mask`
safety shield, overlays a real-time telemetry HUD banner on each RGB frame, and saves `.mp4`
videos under `workspace/videos/`.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import gymnasium as gym
import highway_env  # noqa: F401
import imageio.v2 as imageio
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from PPO import (  # noqa: E402
    HIGHWAY_CONFIG,
    MODEL_PATH as DEFAULT_MODEL_NAME,
    MaskableVecFrameStack,
    SafetyInfoWrapper,
    highway_action_mask,
)

# ==========================================
# Recording Configuration
# ==========================================
MODEL_PATH = os.path.join(SCRIPT_DIR, DEFAULT_MODEL_NAME)
VIDEO_DIR = os.path.join(SCRIPT_DIR, "videos")
N_STACK = 6
DEFAULT_EPISODES = 5
VIDEO_FPS = 10  # policy_frequency=5 Hz -> 10 fps plays at 2x real-time speed

ACTION_NAMES: dict[int, str] = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}

ACTION_SHORT: dict[int, str] = {
    0: "L",
    1: "I",
    2: "R",
    3: "F",
    4: "S",
}

RECORD_ENV_CONFIG: dict[str, Any] = {
    **HIGHWAY_CONFIG,
    "offscreen_rendering": True,
    "screen_width": 900,
    "screen_height": 260,
    "scaling": 5.2,
    "centering_position": [0.32, 0.50],
}


def make_record_env():
    """Build an offscreen-rendering highway-v0 env matching PPO.py's wrappers."""
    env = gym.make("highway-v0", config=RECORD_ENV_CONFIG, render_mode="rgb_array")
    env = ActionMasker(env, highway_action_mask)
    env = SafetyInfoWrapper(env)
    return env


def render_hud_overlay(
    frame: np.ndarray,
    episode_idx: int,
    step_idx: int,
    action_idx: int,
    action_mask: np.ndarray,
    speed: float,
    mean_speed: float,
    changing_lane: bool,
    cum_reward: float,
) -> np.ndarray:
    """
    Draw a semi-transparent telemetry HUD bar at the top of the RGB frame showing
    real-time speed, selected action, safety-shield valid mask, lane-change state,
    and cumulative reward.
    """
    if not HAS_CV2 or frame is None:
        return frame

    img = frame.copy()
    h, w, _ = img.shape
    banner_h = min(54, h // 4)

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)

    act_name = ACTION_NAMES.get(int(action_idx), str(action_idx))
    mask_tokens = [
        f"{k}:{ACTION_SHORT[k]}"
        for k in range(len(action_mask))
        if bool(action_mask[k])
    ]
    mask_str = " ".join(mask_tokens)
    shield_active = not bool(np.all(action_mask))
    lc_str = "YES" if changing_lane else "NO"

    line1 = (
        f"MaskablePPO + Shield | Ep {episode_idx:02d} | Step: {step_idx:03d}/200 | "
        f"Speed: {speed:4.1f} m/s (Avg {mean_speed:4.1f}) | LaneChange: {lc_str}"
    )
    line2 = (
        f"Action: {act_name:10s} | ShieldMask: [{mask_str:19s}] | "
        f"Reward: {cum_reward:6.1f}"
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, line1, (10, 20), font, 0.46, (240, 248, 255), 1, cv2.LINE_AA)
    line2_color = (255, 210, 80) if shield_active else (100, 240, 140)
    cv2.putText(img, line2, (10, 42), font, 0.44, line2_color, 1, cv2.LINE_AA)
    return img


def record_episodes(
    model_path: str = MODEL_PATH,
    video_dir: str = VIDEO_DIR,
    n_episodes: int = DEFAULT_EPISODES,
    fps: int = VIDEO_FPS,
) -> None:
    if not os.path.exists(f"{model_path}.zip"):
        print(f"Error: Cannot find {model_path}.zip. Please run `python PPO.py` first!")
        return

    os.makedirs(video_dir, exist_ok=True)
    print(f"Loading MaskablePPO model from {model_path}.zip ...")

    eval_env = make_vec_env(make_record_env, n_envs=1)
    eval_env = MaskableVecFrameStack(eval_env, n_stack=N_STACK)
    model = MaskablePPO.load(model_path, env=eval_env)

    acts = np.zeros(5, dtype=int)
    all_records: list[dict[str, Any]] = []

    try:
        for ep in range(n_episodes):
            obs = eval_env.reset()
            done = False
            ep_len = 0
            total_reward = 0.0
            ep_speeds: list[float] = []
            frames: list[np.ndarray] = []
            last_speed = 25.0
            last_changing = False
            last_info: dict[str, Any] = {}

            while not done:
                raw_frame = eval_env.render()
                masks = eval_env.action_masks()
                action, _ = model.predict(obs, deterministic=True, action_masks=masks)
                act_int = int(action[0])
                acts[act_int] += 1

                if raw_frame is not None:
                    cur_mean_spd = float(np.mean(ep_speeds)) if ep_speeds else last_speed
                    hud_frame = render_hud_overlay(
                        frame=raw_frame,
                        episode_idx=ep + 1,
                        step_idx=ep_len,
                        action_idx=act_int,
                        action_mask=masks[0],
                        speed=last_speed,
                        mean_speed=cur_mean_spd,
                        changing_lane=last_changing,
                        cum_reward=total_reward,
                    )
                    frames.append(hud_frame)

                obs, rewards, dones, infos = eval_env.step(action)
                total_reward += float(rewards[0])
                ep_len += 1
                done = bool(dones[0])
                last_info = infos[0] if infos else {}
                last_speed = float(last_info.get("speed", last_speed))
                last_changing = bool(last_info.get("changing", False))
                ep_speeds.append(last_speed)

            crashed = bool(last_info.get("crashed", False))
            mean_spd = float(np.mean(ep_speeds)) if ep_speeds else 0.0
            status_tag = "crashed" if crashed else "safe"
            video_name = (
                f"ppo_shield_ep{ep + 1:02d}_len{ep_len}"
                f"_spd{mean_spd:.1f}_rew{total_reward:.1f}_{status_tag}.mp4"
            )
            video_path = os.path.join(video_dir, video_name)

            if frames:
                with imageio.get_writer(
                    video_path,
                    fps=fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=1,
                ) as writer:
                    for frame in frames:
                        writer.append_data(frame)

            all_records.append(
                {
                    "episode": ep + 1,
                    "length": ep_len,
                    "reward": total_reward,
                    "mean_speed": mean_spd,
                    "crashed": crashed,
                    "video_path": video_path,
                }
            )
            print(
                f"Episode {ep + 1:02d}/{n_episodes} | Len: {ep_len:3d} | "
                f"Speed: {mean_spd:4.1f} m/s | Reward: {total_reward:6.1f} | "
                f"Crashed: {crashed} | Saved: {video_name}"
            )
    finally:
        eval_env.close()

    if not all_records:
        return

    n = len(all_records)
    crashes = sum(1 for r in all_records if r["crashed"])
    truncs = n - crashes
    total_acts = max(1, int(acts.sum()))

    print("\n" + "=" * 64)
    print(f"Recording Finished ({n} episodes)")
    print(f"  collision_rate : {crashes / n:.3f} ({crashes}/{n})")
    print(f"  truncate_rate  : {truncs / n:.3f} ({truncs}/{n})")
    print(f"  mean_speed     : {np.mean([r['mean_speed'] for r in all_records]):.2f} m/s")
    print(f"  mean_ep_len    : {np.mean([r['length'] for r in all_records]):.1f}")
    print(f"  mean_reward    : {np.mean([r['reward'] for r in all_records]):.2f}")
    print(
        f"  action_ratio   : IDLE={acts[1]/total_acts:.3f} "
        f"LANE_L={acts[0]/total_acts:.3f} LANE_R={acts[2]/total_acts:.3f} "
        f"FASTER={acts[3]/total_acts:.3f} SLOWER={acts[4]/total_acts:.3f}"
    )
    print(f"  output_dir     : {video_dir}")
    print("=" * 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Record HUD evaluation demo videos for PPO.py (MaskablePPO + Safety Shield)."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=MODEL_PATH,
        help="Path to the trained MaskablePPO model (with or without .zip).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=DEFAULT_EPISODES,
        help="Number of episodes to record.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=VIDEO_FPS,
        help="Output video frame rate (default: 10 fps = 2x real-time).",
    )
    args = parser.parse_args()

    resolved_model_path = args.model_path
    if resolved_model_path.endswith(".zip"):
        resolved_model_path = resolved_model_path[:-4]
    if not os.path.isabs(resolved_model_path) and not os.path.exists(f"{resolved_model_path}.zip"):
        candidate = os.path.join(SCRIPT_DIR, resolved_model_path)
        if os.path.exists(f"{candidate}.zip"):
            resolved_model_path = candidate

    record_episodes(
        model_path=resolved_model_path,
        n_episodes=args.episodes,
        fps=args.fps,
    )
