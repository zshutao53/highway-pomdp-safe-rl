"""
Frenet-Slot Multi-Scenario Risk-Aware MaskablePPO for HighwayEnv.

Complete ground-up refactoring addressing all architectural, geometric, and reward flaws:
1. Eliminates "slow-down loitering" and "medium-speed (22 m/s) cruising" via convex quadratic
   high-speed progress rewards (30 m/s yields 15x the reward of 20 m/s and 6x of 22 m/s),
   strict anti-loitering penalties below 24.2 m/s whenever overtaking is possible, and
   +0.80 unique-ID overtaking bonuses.
2. Eliminates false-positive "off-road crashes" (`not ego.on_road` flickering at segment
   boundaries x=220m/235m and during curve lane changes) by triggering terminal collision
   penalties strictly on true physical collisions (`ego.crashed`).
3. Prevents mid-lane-change multi-lane jumps (where `ControlledVehicle` shifts
   `target_lane_index` before reaching the intermediate lane) and enforces mandatory merge
   shielding before the ramp-end `Obstacle` in `merge_ramp`.
4. Unifies 30 m/s highway speed limits across all 4 topologies (`straight_highway`,
   `curved_highway`, `merge_ramp`, `roundabout_exit` with R=140m sweeping interchange)
   and supports `--resume` for continuing training from saved weights.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import highway_env  # noqa: F401 - registers HighwayEnv environments
from highway_env import utils
from highway_env.road.lane import (
    AbstractLane,
    CircularLane,
    LineType,
    SineLane,
    StraightLane,
)
from highway_env.road.road import LaneIndex, Road, RoadNetwork
from highway_env.vehicle.behavior import (
    AggressiveVehicle,
    DefensiveVehicle,
    IDMVehicle,
)
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Landmark, Obstacle, RoadObject
import numpy as np
import pygame
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


# ==========================================
# Global Configuration & Hyperparameters
# ==========================================
TRAIN_MODE = True  # Set True to train a model; False to only evaluate existing model
RESUME_TRAINING = False  # Set True (or pass --resume) to continue from existing .zip
TOTAL_TIMESTEPS = 200_000
N_TRAIN_ENVS = 4  # Number of parallel environments for rollout collection
FRAME_STACK = 6   # 6 frames at 5 Hz = 1.2s temporal memory window
EVAL_FREQ_STEPS = 20_000       # Auto-evaluate across all 4 scenarios every 20k steps
CHECKPOINT_FREQ_STEPS = 50_000 # Auto-save backup checkpoint every 50k steps
EVAL_EPISODES_PER_SCENARIO = 5
EVAL_RENDER = False
MODEL_PATH = "highway_pomdp_maskableppo"
BEST_MODEL_PATH = "best_highway_maskableppo"
CHECKPOINT_DIR = "./checkpoints/"
TENSORBOARD_LOG_DIR = "./highway_qrdqn_tensorboard/"
TB_LOG_NAME = "MaskablePPO_Frenet_MultiScenario"

# DiscreteMetaAction index mapping in HighwayEnv:
# {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}
ACTION_LANE_LEFT = 0
ACTION_IDLE = 1
ACTION_LANE_RIGHT = 2
ACTION_FASTER = 3
ACTION_SLOWER = 4
NUM_ACTIONS = 5
ACTION_NAMES = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}

# 64-dim structured Frenet + Road Geometry + 6-Slot Neighbor observation
EGO_FEATURE_DIM = 10
ROAD_FEATURE_DIM = 12
NUM_NEIGHBOR_SLOTS = 6
SLOT_FEATURE_DIM = 7
OBS_DIM = EGO_FEATURE_DIM + ROAD_FEATURE_DIM + NUM_NEIGHBOR_SLOTS * SLOT_FEATURE_DIM  # 64

SCENARIO_TYPES = (
    "straight_highway",
    "curved_highway",
    "merge_ramp",
    "roundabout_exit",
)
SCENARIO_WEIGHTS = (0.30, 0.25, 0.25, 0.20)

# Underlying HighwayEnv config: offroad_terminal=False avoids false-positive termination
# when `lane.on_lane(margin=0)` flickers during lane changes across segment boundaries.
BASE_ENV_CONFIG: dict[str, Any] = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 5,
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": False,
        "normalize": True,
        "see_behind": True,
        "include_obstacles": False,
    },
    "action": {
        "type": "DiscreteMetaAction",
        "target_speeds": [15.0, 20.0, 25.0, 30.0],
    },
    "duration": 40,
    "simulation_frequency": 15,
    "policy_frequency": 5,
    "lanes_count": 4,
    "vehicles_count": 28,
    "vehicles_density": 1.35,
    "high_speed_reward": 0.0,
    "right_lane_reward": 0.0,
    "collision_reward": -15.0,
    "reward_speed_range": [18.0, 30.0],
    "normalize_reward": False,
    "offroad_terminal": False,
    "neighbour_vehicles_connected_lanes": True,
}


def _safe_uniform(rng: Any, low: float, high: float) -> float:
    """Safely samples from a uniform distribution even if low >= high."""
    lo = float(min(low, high))
    hi = float(max(low, high))
    if hi - lo < 1e-6:
        return lo
    return float(rng.uniform(lo, hi))


# ==========================================
# Multi-Scenario Procedural Road & Traffic Builder
# ==========================================
class MultiScenarioRoadBuilder:
    """
    Procedurally generates 4 distinct road topologies and bidirectional mixed-behavior
    traffic inside a HighwayEnv instance on every reset():
      1. straight_highway: 3-5 lanes, bidirectional spawn (fast rear traffic + slower front
         traffic), mixed IDM / Aggressive / Defensive vehicles.
      2. curved_highway: Multi-segment C1-continuous SineLane S-curve highway (3-4 lanes)
         requiring curvature lookahead and lateral offset control during overtakes.
      3. merge_ramp: 2-3 lane highway + converging SineLane access ramp + parallel acceleration
         lane terminated by a solid Obstacle. Ego spawns either on the right main lane or on
         the merge ramp (requiring mandatory merge before the barrier).
      4. roundabout_exit: Multi-lane sweeping circular interchange (R=140m, 30 m/s speed limit)
         with CircularLane and StraightLane segments.
    """

    @staticmethod
    def sample_npc_class(rng: Any):
        u = float(rng.uniform(0.0, 1.0))
        if u < 0.65:
            return IDMVehicle
        elif u < 0.85:
            return AggressiveVehicle
        return DefensiveVehicle

    @classmethod
    def build_scenario(
        cls,
        env_unwrapped: Any,
        scenario_name: str,
        rng: Any,
    ) -> dict[str, Any]:
        if scenario_name == "straight_highway":
            return cls._build_straight_highway(env_unwrapped, rng)
        elif scenario_name == "curved_highway":
            return cls._build_curved_highway(env_unwrapped, rng)
        elif scenario_name == "merge_ramp":
            return cls._build_merge_ramp(env_unwrapped, rng)
        elif scenario_name == "roundabout_exit":
            return cls._build_roundabout_exit(env_unwrapped, rng)
        else:
            raise ValueError(f"Unknown scenario_name: {scenario_name}")

    @classmethod
    def _spawn_bidirectional_traffic(
        cls,
        road: Road,
        ego: Vehicle,
        lane_tuples: list[tuple[str, str]],
        lanes_count: int,
        n_vehicles: int,
        ego_s: float,
        rng: Any,
        speed_limit: float = 30.0,
        min_spacing: float = 22.0,
    ) -> None:
        """
        Spawns NPCs both BEHIND Ego (fast traffic at 86%-98% speed_limit that will catch up
        if Ego loiters) and AHEAD of Ego (varied traffic at 68%-82% speed_limit to
        incentivize active lane changes and overtaking) with guaranteed overtaking gaps.
        """
        n_rear = max(3, int(round(n_vehicles * 0.28)))
        n_front = max(6, n_vehicles - n_rear)
        occupied: list[tuple[str, str, int, float]] = [
            (ego.lane_index[0], ego.lane_index[1], ego.lane_index[2], ego_s)
        ]

        def _try_place(
            seg: tuple[str, str],
            lane_id: int,
            s_val: float,
            init_speed: float,
            target_speed: float,
        ) -> bool:
            for o_from, o_to, o_id, o_s in occupied:
                if o_from == seg[0] and o_to == seg[1] and o_id == lane_id:
                    if abs(s_val - o_s) < min_spacing:
                        return False
                elif o_from == seg[0] and o_to == seg[1] and abs(o_id - lane_id) == 1:
                    # Avoid spawning side-by-side walls across adjacent lanes so passing gaps exist
                    if abs(s_val - o_s) < 9.0:
                        return False
            lane = road.network.get_lane((seg[0], seg[1], lane_id))
            s_clamped = float(np.clip(s_val, 10.0, max(12.0, lane.length - 15.0)))
            npc_cls = cls.sample_npc_class(rng)
            npc = npc_cls(
                road,
                lane.position(s_clamped, 0.0),
                heading=lane.heading_at(s_clamped),
                speed=init_speed,
                target_speed=target_speed,
            )
            npc.randomize_behavior()
            road.vehicles.append(npc)
            occupied.append((seg[0], seg[1], lane_id, s_clamped))
            return True

        # 1. Rear fast vehicles (prevent Ego from slowing down to empty the road)
        first_seg = lane_tuples[0]
        for _ in range(n_rear):
            for _attempt in range(12):
                lane_id = int(rng.integers(0, lanes_count))
                max_back = max(28.0, min(130.0, ego_s - 12.0))
                s_cand = ego_s - _safe_uniform(rng, 25.0, max_back)
                if s_cand < 10.0:
                    continue
                v_init = _safe_uniform(rng, 0.86 * speed_limit, 0.96 * speed_limit)
                v_targ = _safe_uniform(rng, 0.88 * speed_limit, 0.99 * speed_limit)
                if _try_place(first_seg, lane_id, s_cand, v_init, v_targ):
                    break

        # 2. Front slower/medium vehicles (require active lane changes and overtaking)
        for _ in range(n_front):
            for _attempt in range(12):
                seg_idx = 0
                if len(lane_tuples) > 1 and rng.uniform() < 0.38:
                    seg_idx = 1
                seg = lane_tuples[seg_idx]
                lane_id = int(rng.integers(0, lanes_count))
                lane_obj = road.network.get_lane((seg[0], seg[1], lane_id))
                if seg_idx == 0:
                    rem_len = max(35.0, lane_obj.length - ego_s - 15.0)
                    s_cand = ego_s + _safe_uniform(rng, 28.0, min(360.0, rem_len))
                else:
                    seg_avail = max(30.0, lane_obj.length - 15.0)
                    s_cand = _safe_uniform(rng, 18.0, min(280.0, seg_avail))
                v_init = _safe_uniform(rng, 0.67 * speed_limit, 0.80 * speed_limit)
                v_targ = _safe_uniform(rng, 0.68 * speed_limit, 0.82 * speed_limit)
                if _try_place(seg, lane_id, s_cand, v_init, v_targ):
                    break

    @classmethod
    def _build_straight_highway(
        cls, env_unwrapped: Any, rng: Any
    ) -> dict[str, Any]:
        lanes_count = int(rng.choice([3, 4, 5], p=[0.35, 0.45, 0.20]))
        n_vehicles = int(rng.integers(20, 32))
        speed_limit = 30.0

        net = RoadNetwork.straight_road_network(
            lanes=lanes_count,
            start=0.0,
            length=2500.0,
            speed_limit=speed_limit,
            nodes_str=("0", "1"),
        )
        road = Road(
            network=net,
            np_random=rng,
            record_history=env_unwrapped.config.get("show_trajectories", False),
            neighbour_vehicles_connected_lanes=True,
        )

        ego_lane_id = int(rng.integers(0, lanes_count))
        ego_s = _safe_uniform(rng, 150.0, 190.0)
        ego_lane = net.get_lane(("0", "1", ego_lane_id))
        ego = env_unwrapped.action_type.vehicle_class(
            road,
            ego_lane.position(ego_s, 0.0),
            heading=ego_lane.heading_at(ego_s),
            speed=25.0,
        )
        env_unwrapped.controlled_vehicles = [ego]
        road.vehicles.append(ego)

        cls._spawn_bidirectional_traffic(
            road=road,
            ego=ego,
            lane_tuples=[("0", "1")],
            lanes_count=lanes_count,
            n_vehicles=n_vehicles,
            ego_s=ego_s,
            rng=rng,
            speed_limit=speed_limit,
        )
        env_unwrapped.road = road
        return {
            "scenario": "straight_highway",
            "lanes_count": lanes_count,
            "goal_node": None,
            "max_x": 2350.0,
            "preferred_lane": None,
        }

    @classmethod
    def _build_curved_highway(
        cls, env_unwrapped: Any, rng: Any
    ) -> dict[str, Any]:
        lanes_count = int(rng.choice([3, 4]))
        n_vehicles = int(rng.integers(18, 28))
        speed_limit = 30.0

        net = RoadNetwork()
        seg1_len = 280.0
        seg2_len = 280.0
        seg3_len = 1200.0
        amp1 = _safe_uniform(rng, 4.5, 7.0) * float(rng.choice([-1.0, 1.0]))
        amp2 = -amp1 * _safe_uniform(rng, 0.8, 1.15)
        w1 = 2.0 * np.pi / seg1_len
        w2 = 2.0 * np.pi / seg2_len

        for i in range(lanes_count):
            y_base = i * AbstractLane.DEFAULT_WIDTH
            lt = [
                LineType.CONTINUOUS_LINE if i == 0 else LineType.STRIPED,
                LineType.CONTINUOUS_LINE if i == lanes_count - 1 else LineType.NONE,
            ]
            net.add_lane(
                "a",
                "b",
                SineLane(
                    [0.0, y_base + amp1],
                    [seg1_len, y_base + amp1],
                    amplitude=amp1,
                    pulsation=w1,
                    phase=-np.pi / 2.0,
                    line_types=lt,
                    speed_limit=speed_limit,
                ),
            )
            net.add_lane(
                "b",
                "c",
                SineLane(
                    [seg1_len, y_base + amp2],
                    [seg1_len + seg2_len, y_base + amp2],
                    amplitude=amp2,
                    pulsation=w2,
                    phase=-np.pi / 2.0,
                    line_types=lt,
                    speed_limit=speed_limit,
                ),
            )
            net.add_lane(
                "c",
                "d",
                StraightLane(
                    [seg1_len + seg2_len, y_base],
                    [seg1_len + seg2_len + seg3_len, y_base],
                    line_types=lt,
                    speed_limit=speed_limit,
                ),
            )

        road = Road(
            network=net,
            np_random=rng,
            record_history=env_unwrapped.config.get("show_trajectories", False),
            neighbour_vehicles_connected_lanes=True,
        )

        ego_lane_id = int(rng.integers(0, lanes_count))
        ego_s = _safe_uniform(rng, 110.0, 145.0)
        ego_lane = net.get_lane(("a", "b", ego_lane_id))
        ego = env_unwrapped.action_type.vehicle_class(
            road,
            ego_lane.position(ego_s, 0.0),
            heading=ego_lane.heading_at(ego_s),
            speed=25.0,
        )
        env_unwrapped.controlled_vehicles = [ego]
        road.vehicles.append(ego)

        cls._spawn_bidirectional_traffic(
            road=road,
            ego=ego,
            lane_tuples=[("a", "b"), ("b", "c")],
            lanes_count=lanes_count,
            n_vehicles=n_vehicles,
            ego_s=ego_s,
            rng=rng,
            speed_limit=speed_limit,
        )

        env_unwrapped.road = road
        return {
            "scenario": "curved_highway",
            "lanes_count": lanes_count,
            "goal_node": "d",
            "max_x": seg1_len + seg2_len + seg3_len - 100.0,
            "preferred_lane": None,
        }

    @classmethod
    def _build_merge_ramp(
        cls, env_unwrapped: Any, rng: Any
    ) -> dict[str, Any]:
        lanes_count = int(rng.choice([2, 3]))
        pre_merge = 150.0
        converge = 85.0
        parallel = 165.0
        after = 1100.0
        speed_limit = 30.0

        net = RoadNetwork()
        net = RoadNetwork.straight_road_network(
            lanes_count,
            start=0.0,
            length=pre_merge + converge,
            nodes_str=("a", "b"),
            speed_limit=speed_limit,
            net=net,
        )
        net = RoadNetwork.straight_road_network(
            lanes_count,
            start=pre_merge + converge,
            length=parallel,
            nodes_str=("b", "c"),
            speed_limit=speed_limit,
            net=net,
        )
        net = RoadNetwork.straight_road_network(
            lanes_count,
            start=pre_merge + converge + parallel,
            length=after,
            nodes_str=("c", "d"),
            speed_limit=speed_limit,
            net=net,
        )

        # Right-side converging ramp ("j"->"k"->"b") + parallel merge lane ("b"->"c", lanes_count)
        amplitude = 3.25
        y_parallel = lanes_count * StraightLane.DEFAULT_WIDTH
        y_approach = y_parallel + 2.0 * amplitude

        ljk = StraightLane(
            [0.0, y_approach],
            [pre_merge, y_approach],
            line_types=[LineType.CONTINUOUS_LINE, LineType.CONTINUOUS_LINE],
            forbidden=True,
            speed_limit=speed_limit,
        )
        lkb = SineLane(
            [pre_merge, y_parallel + amplitude],
            [pre_merge + converge, y_parallel + amplitude],
            amplitude=amplitude,
            pulsation=2.0 * np.pi / (2.0 * converge),
            phase=np.pi / 2.0,
            line_types=[LineType.CONTINUOUS_LINE, LineType.CONTINUOUS_LINE],
            forbidden=True,
            speed_limit=speed_limit,
        )
        lbc = StraightLane(
            [pre_merge + converge, y_parallel],
            [pre_merge + converge + parallel, y_parallel],
            line_types=[LineType.STRIPED, LineType.CONTINUOUS_LINE],
            forbidden=True,
            speed_limit=speed_limit,
        )
        net.add_lane("j", "k", ljk)
        net.add_lane("k", "b", lkb)
        net.add_lane("b", "c", lbc)

        road = Road(
            network=net,
            np_random=rng,
            record_history=env_unwrapped.config.get("show_trajectories", False),
            neighbour_vehicles_connected_lanes=True,
        )
        # Solid barrier at the end of the acceleration merge lane
        road.objects.append(Obstacle(road, lbc.position(parallel - 3.0, 0.0)))

        spawn_on_ramp = bool(rng.uniform() < 0.50)
        if spawn_on_ramp:
            # Spawn Ego right at the start of the parallel acceleration lane ("b","c",lanes_count)
            # so `LANE_LEFT` into ("b","c",lanes_count-1) is immediately reachable and Ego has 150m to merge
            ego_lane = net.get_lane(("b", "c", lanes_count))
            ego_s_ramp = _safe_uniform(rng, 8.0, 22.0)
            ego = env_unwrapped.action_type.vehicle_class(
                road,
                ego_lane.position(ego_s_ramp, 0.0),
                heading=ego_lane.heading_at(ego_s_ramp),
                speed=25.0,
            )
            highway_ref_s = pre_merge + converge
        else:
            ego_lane_id = lanes_count - 1
            ego_lane = net.get_lane(("a", "b", ego_lane_id))
            ego_s = _safe_uniform(rng, 130.0, 175.0)
            ego = env_unwrapped.action_type.vehicle_class(
                road,
                ego_lane.position(ego_s, 0.0),
                heading=ego_lane.heading_at(ego_s),
                speed=25.0,
            )
            highway_ref_s = ego_s

        env_unwrapped.controlled_vehicles = [ego]
        road.vehicles.append(ego)

        # Populate main highway with bidirectional traffic (using larger min_spacing=28m
        # so clear merging gaps exist on the main highway)
        cls._spawn_bidirectional_traffic(
            road=road,
            ego=ego,
            lane_tuples=[("a", "b"), ("b", "c")],
            lanes_count=lanes_count,
            n_vehicles=int(rng.integers(14, 22)),
            ego_s=min(165.0, highway_ref_s),
            rng=rng,
            speed_limit=speed_limit,
            min_spacing=28.0,
        )

        # If Ego is on highway, also spawn 1-2 merging vehicles on the ramp
        if not spawn_on_ramp:
            for s_local in (45.0, 78.0):
                r_lane = net.get_lane(("k", "b", 0))
                npc_cls = cls.sample_npc_class(rng)
                mv = npc_cls(
                    road,
                    r_lane.position(s_local, 0.0),
                    heading=r_lane.heading_at(s_local),
                    speed=_safe_uniform(rng, 21.0, 24.5),
                    target_speed=28.0,
                )
                road.vehicles.append(mv)

        env_unwrapped.road = road
        return {
            "scenario": "merge_ramp",
            "lanes_count": lanes_count,
            "goal_node": "d",
            "max_x": pre_merge + converge + parallel + after - 80.0,
            "preferred_lane": lanes_count - 1,
            "spawn_on_ramp": spawn_on_ramp,
        }

    @classmethod
    def _build_roundabout_exit(
        cls, env_unwrapped: Any, rng: Any
    ) -> dict[str, Any]:
        """
        Builds a multi-lane sweeping ring-interchange & exit scenario using CircularLane
        (radius 140m, speed_limit=30 m/s) and StraightLane segments so high-speed 25-30 m/s
        cruising and overtaking are physically smooth:
          ("0","1"): 3-lane straight approach (240m)
          ("1","2"): 3-lane sweeping circular ring curve (radius 140m, 40 deg arc)
          ("2","3"): 3-lane straight tangent exit highway (900m)
        """
        lanes_count = 3
        speed_limit = 30.0
        net = RoadNetwork()

        len_01 = 240.0
        net = RoadNetwork.straight_road_network(
            lanes_count,
            start=0.0,
            length=len_01,
            nodes_str=("0", "1"),
            speed_limit=speed_limit,
            net=net,
        )

        r_base = 140.0
        arc_angle = np.deg2rad(40.0)
        center1 = np.array([len_01, -r_base], dtype=np.float64)
        for i in range(lanes_count):
            lt = [
                LineType.CONTINUOUS_LINE if i == 0 else LineType.STRIPED,
                LineType.CONTINUOUS_LINE if i == lanes_count - 1 else LineType.NONE,
            ]
            r_i = r_base + i * AbstractLane.DEFAULT_WIDTH
            net.add_lane(
                "1",
                "2",
                CircularLane(
                    center=center1,
                    radius=r_i,
                    start_phase=np.pi / 2.0,
                    end_phase=np.pi / 2.0 - arc_angle,
                    clockwise=False,
                    line_types=lt,
                    speed_limit=speed_limit,
                ),
            )

        lane0_arc1 = net.get_lane(("1", "2", 0))
        end_p0 = lane0_arc1.position(lane0_arc1.length, 0.0)
        tangent_heading = lane0_arc1.heading_at(lane0_arc1.length)
        dir_vec = np.array([np.cos(tangent_heading), np.sin(tangent_heading)])
        lat_vec = np.array([-dir_vec[1], dir_vec[0]])
        len_23 = 900.0

        for i in range(lanes_count):
            lt = [
                LineType.CONTINUOUS_LINE if i == 0 else LineType.STRIPED,
                LineType.CONTINUOUS_LINE if i == lanes_count - 1 else LineType.NONE,
            ]
            p_start = end_p0 + i * AbstractLane.DEFAULT_WIDTH * lat_vec
            p_end = p_start + len_23 * dir_vec
            net.add_lane(
                "2",
                "3",
                StraightLane(
                    p_start,
                    p_end,
                    line_types=lt,
                    speed_limit=speed_limit,
                ),
            )

        road = Road(
            network=net,
            np_random=rng,
            record_history=env_unwrapped.config.get("show_trajectories", False),
            neighbour_vehicles_connected_lanes=True,
        )

        preferred_lane = int(rng.choice([0, lanes_count - 1]))
        ego_lane_id = int(rng.integers(0, lanes_count))
        ego_s = _safe_uniform(rng, 110.0, 145.0)
        ego_lane = net.get_lane(("0", "1", ego_lane_id))
        ego = env_unwrapped.action_type.vehicle_class(
            road,
            ego_lane.position(ego_s, 0.0),
            heading=ego_lane.heading_at(ego_s),
            speed=25.0,
        )
        env_unwrapped.controlled_vehicles = [ego]
        road.vehicles.append(ego)

        cls._spawn_bidirectional_traffic(
            road=road,
            ego=ego,
            lane_tuples=[("0", "1"), ("1", "2")],
            lanes_count=lanes_count,
            n_vehicles=int(rng.integers(16, 26)),
            ego_s=ego_s,
            rng=rng,
            speed_limit=speed_limit,
        )

        env_unwrapped.road = road
        return {
            "scenario": "roundabout_exit",
            "lanes_count": lanes_count,
            "goal_node": "3",
            "max_x": None,
            "preferred_lane": preferred_lane,
        }


# ==========================================
# Core Wrapper: Frenet-Slot Observation + Topology Shield + Zero-Hack Reward
# ==========================================
class RiskAwareRewardWrapper(gym.Wrapper):
    """
    Unified Gymnasium wrapper providing:
    1. Multi-Scenario Domain Randomization across 4 road topologies on reset().
    2. 64-dim Frenet-Slot & Road-Geometry Observation (`observation_space = Box(64,)`).
    3. Topology-generalized Frenet arc-length & TTC `action_masks()` covering curves,
       merges, active lane-change transitions, and mandatory ramp obstacle avoidance.
    4. Convex high-speed progress + unique-ID overtake + anti-loitering reward shaping.
    5. Comprehensive 8-dimensional driving metrics tracking inside `info`.
    """

    def __init__(
        self,
        env: gym.Env,
        fixed_scenario: str | None = None,
        collision_penalty: float = -15.0,
        completion_bonus: float = 6.0,
        overtake_bonus: float = 1.10,
        being_overtaken_penalty: float = -0.25,
        loitering_penalty: float = -0.55,
    ):
        super().__init__(env)
        self.fixed_scenario = fixed_scenario
        self.collision_penalty = collision_penalty
        self.completion_bonus = completion_bonus
        self.overtake_bonus = overtake_bonus
        self.being_overtaken_penalty = being_overtaken_penalty
        self.loitering_penalty = loitering_penalty

        # Override observation space to our structured 64-dim Frenet-Slot vector
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )

        # Episode tracking state
        self.scenario_meta: dict[str, Any] = {"scenario": "straight_highway"}
        self.prev_risk: float = 0.0
        self.prev_on_ramp: bool = False
        self.last_lane_change_step: int = -10
        self.step_count: int = 0

        # Overtake & metric trackers
        self.relative_lon_sign: dict[int, int] = {}
        self.overtaken_vehicle_ids: set[int] = set()
        self.passed_by_vehicle_ids: set[int] = set()
        self.ep_distance_traveled: float = 0.0
        self.ep_speeds: list[float] = []
        self.ep_lane_changes: int = 0
        self.ep_shield_interventions: int = 0
        self.ep_min_ttc: float = 99.0
        self.ep_ttc_samples: list[float] = []

        # Hook underlying HighwayEnv reset and termination methods
        unwrapped = self.env.unwrapped
        unwrapped._reset = self._custom_env_reset
        unwrapped._is_terminated = self._custom_is_terminated

    # ------------------------------------------
    # Scenario Reset & Termination Hooks
    # ------------------------------------------
    def _custom_env_reset(self) -> None:
        unwrapped = self.env.unwrapped
        rng = unwrapped.np_random
        if self.fixed_scenario is not None:
            scenario_name = self.fixed_scenario
        else:
            scenario_name = str(rng.choice(SCENARIO_TYPES, p=SCENARIO_WEIGHTS))
        self.scenario_meta = MultiScenarioRoadBuilder.build_scenario(
            unwrapped, scenario_name, rng
        )

    def _custom_is_terminated(self) -> bool:
        unwrapped = self.env.unwrapped
        ego = getattr(unwrapped, "vehicle", None)
        if ego is None:
            return True
        # Only terminate on true physical collisions or goal arrival
        if ego.crashed:
            return True
        if self._check_goal_reached(ego):
            return True
        return False

    def _check_goal_reached(self, ego: Vehicle) -> bool:
        unwrapped = self.env.unwrapped
        if ego.crashed:
            return False
        max_x = self.scenario_meta.get("max_x")
        if max_x is not None and ego.position[0] >= max_x:
            return True
        goal_node = self.scenario_meta.get("goal_node")
        if goal_node is not None and ego.lane_index is not None:
            _from, _to, _id = ego.lane_index
            if _to == goal_node:
                lane = unwrapped.road.network.get_lane(ego.lane_index)
                s_ego, _ = lane.local_coordinates(ego.position)
                if s_ego >= lane.length - 35.0:
                    return True
        return False

    # ------------------------------------------
    # Frenet & Road-Graph Helper Methods
    # ------------------------------------------
    def _get_connected_lane_chain(
        self, lane_index: LaneIndex
    ) -> list[tuple[LaneIndex, AbstractLane, float]]:
        """
        Returns [(lane_index, lane_obj, s_offset), ...] covering the previous, current,
        and next connected road segments so longitudinal arc-length ds is continuous
        across segment boundaries.
        """
        unwrapped = self.env.unwrapped
        net = unwrapped.road.network
        cur_lane = net.get_lane(lane_index)
        chain: list[tuple[LaneIndex, AbstractLane, float]] = [
            (lane_index, cur_lane, 0.0)
        ]
        _from, _to, _id = lane_index

        for next_to, next_lanes in net.graph.get(_to, {}).items():
            if not next_lanes:
                continue
            nid = min(_id, len(next_lanes) - 1)
            chain.append(((_to, next_to, nid), next_lanes[nid], cur_lane.length))

        for prev_from, to_dict in net.graph.items():
            if _from in to_dict:
                prev_lanes = to_dict[_from]
                if not prev_lanes:
                    continue
                pid = min(_id, len(prev_lanes) - 1)
                prev_lane = prev_lanes[pid]
                chain.append(((prev_from, _from, pid), prev_lane, -prev_lane.length))

        return chain

    def _project_object_on_lane_chain(
        self,
        ego_s: float,
        chain: list[tuple[LaneIndex, AbstractLane, float]],
        obj: RoadObject,
        lateral_margin: float = 0.35,
    ) -> tuple[bool, float, float, float, float, float]:
        """
        Checks if `obj` lies on (or is actively changing into) any lane in `chain`.
        Strict lateral bound prevents vehicles in Ego's own lane (4.0m away) from
        bleeding into adjacent lane neighbor scans on curves!
        Returns (matched, ds, dd, v_obj_s, v_obj_d, lane_heading_at_obj).
        """
        obj_lane_idx = getattr(obj, "lane_index", None)
        obj_target_idx = getattr(obj, "target_lane_index", obj_lane_idx)

        for seg_idx, seg_lane, s_offset in chain:
            s_local, lat_local = seg_lane.local_coordinates(obj.position)
            if s_local < -obj.LENGTH or s_local > seg_lane.length + obj.LENGTH:
                continue

            half_w = seg_lane.width_at(s_local) * 0.5
            # Allow large lateral_margin ONLY when explicitly scanning all lanes (e.g. overtake count)
            if lateral_margin >= 8.0:
                lat_limit = half_w + lateral_margin
            else:
                lat_limit = min(half_w + lateral_margin, 2.35)

            on_seg = (
                obj_lane_idx == seg_idx
                or (obj_target_idx == seg_idx and abs(lat_local) <= 3.0)
                or abs(lat_local) <= lat_limit
            )
            if not on_seg:
                continue

            ds = (s_local + s_offset) - ego_s
            lane_heading = seg_lane.heading_at(s_local)
            rel_angle = utils.wrap_to_pi(obj.heading - lane_heading)
            v_obj_s = float(obj.speed * np.cos(rel_angle))
            v_obj_d = float(obj.speed * np.sin(rel_angle))
            return True, float(ds), float(lat_local), v_obj_s, v_obj_d, float(lane_heading)

        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    def _scan_lane_neighbors(
        self,
        ego: Vehicle,
        ref_lane_index: LaneIndex,
        lateral_margin: float = 0.35,
    ) -> tuple[
        tuple[RoadObject, float, float, float, float, float] | None,
        tuple[RoadObject, float, float, float, float, float] | None,
    ]:
        """
        Finds the closest preceding (ds >= -1.5m) and following (ds < -1.5m) vehicles or solid
        obstacles along `ref_lane_index` and its connected segments.
        """
        unwrapped = self.env.unwrapped
        road = unwrapped.road
        ref_lane = road.network.get_lane(ref_lane_index)
        ego_s, _ = ref_lane.local_coordinates(ego.position)
        chain = self._get_connected_lane_chain(ref_lane_index)

        best_front = None
        min_front_ds = float("inf")
        best_rear = None
        max_rear_ds = -float("inf")

        candidates = list(road.vehicles) + [
            o for o in road.objects if isinstance(o, Obstacle) and o.solid
        ]
        for obj in candidates:
            if obj is ego or isinstance(obj, Landmark):
                continue
            matched, ds, dd, v_s, v_d, l_hdg = self._project_object_on_lane_chain(
                ego_s, chain, obj, lateral_margin=lateral_margin
            )
            if not matched or abs(ds) > 130.0:
                continue

            if ds >= -1.5:
                if ds < min_front_ds:
                    min_front_ds = ds
                    best_front = (obj, ds, dd, v_s, v_d, l_hdg)
            else:
                if ds > max_rear_ds:
                    max_rear_ds = ds
                    best_rear = (obj, ds, dd, v_s, v_d, l_hdg)

        return best_front, best_rear

    def _get_reachable_side_lanes(
        self, ego: Vehicle
    ) -> tuple[LaneIndex | None, LaneIndex | None]:
        """
        Returns (left_lane_index, right_lane_index) using RoadNetwork.side_lanes
        and `lane.is_reachable_from(ego.position)`.
        """
        unwrapped = self.env.unwrapped
        net = unwrapped.road.network
        cur_idx = ego.lane_index
        left_idx = None
        right_idx = None
        for s_idx in net.side_lanes(cur_idx):
            lane_obj = net.get_lane(s_idx)
            if not lane_obj.is_reachable_from(ego.position):
                continue
            if s_idx[2] < cur_idx[2]:
                left_idx = s_idx
            elif s_idx[2] > cur_idx[2]:
                right_idx = s_idx
        return left_idx, right_idx

    def _find_merge_conflict_vehicle(
        self, ego: Vehicle
    ) -> tuple[RoadObject, float, float, float, float, float] | None:
        """
        Detects vehicles on converging lanes that share the same downstream junction node
        `_to` with Ego's current lane (e.g., highway lane ("a","b",lanes-1) and ramp ("k","b",0)).
        """
        unwrapped = self.env.unwrapped
        road = unwrapped.road
        net = road.network
        ego_from, ego_to, _ = ego.lane_index
        ego_lane = net.get_lane(ego.lane_index)
        ego_s, _ = ego_lane.local_coordinates(ego.position)
        ego_dist_to_node = ego_lane.length - ego_s
        if ego_dist_to_node > 95.0 or ego_dist_to_node < -10.0:
            return None

        best_conflict = None
        min_abs_ds = float("inf")
        for v in road.vehicles:
            if v is ego or v.lane_index is None:
                continue
            v_from, v_to, _ = v.lane_index
            if v_to == ego_to and v_from != ego_from:
                v_lane = net.get_lane(v.lane_index)
                v_s, v_lat = v_lane.local_coordinates(v.position)
                v_dist_to_node = v_lane.length - v_s
                if v_dist_to_node > 95.0:
                    continue
                ds_conflict = ego_dist_to_node - v_dist_to_node
                if abs(ds_conflict) < min_abs_ds:
                    min_abs_ds = abs(ds_conflict)
                    l_hdg = v_lane.heading_at(v_s)
                    rel_ang = utils.wrap_to_pi(v.heading - l_hdg)
                    best_conflict = (
                        v,
                        float(ds_conflict),
                        float(v_lat + 4.0),
                        float(v.speed * np.cos(rel_ang)),
                        float(v.speed * np.sin(rel_ang)),
                        float(l_hdg),
                    )
        return best_conflict

    def _query_lookahead_point(
        self, cur_idx: LaneIndex, cur_lane: AbstractLane, s_query: float
    ) -> tuple[np.ndarray, float]:
        """
        Safely queries position and tangent heading at longitudinal coordinate `s_query`
        along `cur_idx` and its immediate downstream road segment.
        """
        if s_query <= cur_lane.length:
            return cur_lane.position(s_query, 0.0), float(cur_lane.heading_at(s_query))

        unwrapped = self.env.unwrapped
        net = unwrapped.road.network
        _from, _to, _id = cur_idx
        next_dict = net.graph.get(_to, {})
        if next_dict:
            next_to = next(iter(next_dict.keys()))
            next_lanes = next_dict[next_to]
            if next_lanes:
                nid = min(_id, len(next_lanes) - 1)
                next_lane = next_lanes[nid]
                s_rem = float(np.clip(s_query - cur_lane.length, 0.0, next_lane.length))
                return next_lane.position(s_rem, 0.0), float(next_lane.heading_at(s_rem))

        return cur_lane.position(s_query, 0.0), float(cur_lane.heading_at(cur_lane.length))

    # ------------------------------------------
    # 64-Dim Structured Frenet-Slot Observation
    # ------------------------------------------
    def _build_frenet_observation(self) -> np.ndarray:
        obs_vec = np.zeros(OBS_DIM, dtype=np.float32)
        unwrapped = self.env.unwrapped
        ego = getattr(unwrapped, "vehicle", None)
        road = getattr(unwrapped, "road", None)
        if ego is None or road is None or ego.lane_index is None:
            return obs_vec

        net = road.network
        cur_idx = ego.lane_index
        cur_lane = net.get_lane(cur_idx)
        ego_s, ego_lat = cur_lane.local_coordinates(ego.position)
        ego_ang_off = cur_lane.local_angle(ego.heading, ego_s)
        lane_width = max(cur_lane.width_at(ego_s), 3.0)
        speed_limit = float(getattr(cur_lane, "speed_limit", None) or 30.0)

        v_ego_s = float(ego.speed * np.cos(ego_ang_off))
        v_ego_d = float(ego.speed * np.sin(ego_ang_off))
        target_lane_idx = getattr(ego, "target_lane_index", cur_idx)
        is_changing_lane = 1.0 if target_lane_idx != cur_idx else 0.0
        left_idx, right_idx = self._get_reachable_side_lanes(ego)
        side_lanes_all = net.all_side_lanes(cur_idx)
        num_lanes = max(len(side_lanes_all), 1)

        # 1. Ego & Lane State (10 dims: indices 0..9)
        obs_vec[0] = np.clip(ego.speed / 30.0, 0.0, 1.2)
        obs_vec[1] = np.clip(getattr(ego, "target_speed", ego.speed) / 30.0, 0.0, 1.2)
        obs_vec[2] = np.clip((v_ego_s - speed_limit) / 15.0, -1.0, 1.0)
        obs_vec[3] = np.clip(ego_lat / (0.5 * lane_width), -1.0, 1.0)
        obs_vec[4] = float(np.sin(ego_ang_off))
        obs_vec[5] = float(np.cos(ego_ang_off))
        obs_vec[6] = is_changing_lane
        obs_vec[7] = 1.0 if left_idx is not None else 0.0
        obs_vec[8] = 1.0 if right_idx is not None else 0.0
        obs_vec[9] = float(cur_idx[2]) / float(max(num_lanes - 1, 1))

        # 2. Lookahead Road Geometry, Curvature & Obstacle/End Distance (12 dims: indices 10..21)
        lookahead_dists = (15.0, 30.0, 50.0, 75.0)
        c_h, s_h = float(np.cos(ego.heading)), float(np.sin(ego.heading))
        rot_body = np.array([[c_h, s_h], [-s_h, c_h]], dtype=np.float64)

        for k, d_ahead in enumerate(lookahead_dists):
            pt_world, hdg_ahead = self._query_lookahead_point(
                cur_idx, cur_lane, ego_s + d_ahead
            )
            dpsi = utils.wrap_to_pi(hdg_ahead - ego.heading)
            rel_body = rot_body @ (pt_world - ego.position)
            obs_vec[10 + k] = np.clip(dpsi / (np.pi / 3.0), -1.0, 1.0)
            obs_vec[14 + k] = np.clip(rel_body[1] / 25.0, -1.0, 1.0)

        cur_front, cur_rear = self._scan_lane_neighbors(ego, cur_idx, lateral_margin=0.35)
        dist_to_end = 120.0
        has_obstacle = 0.0
        if cur_front is not None and isinstance(cur_front[0], Obstacle):
            dist_to_end = max(0.0, cur_front[1] - ego.LENGTH)
            has_obstacle = 1.0
        elif cur_idx[:2] in (("j", "k"), ("k", "b")):
            dist_to_end = max(0.0, (cur_lane.length - ego_s) + 140.0)
            has_obstacle = 1.0

        pref_lane = self.scenario_meta.get("preferred_lane")
        if pref_lane is not None:
            pref_diff = float(pref_lane - cur_idx[2]) / 3.0
        else:
            pref_diff = 0.0

        obs_vec[18] = np.clip(dist_to_end / 120.0, 0.0, 1.0)
        obs_vec[19] = has_obstacle
        obs_vec[20] = np.clip(pref_diff, -1.0, 1.0)
        obs_vec[21] = np.clip(speed_limit / 30.0, 0.0, 1.2)

        # 3. 6-Slot Semantic Neighbor Matrix (6 x 7 = 42 dims: indices 22..63)
        left_front, left_rear = (
            self._scan_lane_neighbors(ego, left_idx, lateral_margin=0.35)
            if left_idx is not None
            else (None, None)
        )
        right_front, right_rear = (
            self._scan_lane_neighbors(ego, right_idx, lateral_margin=0.35)
            if right_idx is not None
            else (None, None)
        )
        if right_rear is None:
            right_rear = self._find_merge_conflict_vehicle(ego)

        slots = [
            (cur_front, 0.0),
            (cur_rear, 0.0),
            (left_front, -lane_width),
            (left_rear, -lane_width),
            (right_front, +lane_width),
            (right_rear, +lane_width),
        ]

        for slot_i, (slot_data, lane_lat_shift) in enumerate(slots):
            if slot_data is None:
                continue
            obj, ds, dd_local, v_s, v_d, l_hdg = slot_data
            base = EGO_FEATURE_DIM + ROAD_FEATURE_DIM + slot_i * SLOT_FEATURE_DIM

            dd_rel = (dd_local + lane_lat_shift) - ego_lat
            dvs = v_s - v_ego_s
            dvd = v_d - v_ego_d
            gap = max(0.5, abs(ds) - 0.5 * (ego.LENGTH + getattr(obj, "LENGTH", 5.0)))
            closing_rate = -dvs if ds >= 0.0 else dvs
            inv_ttc = closing_rate / gap if closing_rate > 0.0 else 0.0

            obs_vec[base + 0] = 1.0
            obs_vec[base + 1] = np.clip(ds / 100.0, -1.0, 1.0)
            obs_vec[base + 2] = np.clip(dd_rel / 8.0, -1.0, 1.0)
            obs_vec[base + 3] = np.clip(dvs / 20.0, -1.0, 1.0)
            obs_vec[base + 4] = np.clip(dvd / 8.0, -1.0, 1.0)
            obs_vec[base + 5] = float(np.cos(utils.wrap_to_pi(obj.heading - l_hdg)))
            obs_vec[base + 6] = np.clip(inv_ttc, 0.0, 1.5)

        return np.nan_to_num(obs_vec, nan=0.0, posinf=1.5, neginf=-1.5).astype(
            np.float32
        )

    # ------------------------------------------
    # Topology-Generalized Frenet TTC Action Shield (Agile Thread-the-Needle Edition)
    # ------------------------------------------
    def action_masks(self) -> np.ndarray:
        """
        Computes a boolean action mask of shape (5,) for DiscreteMetaAction:
          0: LANE_LEFT, 1: IDLE, 2: LANE_RIGHT, 3: FASTER, 4: SLOWER
        Unlocks agile gap-threading (见缝插针) whenever >= 1.0-1.2 car lengths of clear
        bumper-to-bumper gap is available at matched speed, and allows accelerating into
        front pockets when preparing to overtake.
        """
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        unwrapped = self.env.unwrapped
        ego = getattr(unwrapped, "vehicle", None)
        road = getattr(unwrapped, "road", None)
        if ego is None or road is None or ego.lane_index is None:
            mask[:] = True
            return mask

        # Layer 1: Road network reachability & speed index bounds
        available = unwrapped.get_available_actions()
        for act_idx in available:
            if 0 <= act_idx < NUM_ACTIONS:
                mask[act_idx] = True

        cur_idx = ego.lane_index
        cur_lane = road.network.get_lane(cur_idx)
        ego_s, ego_lat = cur_lane.local_coordinates(ego.position)
        ego_ang = cur_lane.local_angle(ego.heading, ego_s)
        v_ego_s = float(ego.speed * np.cos(ego_ang))
        car_len = getattr(ego, "LENGTH", 5.0)

        left_idx, right_idx = self._get_reachable_side_lanes(ego)
        if left_idx is None:
            mask[ACTION_LANE_LEFT] = False
        if right_idx is None:
            mask[ACTION_LANE_RIGHT] = False

        # Prevent double lane-change jumps while Ego is still mid-transition
        target_idx = getattr(ego, "target_lane_index", cur_idx)
        if target_idx is not None and target_idx != cur_idx:
            if target_idx[2] < cur_idx[2]:
                mask[ACTION_LANE_LEFT] = False
            elif target_idx[2] > cur_idx[2]:
                mask[ACTION_LANE_RIGHT] = False
        elif abs(ego_lat) > 1.45:
            if ego_lat < -1.45:
                mask[ACTION_LANE_LEFT] = False
            elif ego_lat > 1.45:
                mask[ACTION_LANE_RIGHT] = False

        # Layer 2a: Agile Frenet gap-threading check for LANE_LEFT and LANE_RIGHT
        for act_idx, side_idx in (
            (ACTION_LANE_LEFT, left_idx),
            (ACTION_LANE_RIGHT, right_idx),
        ):
            if not mask[act_idx] or side_idx is None:
                continue
            front_info, rear_info = self._scan_lane_neighbors(
                ego, side_idx, lateral_margin=0.40
            )
            if front_info is not None:
                _, ds_f, _, v_f_s, _, _ = front_info
                gap_f = ds_f - car_len
                closing_f = max(0.0, v_ego_s - v_f_s)
                # Allow threading into ~1.1 car-length clear front bumper gap + 1.15s TTC
                if gap_f < 5.5 or gap_f < 5.5 + closing_f * 1.15:
                    mask[act_idx] = False
                    continue
            if rear_info is not None:
                _, ds_r, _, v_r_s, _, _ = rear_info
                gap_r = abs(ds_r) - car_len
                closing_r = max(0.0, v_r_s - v_ego_s)
                # Require ~1 car-length clear rear bumper gap + 1.20s TTC to prevent curve side-swipes
                if gap_r < 4.8 or gap_r < 4.8 + closing_r * 1.20:
                    mask[act_idx] = False
                    continue

        # Layer 2b: Longitudinal rear-end & Obstacle protection on current and target lane
        lanes_to_guard = [cur_idx]
        if target_idx is not None and target_idx != cur_idx:
            try:
                road.network.get_lane(target_idx)
                lanes_to_guard.append(target_idx)
            except KeyError:
                pass

        can_escape_side = bool(mask[ACTION_LANE_LEFT] or mask[ACTION_LANE_RIGHT])

        for guard_idx in lanes_to_guard:
            f_info, _ = self._scan_lane_neighbors(ego, guard_idx, lateral_margin=0.35)
            if f_info is None:
                continue
            f_obj, ds_f, _, v_f_s, _, _ = f_info
            gap_f = ds_f - car_len
            closing_f = max(0.0, v_ego_s - v_f_s)

            # Allow surging closer into the front pocket (6.8m when escape lane is open,
            # 8.5m when boxed in) so Ego can pull ahead of adjacent vehicles and cut out!
            faster_min_gap = (
                6.8 + closing_f * 0.90 if can_escape_side else 8.5 + closing_f * 1.05
            )
            if gap_f < faster_min_gap:
                mask[ACTION_FASTER] = False

            # Block IDLE (forcing lane-change or SLOWER) if boxed in near front car,
            # OR at imminent rear-end emergency distance even if a side lane is open!
            idle_min_gap = (
                3.5 + closing_f * 0.65 if can_escape_side else 6.5 + closing_f * 1.00
            )
            if (
                gap_f < idle_min_gap
                and v_ego_s > v_f_s + 0.8
                and mask[ACTION_SLOWER]
            ):
                mask[ACTION_IDLE] = False

            # Mandatory Merge Shield: guide Ego off the dead-end ramp early (<115m from Obstacle)
            if (
                guard_idx == cur_idx
                and isinstance(f_obj, Obstacle)
                and gap_f < 115.0
                and mask[ACTION_LANE_LEFT]
            ):
                mask[ACTION_FASTER] = False
                mask[ACTION_IDLE] = False
                if gap_f < 80.0:
                    mask[ACTION_SLOWER] = False

        # Layer 2c: Merge junction conflict protection
        conflict_info = self._find_merge_conflict_vehicle(ego)
        if conflict_info is not None:
            _, ds_c, _, v_c_s, _, _ = conflict_info
            if -4.0 <= ds_c <= 11.0 and v_ego_s >= v_c_s - 1.0:
                mask[ACTION_FASTER] = False

        # Fallback: never return an all-False mask
        if not np.any(mask):
            if ACTION_SLOWER in available:
                mask[ACTION_SLOWER] = True
            else:
                mask[ACTION_IDLE] = True

        return mask

    # ------------------------------------------
    # Risk Estimation & Overtake Tracking
    # ------------------------------------------
    def _compute_frenet_risk_and_ttc(self, ego: Vehicle) -> tuple[float, float]:
        """
        Computes continuous risk in [0, 1] and minimum Time-To-Collision (TTC in seconds)
        using Frenet arc-length and lateral offset across current and adjacent lanes.
        """
        unwrapped = self.env.unwrapped
        road = unwrapped.road
        cur_idx = ego.lane_index
        cur_lane = road.network.get_lane(cur_idx)
        ego_s, _ = cur_lane.local_coordinates(ego.position)
        ego_ang = cur_lane.local_angle(ego.heading, ego_s)
        v_ego_s = float(ego.speed * np.cos(ego_ang))
        car_len = getattr(ego, "LENGTH", 5.0)
        min_gap = 6.0
        t_wanted = 1.1

        max_risk = 0.0
        min_ttc = 99.0

        target_idx = getattr(ego, "target_lane_index", cur_idx)
        active_lanes = [cur_idx]
        if target_idx is not None and target_idx != cur_idx:
            try:
                road.network.get_lane(target_idx)
                active_lanes.append(target_idx)
            except KeyError:
                pass

        for l_idx in active_lanes:
            f_info, r_info = self._scan_lane_neighbors(ego, l_idx, lateral_margin=0.35)
            if f_info is not None:
                _, ds_f, _, v_f_s, _, _ = f_info
                gap = max(0.0, ds_f - car_len)
                rel_v = max(0.0, v_ego_s - v_f_s)
                if rel_v > 0.1:
                    min_ttc = min(min_ttc, gap / rel_v)
                safe_d = min_gap + rel_v * t_wanted
                if gap < safe_d and safe_d > 0.0:
                    max_risk = max(max_risk, 1.0 - (gap / safe_d))
            if l_idx != cur_idx and r_info is not None:
                _, ds_r, _, v_r_s, _, _ = r_info
                gap_r = max(0.0, abs(ds_r) - car_len)
                rel_v_r = max(0.0, v_r_s - v_ego_s)
                if rel_v_r > 0.1:
                    min_ttc = min(min_ttc, gap_r / rel_v_r)
                safe_d_r = 5.5 + rel_v_r * 1.0
                if gap_r < safe_d_r and safe_d_r > 0.0:
                    max_risk = max(max_risk, 1.0 - (gap_r / safe_d_r))

        left_idx, right_idx = self._get_reachable_side_lanes(ego)
        for side_idx in (left_idx, right_idx):
            if side_idx is None:
                continue
            sf, sr = self._scan_lane_neighbors(ego, side_idx, lateral_margin=0.35)
            for s_item in (sf, sr):
                if s_item is None:
                    continue
                obj, ds_s, _, _, _, _ = s_item
                if abs(ds_s) < 7.0:
                    lat_dist = float(np.linalg.norm(obj.position - ego.position))
                    if lat_dist < 2.8:
                        enc_risk = 0.35 * (1.0 - min(1.0, abs(ds_s) / 7.0))
                        max_risk = max(max_risk, enc_risk)

        return float(np.clip(max_risk, 0.0, 1.0)), float(min_ttc)

    def _count_compact_traffic_neighbors(self, ego: Vehicle, radius_s: float = 25.0) -> int:
        """
        Counts how many surrounding vehicles are within longitudinal distance `radius_s`
        across Ego's current and adjacent lanes (used to reward compact 'thread-the-needle' overtakes).
        """
        unwrapped = self.env.unwrapped
        road = unwrapped.road
        cur_lane = road.network.get_lane(ego.lane_index)
        ego_s, _ = cur_lane.local_coordinates(ego.position)
        chain = self._get_connected_lane_chain(ego.lane_index)

        count = 0
        for v in road.vehicles:
            if v is ego:
                continue
            matched, ds, dd, _, _, _ = self._project_object_on_lane_chain(
                ego_s, chain, v, lateral_margin=10.0
            )
            if matched and abs(ds) <= radius_s and abs(dd) <= 6.5:
                count += 1
        return count

    def _update_overtake_counts(self, ego: Vehicle) -> tuple[int, int]:
        """
        Tracks unique vehicles passed by Ego (newly_overtaken) and unique vehicles that
        passed Ego from behind (newly_passed_by) using Frenet longitudinal projection.
        """
        unwrapped = self.env.unwrapped
        road = unwrapped.road
        cur_lane = road.network.get_lane(ego.lane_index)
        ego_s, _ = cur_lane.local_coordinates(ego.position)
        chain = self._get_connected_lane_chain(ego.lane_index)

        newly_overtaken = 0
        newly_passed_by = 0

        for v in road.vehicles:
            if v is ego:
                continue
            vid = id(v)
            matched, ds, _, _, _, _ = self._project_object_on_lane_chain(
                ego_s, chain, v, lateral_margin=25.0
            )
            if not matched or abs(ds) > 60.0:
                continue

            prev_sign = self.relative_lon_sign.get(vid, 0)
            if ds > 2.5:
                cur_sign = 1   # v is ahead of Ego
            elif ds < -2.5:
                cur_sign = -1  # v is behind Ego
            else:
                cur_sign = prev_sign

            if prev_sign == 1 and cur_sign == -1 and vid not in self.overtaken_vehicle_ids:
                self.overtaken_vehicle_ids.add(vid)
                newly_overtaken += 1
            elif prev_sign == -1 and cur_sign == 1 and vid not in self.passed_by_vehicle_ids:
                self.passed_by_vehicle_ids.add(vid)
                newly_passed_by += 1

            if cur_sign != 0:
                self.relative_lon_sign[vid] = cur_sign

        return newly_overtaken, newly_passed_by

    # ------------------------------------------
    # Gymnasium Reset & Step
    # ------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options and "scenario" in options:
            self.fixed_scenario = options["scenario"]
        _, info = self.env.reset(seed=seed, options=options)

        self.prev_risk = 0.0
        self.last_lane_change_step = -10
        self.step_count = 0
        self.relative_lon_sign.clear()
        self.overtaken_vehicle_ids.clear()
        self.passed_by_vehicle_ids.clear()
        self.ep_distance_traveled = 0.0
        self.ep_speeds.clear()
        self.ep_lane_changes = 0
        self.ep_shield_interventions = 0
        self.ep_min_ttc = 99.0
        self.ep_ttc_samples.clear()

        unwrapped = self.env.unwrapped
        ego = getattr(unwrapped, "vehicle", None)
        if ego is not None and ego.lane_index is not None:
            self.prev_on_ramp = ego.lane_index[:2] in (("j", "k"), ("k", "b")) or (
                ego.lane_index[:2] == ("b", "c")
                and ego.lane_index[2] >= self.scenario_meta.get("lanes_count", 3)
            )
            self._update_overtake_counts(ego)
            self.overtaken_vehicle_ids.clear()
            self.passed_by_vehicle_ids.clear()
        else:
            self.prev_on_ramp = False

        obs = self._build_frenet_observation()
        info["scenario"] = self.scenario_meta.get("scenario", "straight_highway")
        return obs, info

    def step(
        self, action: int | np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_int = int(np.asarray(action).item())
        mask_before = self.action_masks()
        if not mask_before[act_int]:
            self.ep_shield_interventions += 1
            valid_indices = np.flatnonzero(mask_before)
            act_int = int(valid_indices[0]) if len(valid_indices) > 0 else ACTION_IDLE

        unwrapped = self.env.unwrapped
        ego = getattr(unwrapped, "vehicle", None)
        prev_pos = ego.position.copy() if ego is not None else np.zeros(2)

        # Inspect pre-step front vehicle state to reward active queue breakout & gap threading
        pre_front_blocked = False
        pre_front_gap = 99.0
        if ego is not None and ego.lane_index is not None:
            pre_f, _ = self._scan_lane_neighbors(ego, ego.lane_index, lateral_margin=0.35)
            if pre_f is not None:
                pre_front_gap = pre_f[1] - getattr(ego, "LENGTH", 5.0)
                if pre_front_gap < 25.0 and pre_f[3] < 25.8:
                    pre_front_blocked = True

        _, base_reward, terminated, truncated, info = self.env.step(act_int)
        self.step_count += 1
        ego = getattr(unwrapped, "vehicle", None)
        if ego is None:
            return (
                np.zeros(OBS_DIM, dtype=np.float32),
                float(base_reward),
                terminated,
                truncated,
                info,
            )

        step_dist = float(np.linalg.norm(ego.position - prev_pos))
        self.ep_distance_traveled += step_dist
        self.ep_speeds.append(float(ego.speed))
        if act_int in (ACTION_LANE_LEFT, ACTION_LANE_RIGHT):
            self.ep_lane_changes += 1

        obs = self._build_frenet_observation()
        crashed = bool(ego.crashed)
        goal_reached = self._check_goal_reached(ego)

        # 1. Terminal Crash Penalty
        if crashed:
            info.update(
                self._build_step_info(
                    ego=ego,
                    risk_level=1.0,
                    min_ttc=0.0,
                    crashed=True,
                    goal_reached=False,
                )
            )
            return obs, float(self.collision_penalty), True, truncated, info

        # 2. Compute Frenet Risk, TTC, and Overtaking Events
        max_risk, min_ttc = self._compute_frenet_risk_and_ttc(ego)
        self.ep_min_ttc = min(self.ep_min_ttc, min_ttc)
        if min_ttc < 50.0:
            self.ep_ttc_samples.append(min_ttc)

        newly_overtaken, newly_passed_by = self._update_overtake_counts(ego)
        compact_neighbors = self._count_compact_traffic_neighbors(ego, radius_s=25.0)

        # 3. Convex Quadratic High-Speed Progress Reward + Anti-Loitering Penalty
        cur_lane = unwrapped.road.network.get_lane(ego.lane_index)
        ego_s, ego_lat = cur_lane.local_coordinates(ego.position)
        ego_ang = cur_lane.local_angle(ego.heading, ego_s)
        v_ego_s = float(ego.speed * np.cos(ego_ang))
        speed_limit = float(getattr(cur_lane, "speed_limit", None) or 30.0)

        v_min_ref = 0.60 * speed_limit  # 18.0 m/s
        eta_v = float(
            np.clip((v_ego_s - v_min_ref) / max(speed_limit - v_min_ref, 4.0), -0.45, 1.05)
        )
        if eta_v >= 0.0:
            # Convex curve: 20 m/s -> 0.08, 22 m/s -> 0.21, 25 m/s -> 0.50, 30 m/s -> 1.25
            raw_progress = 0.35 * eta_v + 0.90 * (eta_v**2)
        else:
            raw_progress = 1.20 * eta_v

        progress_reward = raw_progress * (1.0 - 0.22 * max_risk)

        front_info, _ = self._scan_lane_neighbors(ego, ego.lane_index, lateral_margin=0.35)
        front_open = front_info is None or (front_info[1] - ego.LENGTH) > 26.0
        can_overtake = bool(mask_before[ACTION_LANE_LEFT] or mask_before[ACTION_LANE_RIGHT])

        loiter_term = 0.0
        high_speed_threshold = 0.84 * speed_limit  # 25.2 m/s on a 30 m/s road
        if v_ego_s < high_speed_threshold and (front_open or can_overtake):
            loiter_term = self.loitering_penalty * (
                1.0 - (v_ego_s / high_speed_threshold)
            )

        # 4. Overtaking, Thread-the-Needle (见缝插针), and Pocket-Surge Bonuses
        # When Ego overtakes inside dense/compact multi-lane traffic (compact_neighbors >= 2),
        # grant an extra +0.45 per nearby vehicle (up to +1.35 extra per overtake)!
        compact_thread_multiplier = (
            0.45 * min(compact_neighbors, 3) if compact_neighbors >= 2 else 0.0
        )
        overtake_term = (
            newly_overtaken * (self.overtake_bonus + compact_thread_multiplier)
            + newly_passed_by * self.being_overtaken_penalty
        )

        # Immediate Breakout & Pocket-Surge Shaping:
        # (a) If blocked by a slow front car and Ego decisively changes lane out of the queue: +0.28
        # (b) If queued in compact traffic (7.5m <= gap <= 22m) and Ego accelerates (FASTER) into the
        #     front pocket to pull ahead of side cars and create a lane-change gap: +0.14
        thread_shaping_bonus = 0.0
        if (
            pre_front_blocked
            and act_int in (ACTION_LANE_LEFT, ACTION_LANE_RIGHT)
            and (self.step_count - self.last_lane_change_step) > 5
        ):
            thread_shaping_bonus += 0.28
        elif (
            pre_front_blocked
            and 7.5 <= pre_front_gap <= 22.0
            and act_int == ACTION_FASTER
            and v_ego_s < 28.5
        ):
            thread_shaping_bonus += 0.14

        now_on_ramp = ego.lane_index[:2] in (("j", "k"), ("k", "b")) or (
            ego.lane_index[:2] == ("b", "c")
            and ego.lane_index[2] >= self.scenario_meta.get("lanes_count", 3)
        )
        merge_bonus = 0.0
        if self.prev_on_ramp and not now_on_ramp:
            merge_bonus = 4.0
        elif now_on_ramp and ego.lane_index[:2] == ("b", "c"):
            merge_bonus = -0.18
        self.prev_on_ramp = now_on_ramp

        # 5. Potential-Based Risk Shaping (wider 0.35 deadzone so close gap-threading isn't penalized)
        effective_risk = max(0.0, max_risk - 0.35) / 0.65
        potential_diff = 0.30 * (self.prev_risk - 0.96 * max_risk)
        risk_penalty = -0.55 * (effective_risk**2) + potential_diff
        self.prev_risk = max_risk

        comfort_penalty = 0.0
        if act_int in (ACTION_LANE_LEFT, ACTION_LANE_RIGHT):
            if not pre_front_blocked:
                comfort_penalty -= 0.02
            if self.step_count - self.last_lane_change_step <= 3:
                comfort_penalty -= 0.06
            self.last_lane_change_step = self.step_count

        # 6. Goal / Route Completion Bonus
        terminal_bonus = self.completion_bonus if (goal_reached or truncated) else 0.0

        total_step_reward = float(
            progress_reward
            + loiter_term
            + overtake_term
            + thread_shaping_bonus
            + merge_bonus
            + risk_penalty
            + comfort_penalty
            + terminal_bonus
        )

        info.update(
            self._build_step_info(
                ego=ego,
                risk_level=max_risk,
                min_ttc=min_ttc,
                crashed=False,
                goal_reached=bool(goal_reached or truncated),
            )
        )
        return obs, total_step_reward, terminated, truncated, info

    def _build_step_info(
        self,
        ego: Vehicle,
        risk_level: float,
        min_ttc: float,
        crashed: bool,
        goal_reached: bool,
    ) -> dict[str, Any]:
        mean_spd = float(np.mean(self.ep_speeds)) if self.ep_speeds else float(ego.speed)
        high_spd_ratio = (
            float(np.mean([1.0 if s >= 24.5 else 0.0 for s in self.ep_speeds])) * 100.0
            if self.ep_speeds
            else 0.0
        )
        mean_ttc = (
            float(np.mean(self.ep_ttc_samples)) if self.ep_ttc_samples else 15.0
        )
        return {
            "scenario": self.scenario_meta.get("scenario", "straight_highway"),
            "risk_level": float(risk_level),
            "crashed": bool(crashed),
            "is_success": bool(goal_reached and not crashed),
            "ego_speed": float(ego.speed),
            "mean_speed": mean_spd,
            "high_speed_ratio": high_spd_ratio,
            "distance_traveled": float(self.ep_distance_traveled),
            "overtakes": len(self.overtaken_vehicle_ids),
            "passed_by": len(self.passed_by_vehicle_ids),
            "net_overtakes": len(self.overtaken_vehicle_ids) - len(self.passed_by_vehicle_ids),
            "lane_changes": int(self.ep_lane_changes),
            "shield_interventions": int(self.ep_shield_interventions),
            "min_ttc": float(min(self.ep_min_ttc, min_ttc)),
            "mean_ttc": mean_ttc,
        }


class MaskableVecFrameStack(VecFrameStack):
    """
    VecFrameStack subclass that explicitly exposes `action_masks()` so
    MaskablePPO and evaluation loops work reliably across sb3-contrib versions.
    """

    def action_masks(self) -> np.ndarray:
        return np.stack(self.venv.env_method("action_masks"))


class DrivingMetricsTensorboardCallback(BaseCallback):
    """
    Logs real driving behavior metrics (mean speed, high-speed ratio, total distance,
    net overtakes, crash rate, and completion rate) to TensorBoard during training so
    we never rely on episode length or raw reward alone.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if done and isinstance(info, dict):
                self.logger.record_mean("driving/mean_speed_ms", info.get("mean_speed", 0.0))
                self.logger.record_mean(
                    "driving/high_speed_ratio_pct", info.get("high_speed_ratio", 0.0)
                )
                self.logger.record_mean(
                    "driving/distance_traveled_m", info.get("distance_traveled", 0.0)
                )
                self.logger.record_mean("driving/overtakes_count", info.get("overtakes", 0))
                self.logger.record_mean(
                    "driving/net_overtakes", info.get("net_overtakes", 0)
                )
                self.logger.record_mean(
                    "driving/crash_rate", 1.0 if info.get("crashed", False) else 0.0
                )
                self.logger.record_mean(
                    "driving/success_rate", 1.0 if info.get("is_success", False) else 0.0
                )
        return True


class MaskableBestAndCheckpointCallback(BaseCallback):
    """
    Periodically evaluates the MaskablePPO policy (with `action_masks`) across all
    4 driving scenarios, saves `best_highway_maskableppo.zip` whenever a new best
    mean evaluation reward is achieved, and saves periodic checkpoints every `save_freq`
    timesteps under `./checkpoints/`.
    """

    def __init__(
        self,
        eval_freq: int = EVAL_FREQ_STEPS,
        save_freq: int = CHECKPOINT_FREQ_STEPS,
        best_model_path: str = BEST_MODEL_PATH,
        checkpoint_dir: str = CHECKPOINT_DIR,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.save_freq = save_freq
        self.best_model_path = best_model_path
        self.checkpoint_dir = checkpoint_dir
        self.next_eval_step = eval_freq
        self.next_save_step = save_freq
        self.best_mean_reward = -float("inf")

    def _init_callback(self) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        # Align thresholds when resuming from a nonzero timestep
        while self.next_eval_step <= self.num_timesteps:
            self.next_eval_step += self.eval_freq
        while self.next_save_step <= self.num_timesteps:
            self.next_save_step += self.save_freq
        # When resuming, establish a baseline reward so an early degraded policy
        # never overwrites the pre-existing best_highway_maskableppo.zip!
        if self.num_timesteps > 0:
            base_rew, base_succ, base_spd, base_ovt = self._run_quick_eval()
            self.best_mean_reward = base_rew
            if self.verbose:
                print(
                    f"[Resume Baseline @ {self.num_timesteps} steps] "
                    f"Rew: {base_rew:.1f} | Succ: {base_succ:.0f}% | "
                    f"Spd: {base_spd:.1f} m/s | NetOvt: {base_ovt:+.1f} "
                    f"(new BestModel must beat {base_rew:.1f})"
                )

    def _run_quick_eval(self) -> tuple[float, float, float, float]:
        rewards, successes, speeds, net_ovts = [], [], [], []
        for scenario in SCENARIO_TYPES:
            eval_env = make_vec_env(
                make_env,
                n_envs=1,
                vec_env_cls=DummyVecEnv,
                env_kwargs={"render_mode": None, "fixed_scenario": scenario},
            )
            eval_env = MaskableVecFrameStack(eval_env, n_stack=FRAME_STACK)
            obs = eval_env.reset()
            done = False
            ep_rew = 0.0
            last_info: dict[str, Any] = {}
            try:
                while not done:
                    masks = eval_env.action_masks()
                    action, _ = self.model.predict(
                        obs, deterministic=True, action_masks=masks
                    )
                    obs, rew, dones, infos = eval_env.step(action)
                    ep_rew += float(rew[0])
                    done = bool(dones[0])
                    if infos:
                        last_info = infos[0]
            finally:
                eval_env.close()
            rewards.append(ep_rew)
            successes.append(1.0 if last_info.get("is_success", False) else 0.0)
            speeds.append(float(last_info.get("mean_speed", 0.0)))
            net_ovts.append(float(last_info.get("net_overtakes", 0)))

        return (
            float(np.mean(rewards)),
            float(np.mean(successes)) * 100.0,
            float(np.mean(speeds)),
            float(np.mean(net_ovts)),
        )

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_save_step:
            ckpt_path = os.path.join(
                self.checkpoint_dir, f"maskableppo_{self.num_timesteps}"
            )
            self.model.save(ckpt_path)
            if self.verbose:
                print(f"[Checkpoint] Saved backup at {ckpt_path}.zip")
            while self.next_save_step <= self.num_timesteps:
                self.next_save_step += self.save_freq

        if self.num_timesteps >= self.next_eval_step:
            mean_rew, succ_pct, mean_spd, mean_ovt = self._run_quick_eval()
            self.logger.record("eval/mean_reward", mean_rew)
            self.logger.record("eval/success_rate_pct", succ_pct)
            self.logger.record("eval/mean_speed_ms", mean_spd)
            self.logger.record("eval/net_overtakes", mean_ovt)
            if self.verbose:
                print(
                    f"[Eval @ {self.num_timesteps} steps] "
                    f"Rew: {mean_rew:.1f} | Succ: {succ_pct:.0f}% | "
                    f"Spd: {mean_spd:.1f} m/s | NetOvt: {mean_ovt:+.1f}"
                )
            if mean_rew > self.best_mean_reward:
                self.best_mean_reward = mean_rew
                self.model.save(self.best_model_path)
                if self.verbose:
                    print(
                        f"[BestModel] New best reward {mean_rew:.1f} -> "
                        f"saved {self.best_model_path}.zip"
                    )
            while self.next_eval_step <= self.num_timesteps:
                self.next_eval_step += self.eval_freq

        return True


# ==========================================
# Environment Factory, Training & Evaluation
# ==========================================
def make_env(
    render_mode: str | None = None,
    env_config: dict[str, Any] | None = None,
    fixed_scenario: str | None = None,
) -> gym.Env:
    cfg = dict(BASE_ENV_CONFIG)
    if env_config is not None:
        cfg.update(env_config)
    env = gym.make("highway-v0", config=cfg, render_mode=render_mode)
    env = RiskAwareRewardWrapper(env, fixed_scenario=fixed_scenario)
    return env


def cosine_lr_schedule(initial_lr: float = 3e-4, min_lr: float = 4e-5):
    def _schedule(progress_remaining: float) -> float:
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * (1.0 - progress_remaining)))
        return float(min_lr + (initial_lr - min_lr) * cosine_decay)

    return _schedule


def train_model(
    model_path: str = MODEL_PATH,
    total_timesteps: int = TOTAL_TIMESTEPS,
    n_envs: int = N_TRAIN_ENVS,
    tensorboard_log: str = TENSORBOARD_LOG_DIR,
    resume: bool = RESUME_TRAINING,
) -> None:
    print(
        f"Start training Multi-Scenario Frenet MaskablePPO "
        f"(timesteps={total_timesteps}, n_envs={n_envs}, n_stack={FRAME_STACK}, resume={resume})..."
    )
    train_env = make_vec_env(
        make_env,
        n_envs=n_envs,
        vec_env_cls=DummyVecEnv,
        env_kwargs={"render_mode": None, "fixed_scenario": None},
    )
    train_env = MaskableVecFrameStack(train_env, n_stack=FRAME_STACK)

    if resume and os.path.exists(f"{model_path}.zip"):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        backup_path = os.path.join(
            CHECKPOINT_DIR, f"{os.path.basename(model_path)}_pre_resume_backup.zip"
        )
        if not os.path.exists(backup_path):
            shutil.copy2(f"{model_path}.zip", backup_path)
            print(f"[Safety Backup] Copied original weights to {backup_path}")

        print(f"Resuming training from existing checkpoint: {model_path}.zip ...")
        resume_lr = cosine_lr_schedule(2.0e-4, 4e-5)
        model = MaskablePPO.load(
            model_path,
            env=train_env,
            device="cpu",
            tensorboard_log=tensorboard_log,
            custom_objects={"learning_rate": resume_lr, "lr_schedule": resume_lr},
        )
        # Boost entropy coefficient slightly on resume so the policy actively explores
        # the newly unlocked tight-gap ('thread-the-needle') overtaking actions
        model.ent_coef = 0.022
        reset_num_timesteps = False
    else:
        model = MaskablePPO(
            policy="MlpPolicy",
            env=train_env,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            learning_rate=cosine_lr_schedule(3e-4, 4e-5),
            n_steps=512,
            batch_size=128,
            n_epochs=10,
            gamma=0.96,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.012,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log=tensorboard_log,
        )
        reset_num_timesteps = True

    try:
        callbacks = CallbackList(
            [
                DrivingMetricsTensorboardCallback(),
                MaskableBestAndCheckpointCallback(
                    eval_freq=EVAL_FREQ_STEPS,
                    save_freq=CHECKPOINT_FREQ_STEPS,
                    best_model_path=BEST_MODEL_PATH,
                    checkpoint_dir=CHECKPOINT_DIR,
                ),
            ]
        )
        model.learn(
            total_timesteps=total_timesteps,
            tb_log_name=TB_LOG_NAME,
            callback=callbacks,
            reset_num_timesteps=reset_num_timesteps,
        )
        # Never blindly overwrite best_highway_maskableppo.zip with the final noisy weights
        final_save_path = (
            MODEL_PATH if os.path.basename(model_path) == BEST_MODEL_PATH else model_path
        )
        model.save(final_save_path)
        print(
            f"Final model saved at {final_save_path}.zip "
            f"(Best model protected at {BEST_MODEL_PATH}.zip)"
        )
    finally:
        train_env.close()


def evaluate_model(
    model_path: str = MODEL_PATH,
    episodes_per_scenario: int = EVAL_EPISODES_PER_SCENARIO,
    render: bool = EVAL_RENDER,
) -> dict[str, dict[str, float]]:
    print("\nStart Multi-Scenario 8-Dimensional Evaluation...")

    if not os.path.exists(f"{model_path}.zip"):
        print(f"Error: Cannot find {model_path}.zip. Please train the model first!")
        return {}

    print(f"Loading MaskablePPO model from {model_path}.zip ...")
    model = MaskablePPO.load(model_path, device="cpu")
    render_mode = "human" if render else None

    summary_by_scenario: dict[str, dict[str, float]] = {}

    for scenario in SCENARIO_TYPES:
        eval_env = make_vec_env(
            make_env,
            n_envs=1,
            vec_env_cls=DummyVecEnv,
            env_kwargs={"render_mode": render_mode, "fixed_scenario": scenario},
        )
        eval_env = MaskableVecFrameStack(eval_env, n_stack=FRAME_STACK)
        obs = eval_env.reset()

        ep_rewards, ep_lengths, ep_speeds, ep_high_spd = [], [], [], []
        ep_dists, ep_overtakes, ep_net_ovt, ep_lcs, ep_min_ttcs = [], [], [], [], []
        crashes = 0
        successes = 0

        try:
            for ep in range(episodes_per_scenario):
                done = False
                total_reward = 0.0
                ep_len = 0
                last_info: dict[str, Any] = {}

                while not done:
                    action_masks = eval_env.action_masks()
                    action, _ = model.predict(
                        obs,
                        deterministic=True,
                        action_masks=action_masks,
                    )
                    obs, rewards, dones, infos = eval_env.step(action)
                    total_reward += float(rewards[0])
                    ep_len += 1
                    done = bool(dones[0])
                    if infos:
                        last_info = infos[0]

                    if render:
                        eval_env.render()
                        if pygame.get_init():
                            pygame.event.pump()
                        time.sleep(0.03)

                crashed = bool(last_info.get("crashed", False))
                success = bool(last_info.get("is_success", not crashed))
                if crashed:
                    crashes += 1
                if success:
                    successes += 1

                mean_spd = float(last_info.get("mean_speed", 0.0))
                high_spd = float(last_info.get("high_speed_ratio", 0.0))
                dist_m = float(last_info.get("distance_traveled", 0.0))
                ovt = int(last_info.get("overtakes", 0))
                net_ovt = int(last_info.get("net_overtakes", 0))
                lcs = int(last_info.get("lane_changes", 0))
                m_ttc = float(last_info.get("min_ttc", 99.0))

                ep_rewards.append(total_reward)
                ep_lengths.append(ep_len)
                ep_speeds.append(mean_spd)
                ep_high_spd.append(high_spd)
                ep_dists.append(dist_m)
                ep_overtakes.append(ovt)
                ep_net_ovt.append(net_ovt)
                ep_lcs.append(lcs)
                ep_min_ttcs.append(m_ttc)

                print(
                    f"[{scenario:16s}] Ep {ep + 1:02d}/{episodes_per_scenario} | "
                    f"Len: {ep_len:3d} | Rew: {total_reward:6.1f} | "
                    f"Spd: {mean_spd:4.1f} m/s ({high_spd:4.0f}% high) | "
                    f"Dist: {dist_m:6.1f}m | Ovt: +{ovt:2d} (net {net_ovt:+2d}) | "
                    f"LC: {lcs:2d} | Crash: {crashed}"
                )
        finally:
            eval_env.close()

        summary_by_scenario[scenario] = {
            "success_rate": successes / episodes_per_scenario * 100.0,
            "crash_rate": crashes / episodes_per_scenario * 100.0,
            "mean_reward": float(np.mean(ep_rewards)),
            "mean_length": float(np.mean(ep_lengths)),
            "mean_speed": float(np.mean(ep_speeds)),
            "high_speed_ratio": float(np.mean(ep_high_spd)),
            "mean_distance": float(np.mean(ep_dists)),
            "mean_overtakes": float(np.mean(ep_overtakes)),
            "mean_net_overtakes": float(np.mean(ep_net_ovt)),
            "mean_lane_changes": float(np.mean(ep_lcs)),
            "mean_min_ttc": float(np.mean(ep_min_ttcs)),
        }

    print("\n" + "=" * 96)
    print(
        f"{'Scenario':18s} | {'Succ%':>6s} | {'Crash%':>6s} | {'Speed(m/s)':>10s} | "
        f"{'HighSpd%':>8s} | {'Dist(m)':>8s} | {'Overtakes':>9s} | {'NetOvt':>7s} | {'Reward':>7s}"
    )
    print("-" * 96)
    for scen, stats in summary_by_scenario.items():
        print(
            f"{scen:18s} | {stats['success_rate']:5.1f}% | {stats['crash_rate']:5.1f}% | "
            f"{stats['mean_speed']:10.2f} | {stats['high_speed_ratio']:7.1f}% | "
            f"{stats['mean_distance']:8.1f} | {stats['mean_overtakes']:9.2f} | "
            f"{stats['mean_net_overtakes']:+7.2f} | {stats['mean_reward']:7.1f}"
        )
    print("=" * 96)
    return summary_by_scenario


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train or evaluate Multi-Scenario Frenet MaskablePPO in HighwayEnv."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Force training mode regardless of TRAIN_MODE constant.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=RESUME_TRAINING,
        help="Resume training from existing highway_pomdp_maskableppo.zip weights.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and only run multi-scenario evaluation.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Total training timesteps.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=N_TRAIN_ENVS,
        help="Number of parallel training environments.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=MODEL_PATH,
        help="Model path (without .zip) to save/load for training or evaluation.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        default=EVAL_RENDER,
        help="Enable GUI window rendering during evaluation.",
    )
    args = parser.parse_args()

    should_train = (TRAIN_MODE or args.train or args.resume) and not args.eval_only
    if should_train:
        train_model(
            model_path=args.model_path,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            resume=args.resume,
        )

    evaluate_model(model_path=args.model_path, render=args.render)
