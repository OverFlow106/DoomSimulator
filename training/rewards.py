"""Reward shaping for DoomAgent training.

Uses privileged state from env.privileged_state() during training only.
Logs each component separately for tuning on dev maps.

Public scoring categories (EVALUATION.md, in order of weight):
  1. Exit reached (largest, plus small health/time bonus)
  2. Progression (keycards, doors, locked doors)
  3. Exploration (unique areas visited)
  4. Combat & survival (kills, damage taken, death/early death)

Design notes:
  - Exit reward dominates to match the evaluator's weighting
  - Key pickup reward is high to incentivize key collection for locked doors
  - Exploration uses finer cells for denser reward signal
  - Forward velocity bonus encourages directed movement over spinning
  - Death penalty makes survival strictly preferred over early suicide
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PRIV_FEATURE_DIM = 18


def extract_privileged_features(
    priv: dict,
    *,
    spawn_x: float,
    spawn_y: float,
    spawn_angle_deg: float,
    cells_visited: int = 0,
    doors_opened: int = 0,
) -> np.ndarray:
    """Convert env.privileged_state() to a bounded, translation-invariant vector (18,)."""
    x = float(priv.get("x", 0.0))
    y = float(priv.get("y", 0.0))
    dx = max(-8.0, min(8.0, (x - spawn_x) / 1024.0))
    dy = max(-8.0, min(8.0, (y - spawn_y) / 1024.0))
    dist = min(8.0, math.hypot(dx, dy))

    rel_ang = math.radians(float(priv.get("angle", 0.0)) - spawn_angle_deg)
    ang_cos = math.cos(rel_ang)
    ang_sin = math.sin(rel_ang)

    health = max(0.0, min(2.0, float(priv.get("health", 100.0)) / 100.0))
    kills = min(5.0, float(priv.get("kills", 0)) / 10.0)
    damage = min(5.0, float(priv.get("damage_taken", 0.0)) / 100.0)
    items = min(5.0, float(priv.get("items", 0)) / 10.0)

    keys = np.asarray(priv.get("keys", np.zeros(6, dtype=np.float32)), dtype=np.float32)
    if keys.shape != (6,):
        keys = np.zeros(6, dtype=np.float32)

    cells_norm = min(5.0, float(cells_visited) / 25.0)
    doors_norm = min(3.0, float(doors_opened) / 5.0)
    ep_ticks = max(1, int(priv.get("episode_ticks", 2100)))
    tic_frac = max(0.0, min(1.0, float(priv.get("tic", 0)) / ep_ticks))

    return np.array(
        [
            dx, dy, dist,
            ang_cos, ang_sin,
            health, kills, damage, items,
            *keys.tolist(),
            cells_norm, doors_norm, tic_frac,
        ],
        dtype=np.float32,
    )


@dataclass
class RewardConfig:
    """Weights for each reward component. Exit-dominant, tuned on dev maps."""
    # Exit (highest priority)
    exit_reward: float = 10.0
    exit_health_bonus: float = 0.5
    exit_time_bonus: float = 1.0

    # Progression (each key and each door sector rewarded once per episode)
    key_pickup: float = 2.0
    door_open: float = 0.5
    locked_door_open: float = 2.0

    # Exploration (capped novelty over coarse cells)
    exploration_reward: float = 0.04
    exploration_cap: float = 2.5
    cell_size: float = 128.0

    # Combat & survival
    kill_reward: float = 0.5
    damage_penalty: float = -0.01

    # Death (strictly worse than timeout so agent never suicides)
    death_penalty: float = -5.0
    early_death_penalty: float = -2.0  # extra if died in first 25% of episode

    # Small net per-step time cost to discourage dithering
    time_cost: float = -0.002

    # Forward velocity bonus: reward directed movement (not spinning)
    forward_velocity_bonus: float = 0.002
    forward_vel_threshold: float = 3.0  # map units/tic above which bonus kicks in


class RewardTracker:
    """Track privileged state changes and compute shaped reward components."""

    def __init__(self, config: RewardConfig | None = None):
        self.cfg = config or RewardConfig()
        self.reset_state()

    def reset_state(self) -> None:
        self._prev_kills = 0
        self._prev_damage = 0.0
        self._prev_keys = np.zeros(6, dtype=np.float32)
        self._visited_cells: set[tuple[int, int]] = set()
        self._opened_doors: set[int] = set()
        self._opened_locked_doors: set[int] = set()
        self._initial_door_openings: np.ndarray | None = None
        self._total_exploration = 0.0
        self._step_count = 0
        self._episode_ticks = 2100
        self.spawn_x = 0.0
        self.spawn_y = 0.0
        self.spawn_angle_deg = 0.0

    def reset(self, priv: dict) -> None:
        """Call on env.reset() with the initial privileged_state()."""
        self.reset_state()
        self._prev_kills = int(priv.get("kills", 0))
        self._prev_damage = float(priv.get("damage_taken", 0.0))
        self._prev_keys = np.asarray(priv.get("keys", np.zeros(6)), dtype=np.float32).copy()
        self._episode_ticks = max(1, int(priv.get("episode_ticks", 2100)))

        self.spawn_x = float(priv.get("x", 0.0))
        self.spawn_y = float(priv.get("y", 0.0))
        self.spawn_angle_deg = float(priv.get("angle", 0.0))

        cell = (int(self.spawn_x // self.cfg.cell_size), int(self.spawn_y // self.cfg.cell_size))
        self._visited_cells.add(cell)

        floor = priv.get("sector_floor")
        ceil = priv.get("sector_ceiling")
        if floor is not None and ceil is not None:
            self._initial_door_openings = np.asarray(ceil) - np.asarray(floor)

    def step(self, priv: dict) -> tuple[float, dict[str, float]]:
        """Compute shaped reward from privileged state. Returns (total, components)."""
        cfg = self.cfg
        self._step_count += 1
        components: dict[str, float] = {}

        # ----- Exit -----
        if priv.get("exit_reached", False):
            components["exit"] = cfg.exit_reward
            health = max(0.0, float(priv.get("health", 0.0)))
            components["exit_health"] = cfg.exit_health_bonus * min(1.0, health / 200.0)
            tic = int(priv.get("tic", self._episode_ticks))
            time_frac = max(0.0, 1.0 - (tic / self._episode_ticks))
            components["exit_time"] = cfg.exit_time_bonus * time_frac
        else:
            components["exit"] = 0.0
            components["exit_health"] = 0.0
            components["exit_time"] = 0.0

        # ----- Death -----
        if priv.get("dead", False):
            components["death"] = cfg.death_penalty
            tic = int(priv.get("tic", 0))
            components["early_death"] = cfg.early_death_penalty if tic < self._episode_ticks * 0.25 else 0.0
        else:
            components["death"] = 0.0
            components["early_death"] = 0.0

        # ----- Keycards -----
        keys = np.asarray(priv.get("keys", np.zeros(6)), dtype=np.float32)
        new_keys = max(0, int(np.sum(keys > 0.5)) - int(np.sum(self._prev_keys > 0.5)))
        components["keys"] = cfg.key_pickup * new_keys
        self._prev_keys = keys.copy()

        # ----- Doors & locked doors (reward each door sector once when opened) -----
        door_r = 0.0
        locked_door_r = 0.0
        floor = priv.get("sector_floor")
        ceil = priv.get("sector_ceiling")
        door_lock = priv.get("door_lock")
        if floor is not None and ceil is not None and door_lock is not None:
            openings = np.asarray(ceil) - np.asarray(floor)
            locks = np.asarray(door_lock)
            if self._initial_door_openings is None or len(self._initial_door_openings) != len(openings):
                self._initial_door_openings = openings.copy()
            door_indices = np.flatnonzero(locks >= 0)
            for sid in door_indices:
                sid_i = int(sid)
                if sid_i in self._opened_doors:
                    continue
                init_open = float(self._initial_door_openings[sid_i])
                cur_open = float(openings[sid_i])
                # Closed door (< 56) opened substantially (> init + 16 or >= 56)
                if init_open < 56.0 and (cur_open >= 56.0 or cur_open > init_open + 16.0):
                    self._opened_doors.add(sid_i)
                    if int(locks[sid_i]) > 0:
                        self._opened_locked_doors.add(sid_i)
                        locked_door_r += cfg.locked_door_open
                    else:
                        door_r += cfg.door_open
        components["doors"] = door_r
        components["locked_doors"] = locked_door_r

        # ----- Kills & damage -----
        kills = int(priv.get("kills", 0))
        new_kills = max(0, kills - self._prev_kills)
        components["kills"] = cfg.kill_reward * new_kills
        self._prev_kills = kills

        damage = float(priv.get("damage_taken", 0.0))
        new_damage = max(0.0, damage - self._prev_damage)
        components["damage"] = cfg.damage_penalty * new_damage
        self._prev_damage = damage

        # ----- Exploration (capped) -----
        x, y = float(priv.get("x", 0.0)), float(priv.get("y", 0.0))
        cell = (int(x // self.cfg.cell_size), int(y // self.cfg.cell_size))
        if cell not in self._visited_cells:
            self._visited_cells.add(cell)
            if self._total_exploration < cfg.exploration_cap:
                exploration_r = min(cfg.exploration_reward, cfg.exploration_cap - self._total_exploration)
                components["exploration"] = exploration_r
                self._total_exploration += exploration_r
            else:
                components["exploration"] = 0.0
        else:
            components["exploration"] = 0.0

        # ----- Time cost -----
        components["time"] = cfg.time_cost

        # ----- Forward velocity bonus -----
        # Encourage the agent to actually move through the map, not spin in place.
        # Only grant when velocity is predominantly forward (not strafing in circles).
        vel_fwd = abs(float(priv.get("vel_forward", 0.0)))
        if vel_fwd > cfg.forward_vel_threshold and not priv.get("dead", False):
            components["forward_velocity"] = cfg.forward_velocity_bonus
        else:
            components["forward_velocity"] = 0.0

        total = float(sum(components.values()))
        return total, components

    @property
    def cells_visited(self) -> int:
        return len(self._visited_cells)

    @property
    def doors_opened(self) -> int:
        return len(self._opened_doors)

    @property
    def locked_doors_opened(self) -> int:
        return len(self._opened_locked_doors)
