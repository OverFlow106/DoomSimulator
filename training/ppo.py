"""Recurrent PPO implementation for DOOM agent.

Custom implementation with:
  - Separate episode_starts (GRU/memory/prev_action reset) vs terminated/truncated (GAE)
  - Optional asymmetric PrivilegedCritic (training-only)
  - Sequence minibatches with truncated BPTT chunking
  - GAE, clipped policy & value losses, entropy bonus, gradient clipping
  - Per-component reward logging
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from submission.model import (
    DoomPolicy,
    NUM_BUTTONS,
    entropy_action,
    log_prob_action,
    preprocess_obs_batch,
    sample_action,
)
from training.critic import (
    MemoryAuxHead,
    PRIV_FEATURE_DIM,
    PrivilegedCritic,
    extract_privileged_features,
)
from training.rewards import RewardConfig, RewardTracker


@dataclass
class PPOConfig:
    """PPO hyperparameters."""
    num_steps: int = 256
    num_envs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95

    num_epochs: int = 4
    num_minibatches: int = 4
    clip_eps: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5

    learning_rate: float = 3e-4
    lr_schedule: str = "linear"
    total_timesteps: int = 2_000_000
    anneal_entropy: bool = True

    chunk_length: int = 16
    use_asymmetric_critic: bool = True
    reward_config: RewardConfig | None = None

    log_interval: int = 1
    save_interval: int = 10
    device: str = "auto"


class RolloutBuffer:
    """Stores rollout trajectories for recurrent PPO."""

    def __init__(self, num_steps: int, num_envs: int, device: str | torch.device = "cpu"):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device

        self.obs_ray_distance = torch.zeros(num_steps, num_envs, 64, device=device)
        self.obs_ray_hit_type = torch.zeros(num_steps, num_envs, 64, dtype=torch.long, device=device)
        self.obs_entity_features = torch.zeros(num_steps, num_envs, 32, 5, device=device)
        self.obs_entity_type = torch.zeros(num_steps, num_envs, 32, dtype=torch.long, device=device)
        self.obs_entity_mask = torch.zeros(num_steps, num_envs, 32, device=device)
        self.obs_vitals = torch.zeros(num_steps, num_envs, 17, device=device)

        self.priv_features = torch.zeros(num_steps, num_envs, PRIV_FEATURE_DIM, device=device)
        self.prev_actions = torch.zeros(num_steps, num_envs, NUM_BUTTONS, device=device)

        self.actions_move = torch.zeros(num_steps, num_envs, dtype=torch.long, device=device)
        self.actions_strafe = torch.zeros(num_steps, num_envs, dtype=torch.long, device=device)
        self.actions_turn = torch.zeros(num_steps, num_envs, dtype=torch.long, device=device)
        self.actions_binary = torch.zeros(num_steps, num_envs, 3, dtype=torch.long, device=device)
        self.buttons = torch.zeros(num_steps, num_envs, NUM_BUTTONS, dtype=torch.long, device=device)

        self.log_probs = torch.zeros(num_steps, num_envs, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, device=device)
        self.values = torch.zeros(num_steps, num_envs, device=device)

        # episode_starts[t] = True iff step t is the first step of an episode (resets recurrent state)
        self.episode_starts = torch.zeros(num_steps, num_envs, dtype=torch.bool, device=device)
        # terminated[t] = True iff step t ended via death or exit (zero future value)
        self.terminated = torch.zeros(num_steps, num_envs, dtype=torch.bool, device=device)
        # truncated[t] = True iff step t hit tick cap (bootstrap terminal value, cut GAE across boundary)
        self.truncated = torch.zeros(num_steps, num_envs, dtype=torch.bool, device=device)
        self.terminal_bootstrap_values = torch.zeros(num_steps, num_envs, device=device)

        self.hidden_states: list[torch.Tensor | None] = [None] * num_steps
        self.memory_states: list[torch.Tensor | None] = [None] * num_steps

        self._advantages: torch.Tensor | None = None
        self._returns: torch.Tensor | None = None

    def store_obs(self, step: int, obs_batch: dict) -> None:
        self.obs_ray_distance[step] = obs_batch["ray_distance"]
        self.obs_ray_hit_type[step] = obs_batch["ray_hit_type"]
        self.obs_entity_features[step] = obs_batch["entity_features"]
        self.obs_entity_type[step] = obs_batch["entity_type"]
        self.obs_entity_mask[step] = obs_batch["entity_mask"]
        self.obs_vitals[step] = obs_batch["vitals"]

    def get_obs_seq(self, env_indices: torch.Tensor, time_indices: torch.Tensor) -> dict:
        return {
            "ray_distance": self.obs_ray_distance[time_indices, env_indices],
            "ray_hit_type": self.obs_ray_hit_type[time_indices, env_indices],
            "entity_features": self.obs_entity_features[time_indices, env_indices],
            "entity_type": self.obs_entity_type[time_indices, env_indices],
            "entity_mask": self.obs_entity_mask[time_indices, env_indices],
            "vitals": self.obs_vitals[time_indices, env_indices],
        }


def compute_gae(
    rewards: torch.Tensor,                    # (T, B)
    values: torch.Tensor,                     # (T, B)
    terminated: torch.Tensor,                 # (T, B) bool
    truncated: torch.Tensor,                  # (T, B) bool
    terminal_bootstrap_values: torch.Tensor,  # (T, B)
    next_value: torch.Tensor,                 # (B,)
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns handling both termination and truncation."""
    T, B = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(B, device=rewards.device)

    ended = terminated | truncated
    for t in reversed(range(T)):
        raw_next = next_value if t == T - 1 else values[t + 1]
        # On truncation, bootstrap with terminal observation value; on termination, 0; otherwise next step value
        boot_val = torch.where(
            terminated[t],
            torch.zeros_like(raw_next),
            torch.where(truncated[t], terminal_bootstrap_values[t], raw_next),
        )
        not_ended = (~ended[t]).float()
        delta = rewards[t] + gamma * boot_val - values[t]
        last_gae = delta + gamma * gae_lambda * not_ended * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class PPOTrainer:
    """Recurrent PPO trainer for DoomPolicy (with optional asymmetric PrivilegedCritic)."""

    def __init__(self, policy: DoomPolicy, config: PPOConfig):
        self.policy = policy
        self.cfg = config

        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.policy = self.policy.to(self.device)

        self.asymmetric_critic: PrivilegedCritic | None = None
        self.aux_head: MemoryAuxHead | None = None
        params = list(self.policy.parameters())
        if config.use_asymmetric_critic:
            self.asymmetric_critic = PrivilegedCritic(gru_hidden=policy.gru_hidden_size).to(self.device)
            params += list(self.asymmetric_critic.parameters())
        if policy.use_memory:
            self.aux_head = MemoryAuxHead(gru_hidden=policy.gru_hidden_size).to(self.device)
            params += list(self.aux_head.parameters())

        self.optimizer = torch.optim.Adam(params, lr=config.learning_rate, eps=1e-5)
        self._all_params = params

        self.reward_config = config.reward_config or RewardConfig()
        self.global_step = 0
        self.update_count = 0
        self.start_time = time.time()

        # Persistent per-env episode accumulators across rollout boundaries
        B = config.num_envs
        self._ep_rewards = np.zeros(B, dtype=np.float64)
        self._ep_lengths = np.zeros(B, dtype=np.int64)
        self._ep_components: list[dict[str, float]] = [{} for _ in range(B)]

    def _compute_value(self, latent: torch.Tensor, obs_value: torch.Tensor, priv_t: torch.Tensor) -> torch.Tensor:
        if self.asymmetric_critic is not None:
            return self.asymmetric_critic(latent, priv_t)
        return obs_value

    def collect_rollout(
        self,
        envs,
        buffer: RolloutBuffer,
        obs_list: list[dict],
        hx: torch.Tensor,
        prev_actions: torch.Tensor,
        reward_trackers: list[RewardTracker],
        episode_starts: torch.Tensor,
        mem: torch.Tensor | None = None,
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict]:
        """Collect num_steps of experience across parallel envs (in-process, sequential)."""
        num_envs = self.cfg.num_envs
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        episode_exits: list[float] = []
        episode_deaths: list[float] = []
        episode_kills: list[int] = []
        episode_keys: list[int] = []
        episode_doors: list[int] = []
        episode_locked_doors: list[int] = []
        episode_cells: list[int] = []
        completed_components: dict[str, list[float]] = {}
        buffer.terminal_bootstrap_values.zero_()

        with torch.no_grad():
            for step in range(self.cfg.num_steps):
                obs_tensors = preprocess_obs_batch(obs_list, device=self.device)
                buffer.store_obs(step, obs_tensors)
                buffer.prev_actions[step] = prev_actions
                buffer.episode_starts[step] = episode_starts
                buffer.hidden_states[step] = hx.clone()
                buffer.memory_states[step] = mem.clone() if mem is not None else None

                # Build privileged features for current state (before step)
                priv_np = np.stack([
                    extract_privileged_features(
                        envs[i].privileged_state(),
                        spawn_x=reward_trackers[i].spawn_x,
                        spawn_y=reward_trackers[i].spawn_y,
                        spawn_angle_deg=reward_trackers[i].spawn_angle_deg,
                        cells_visited=reward_trackers[i].cells_visited,
                        doors_opened=reward_trackers[i].doors_opened,
                    )
                    for i in range(num_envs)
                ])
                priv_t = torch.as_tensor(priv_np, dtype=torch.float32, device=self.device)
                buffer.priv_features[step] = priv_t

                action_dist, obs_value, hx_new, mem_new, latent = self.policy(
                    obs_tensors, prev_actions, hx, done_mask=episode_starts, mem=mem, return_latent=True
                )
                buffer.values[step] = self._compute_value(latent, obs_value, priv_t)

                raw_actions, buttons = sample_action(action_dist, deterministic=False)
                buffer.actions_move[step] = raw_actions["move"]
                buffer.actions_strafe[step] = raw_actions["strafe"]
                buffer.actions_turn[step] = raw_actions["turn"]
                buffer.actions_binary[step] = raw_actions["binary"]
                buffer.buttons[step] = buttons
                buffer.log_probs[step] = log_prob_action(action_dist, raw_actions)

                hx = hx_new
                mem = mem_new

                new_obs_list: list[dict] = []
                next_episode_starts = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                step_terminated = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                step_truncated = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                next_prev_actions = buttons.float()

                for i in range(num_envs):
                    action_np = buttons[i].cpu().numpy().astype(np.int8)
                    obs, _default_r, terminated, truncated, _info = envs[i].step(action_np)
                    priv = envs[i].privileged_state()
                    reward, components = reward_trackers[i].step(priv)

                    buffer.rewards[step, i] = reward
                    self._ep_rewards[i] += reward
                    self._ep_lengths[i] += 1
                    for k, v in components.items():
                        self._ep_components[i][k] = self._ep_components[i].get(k, 0.0) + v

                    done = bool(terminated or truncated)
                    step_terminated[i] = bool(terminated)
                    step_truncated[i] = bool(truncated and not terminated)

                    if step_truncated[i]:
                        # Compute terminal observation bootstrap value using current policy state
                        term_obs_t = preprocess_obs_batch([obs], device=self.device)
                        term_priv_np = extract_privileged_features(
                            priv,
                            spawn_x=reward_trackers[i].spawn_x,
                            spawn_y=reward_trackers[i].spawn_y,
                            spawn_angle_deg=reward_trackers[i].spawn_angle_deg,
                            cells_visited=reward_trackers[i].cells_visited,
                            doors_opened=reward_trackers[i].doors_opened,
                        )
                        term_priv_t = torch.as_tensor(term_priv_np, dtype=torch.float32, device=self.device).unsqueeze(0)
                        _, term_obs_v, _, _, term_lat = self.policy(
                            term_obs_t,
                            next_prev_actions[i : i + 1],
                            hx[:, i : i + 1],
                            done_mask=torch.zeros(1, dtype=torch.bool, device=self.device),
                            mem=mem[i : i + 1] if mem is not None else None,
                            return_latent=True,
                        )
                        buffer.terminal_bootstrap_values[step, i] = self._compute_value(
                            term_lat, term_obs_v, term_priv_t
                        )[0]

                    if done:
                        episode_rewards.append(float(self._ep_rewards[i]))
                        episode_lengths.append(int(self._ep_lengths[i]))
                        episode_exits.append(1.0 if priv.get("exit_reached", False) else 0.0)
                        episode_deaths.append(1.0 if priv.get("dead", False) else 0.0)
                        episode_kills.append(int(priv.get("kills", 0)))
                        episode_keys.append(int(np.sum(np.asarray(priv.get("keys", np.zeros(6))) > 0.5)))
                        episode_doors.append(reward_trackers[i].doors_opened)
                        episode_locked_doors.append(reward_trackers[i].locked_doors_opened)
                        episode_cells.append(reward_trackers[i].cells_visited)
                        for k, v in self._ep_components[i].items():
                            completed_components.setdefault(k, []).append(v)

                        # Reset per-env episode tracking and previous action
                        self._ep_rewards[i] = 0.0
                        self._ep_lengths[i] = 0
                        self._ep_components[i] = {}
                        next_prev_actions[i] = 0.0
                        next_episode_starts[i] = True

                        obs, _info = envs[i].reset()
                        reward_trackers[i].reset(envs[i].privileged_state())

                    new_obs_list.append(obs)

                buffer.terminated[step] = step_terminated
                buffer.truncated[step] = step_truncated

                obs_list = new_obs_list
                prev_actions = next_prev_actions
                episode_starts = next_episode_starts
                self.global_step += num_envs

        # Bootstrap value for the state after the last step of the rollout
        with torch.no_grad():
            obs_tensors = preprocess_obs_batch(obs_list, device=self.device)
            priv_np = np.stack([
                extract_privileged_features(
                    envs[i].privileged_state(),
                    spawn_x=reward_trackers[i].spawn_x,
                    spawn_y=reward_trackers[i].spawn_y,
                    spawn_angle_deg=reward_trackers[i].spawn_angle_deg,
                    cells_visited=reward_trackers[i].cells_visited,
                    doors_opened=reward_trackers[i].doors_opened,
                )
                for i in range(num_envs)
            ])
            priv_t = torch.as_tensor(priv_np, dtype=torch.float32, device=self.device)
            _, next_obs_val, _, _, next_lat = self.policy(
                obs_tensors, prev_actions, hx, done_mask=episode_starts, mem=mem, return_latent=True
            )
            next_value = self._compute_value(next_lat, next_obs_val, priv_t)

        advantages, returns = compute_gae(
            buffer.rewards,
            buffer.values,
            buffer.terminated,
            buffer.truncated,
            buffer.terminal_bootstrap_values,
            next_value,
            self.cfg.gamma,
            self.cfg.gae_lambda,
        )
        buffer._advantages = advantages
        buffer._returns = returns

        episode_stats = {
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "episode_exits": episode_exits,
            "episode_deaths": episode_deaths,
            "episode_kills": episode_kills,
            "episode_keys": episode_keys,
            "episode_doors": episode_doors,
            "episode_locked_doors": episode_locked_doors,
            "episode_cells": episode_cells,
            "component_means": {k: float(np.mean(v)) for k, v in completed_components.items()} if completed_components else {},
        }
        return obs_list, hx, prev_actions, episode_starts, mem, episode_stats

    def collect_rollout_vec(
        self,
        vec_env,
        buffer: RolloutBuffer,
        obs_list: list[dict],
        priv_array: np.ndarray,
        hx: torch.Tensor,
        prev_actions: torch.Tensor,
        episode_starts: torch.Tensor,
        mem: torch.Tensor | None = None,
    ) -> tuple[list[dict], np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict]:
        """Collect num_steps of experience using SubprocMapVecEnv (workers handle rewards/resets)."""
        num_envs = self.cfg.num_envs
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        episode_exits: list[float] = []
        episode_deaths: list[float] = []
        episode_kills: list[int] = []
        episode_keys: list[int] = []
        episode_doors: list[int] = []
        episode_locked_doors: list[int] = []
        episode_cells: list[int] = []
        completed_components: dict[str, list[float]] = {}
        buffer.terminal_bootstrap_values.zero_()

        with torch.no_grad():
            for step in range(self.cfg.num_steps):
                obs_tensors = preprocess_obs_batch(obs_list, device=self.device)
                buffer.store_obs(step, obs_tensors)
                buffer.prev_actions[step] = prev_actions
                buffer.episode_starts[step] = episode_starts
                buffer.hidden_states[step] = hx.clone()
                buffer.memory_states[step] = mem.clone() if mem is not None else None

                priv_t = torch.as_tensor(priv_array, dtype=torch.float32, device=self.device)
                buffer.priv_features[step] = priv_t

                action_dist, obs_value, hx_new, mem_new, latent = self.policy(
                    obs_tensors, prev_actions, hx, done_mask=episode_starts, mem=mem, return_latent=True
                )
                buffer.values[step] = self._compute_value(latent, obs_value, priv_t)

                raw_actions, buttons = sample_action(action_dist, deterministic=False)
                buffer.actions_move[step] = raw_actions["move"]
                buffer.actions_strafe[step] = raw_actions["strafe"]
                buffer.actions_turn[step] = raw_actions["turn"]
                buffer.actions_binary[step] = raw_actions["binary"]
                buffer.buttons[step] = buttons
                buffer.log_probs[step] = log_prob_action(action_dist, raw_actions)

                hx = hx_new
                mem = mem_new

                # Send actions to all workers at once
                actions_np = buttons.cpu().numpy().astype(np.int8)
                new_obs_list, new_priv_array, rewards_np, comps_list, dones_np, summaries = vec_env.step(actions_np)

                buffer.rewards[step] = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)

                next_episode_starts = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                step_terminated = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                step_truncated = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
                next_prev_actions = buttons.float()

                for i in range(num_envs):
                    # Accumulate per-env episode stats
                    self._ep_rewards[i] += float(rewards_np[i])
                    self._ep_lengths[i] += 1
                    if comps_list[i]:
                        for k, v in comps_list[i].items():
                            self._ep_components[i][k] = self._ep_components[i].get(k, 0.0) + v

                    if dones_np[i]:
                        ep_sum = summaries[i]
                        is_terminated = ep_sum["terminated"] if ep_sum else True
                        is_truncated = ep_sum.get("truncated", False) if ep_sum else False

                        step_terminated[i] = is_terminated
                        step_truncated[i] = is_truncated and not is_terminated

                        if step_truncated[i] and ep_sum and ep_sum.get("terminal_obs") is not None:
                            # Bootstrap from terminal observation
                            term_obs_t = preprocess_obs_batch([ep_sum["terminal_obs"]], device=self.device)
                            term_priv_t = torch.as_tensor(
                                ep_sum["terminal_priv"], dtype=torch.float32, device=self.device
                            ).unsqueeze(0)
                            _, term_obs_v, _, _, term_lat = self.policy(
                                term_obs_t,
                                next_prev_actions[i : i + 1],
                                hx[:, i : i + 1],
                                done_mask=torch.zeros(1, dtype=torch.bool, device=self.device),
                                mem=mem[i : i + 1] if mem is not None else None,
                                return_latent=True,
                            )
                            buffer.terminal_bootstrap_values[step, i] = self._compute_value(
                                term_lat, term_obs_v, term_priv_t
                            )[0]

                        # Record completed episode stats
                        episode_rewards.append(float(self._ep_rewards[i]))
                        episode_lengths.append(int(self._ep_lengths[i]))
                        if ep_sum:
                            episode_exits.append(1.0 if ep_sum.get("exit", False) else 0.0)
                            episode_deaths.append(1.0 if ep_sum.get("dead", False) else 0.0)
                            episode_kills.append(int(ep_sum.get("kills", 0)))
                            episode_keys.append(int(ep_sum.get("keys", 0)))
                            episode_doors.append(int(ep_sum.get("doors", 0)))
                            episode_locked_doors.append(int(ep_sum.get("locked_doors", 0)))
                            episode_cells.append(int(ep_sum.get("cells", 0)))
                        else:
                            episode_exits.append(0.0)
                            episode_deaths.append(1.0)
                            episode_kills.append(0)
                            episode_keys.append(0)
                            episode_doors.append(0)
                            episode_locked_doors.append(0)
                            episode_cells.append(0)

                        for k, v in self._ep_components[i].items():
                            completed_components.setdefault(k, []).append(v)

                        self._ep_rewards[i] = 0.0
                        self._ep_lengths[i] = 0
                        self._ep_components[i] = {}
                        next_prev_actions[i] = 0.0
                        next_episode_starts[i] = True

                buffer.terminated[step] = step_terminated
                buffer.truncated[step] = step_truncated

                obs_list = new_obs_list
                priv_array = new_priv_array
                prev_actions = next_prev_actions
                episode_starts = next_episode_starts
                self.global_step += num_envs

        # Bootstrap value for state after last step
        with torch.no_grad():
            obs_tensors = preprocess_obs_batch(obs_list, device=self.device)
            priv_t = torch.as_tensor(priv_array, dtype=torch.float32, device=self.device)
            _, next_obs_val, _, _, next_lat = self.policy(
                obs_tensors, prev_actions, hx, done_mask=episode_starts, mem=mem, return_latent=True
            )
            next_value = self._compute_value(next_lat, next_obs_val, priv_t)

        advantages, returns = compute_gae(
            buffer.rewards,
            buffer.values,
            buffer.terminated,
            buffer.truncated,
            buffer.terminal_bootstrap_values,
            next_value,
            self.cfg.gamma,
            self.cfg.gae_lambda,
        )
        buffer._advantages = advantages
        buffer._returns = returns

        episode_stats = {
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "episode_exits": episode_exits,
            "episode_deaths": episode_deaths,
            "episode_kills": episode_kills,
            "episode_keys": episode_keys,
            "episode_doors": episode_doors,
            "episode_locked_doors": episode_locked_doors,
            "episode_cells": episode_cells,
            "component_means": {k: float(np.mean(v)) for k, v in completed_components.items()} if completed_components else {},
        }
        return obs_list, priv_array, hx, prev_actions, episode_starts, mem, episode_stats

    def update(self, buffer: RolloutBuffer) -> dict:
        """Run PPO update epochs over chunked recurrent sequences."""
        cfg = self.cfg
        T, B = cfg.num_steps, cfg.num_envs
        advantages = buffer._advantages
        returns = buffer._returns
        assert advantages is not None and returns is not None

        adv_flat = advantages.reshape(-1)
        advantages = (advantages - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        progress = min(1.0, self.global_step / max(1, cfg.total_timesteps))
        if cfg.lr_schedule == "linear":
            lr = cfg.learning_rate * max(1.0 - progress, 0.2)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

        ent_coef = cfg.ent_coef * max(1.0 - progress, 0.05) if cfg.anneal_entropy else cfg.ent_coef

        chunk_len = cfg.chunk_length
        assert T % chunk_len == 0, f"num_steps ({T}) must be divisible by chunk_length ({chunk_len})"
        num_chunks = T // chunk_len
        total_chunks = num_chunks * B
        mb_chunks_count = max(1, total_chunks // cfg.num_minibatches)

        def _chunk_view(x: torch.Tensor) -> torch.Tensor:
            rest = x.shape[2:]
            return x.reshape(num_chunks, chunk_len, B, *rest).transpose(1, 2).reshape(
                total_chunks, chunk_len, *rest
            )

        all_obs = {
            "ray_distance": _chunk_view(buffer.obs_ray_distance),
            "ray_hit_type": _chunk_view(buffer.obs_ray_hit_type),
            "entity_features": _chunk_view(buffer.obs_entity_features),
            "entity_type": _chunk_view(buffer.obs_entity_type),
            "entity_mask": _chunk_view(buffer.obs_entity_mask),
            "vitals": _chunk_view(buffer.obs_vitals),
        }
        all_prev = _chunk_view(buffer.prev_actions)
        all_ep_starts = _chunk_view(buffer.episode_starts)
        all_priv = _chunk_view(buffer.priv_features)
        all_old_lp = _chunk_view(buffer.log_probs)
        all_old_values = _chunk_view(buffer.values)
        all_adv = _chunk_view(advantages)
        all_ret = _chunk_view(returns)
        all_act_move = _chunk_view(buffer.actions_move)
        all_act_strafe = _chunk_view(buffer.actions_strafe)
        all_act_turn = _chunk_view(buffer.actions_turn)
        all_act_binary = _chunk_view(buffer.actions_binary)

        # Stack hidden states at each chunk start: (num_layers, num_chunks, B, H) -> (num_layers, total_chunks, H)
        all_hx = torch.stack([buffer.hidden_states[c * chunk_len] for c in range(num_chunks)], dim=1).reshape(
            self.policy.gru_layers, total_chunks, self.policy.gru_hidden_size
        ).detach()
        all_mem = (
            torch.stack([buffer.memory_states[c * chunk_len] for c in range(num_chunks)], dim=0)
            .reshape(total_chunks, self.policy.memory_slots, self.policy.memory_dim)
            .detach()
            if buffer.memory_states[0] is not None
            else None
        )

        # Keep metric accumulation on the training device. Calling .item() for
        # every minibatch forces CUDA to synchronize repeatedly and leaves the
        # GPU idle while Python collects the five scalar diagnostics.
        metric_sums = torch.zeros(5, dtype=torch.float32, device=self.device)
        n_updates = 0

        for _epoch in range(cfg.num_epochs):
            perm = torch.randperm(total_chunks, device=self.device)

            for mb_start in range(0, total_chunks, mb_chunks_count):
                mb_idx = perm[mb_start : min(mb_start + mb_chunks_count, total_chunks)]

                hx_init = all_hx[:, mb_idx]
                mem_init = all_mem[mb_idx] if all_mem is not None else None

                obs_seq = {k: v[mb_idx] for k, v in all_obs.items()}
                prev_act_seq = all_prev[mb_idx]
                ep_start_seq = all_ep_starts[mb_idx]
                priv_seq = all_priv[mb_idx]
                old_lp = all_old_lp[mb_idx]
                old_values = all_old_values[mb_idx]
                adv = all_adv[mb_idx]
                ret = all_ret[mb_idx]

                old_actions = {
                    "move": all_act_move[mb_idx],
                    "strafe": all_act_strafe[mb_idx],
                    "turn": all_act_turn[mb_idx],
                    "binary": all_act_binary[mb_idx],
                }

                action_dists, obs_values, _, _, latent_seq = self.policy.forward_sequence(
                    obs_seq, prev_act_seq, hx_init, ep_start_seq, mem=mem_init, return_latent=True
                )
                new_values = self._compute_value(latent_seq, obs_values, priv_seq)

                new_lp = log_prob_action(action_dists, old_actions)
                ent = entropy_action(action_dists)

                log_ratio = new_lp - old_lp
                ratio = torch.exp(log_ratio)
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if cfg.clip_vloss:
                    v_clipped = old_values + torch.clamp(new_values - old_values, -cfg.clip_eps, cfg.clip_eps)
                    vf_loss = 0.5 * torch.max((new_values - ret) ** 2, (v_clipped - ret) ** 2).mean()
                else:
                    vf_loss = 0.5 * ((new_values - ret) ** 2).mean()

                ent_loss = -ent.mean()
                loss = pg_loss + cfg.vf_coef * vf_loss + ent_coef * ent_loss
                if self.aux_head is not None:
                    loss = loss + 0.05 * self.aux_head.loss(latent_seq, priv_seq)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._all_params, cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    metric_sums += torch.stack(
                        (
                            pg_loss.detach(),
                            vf_loss.detach(),
                            ent.mean().detach(),
                            ((ratio - 1.0).abs() > cfg.clip_eps).float().mean(),
                            ((ratio - 1.0) - log_ratio).mean(),
                        )
                    )
                n_updates += 1

        self.update_count += 1
        mean_pg_loss, mean_vf_loss, mean_ent, mean_clipfrac, mean_approx_kl = (
            metric_sums.div(max(n_updates, 1)).cpu().tolist()
        )
        return {
            "policy_loss": mean_pg_loss,
            "value_loss": mean_vf_loss,
            "entropy": mean_ent,
            "clip_fraction": mean_clipfrac,
            "approx_kl": mean_approx_kl,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "entropy_coef": ent_coef,
            "global_step": self.global_step,
            "update": self.update_count,
            "sps": int(self.global_step / max(time.time() - self.start_time, 1e-3)),
        }

    def save_checkpoint(self, path: str, extra: dict | None = None) -> None:
        ckpt = {
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": int(self.global_step),
            "update_count": int(self.update_count),
            "config": {
                "ray_dim": self.policy.ray_dim,
                "entity_dim": self.policy.entity_dim,
                "vitals_dim": self.policy.vitals_dim,
                "gru_hidden_size": self.policy.gru_hidden_size,
                "gru_layers": self.policy.gru_layers,
                "use_memory": self.policy.use_memory,
                "memory_slots": self.policy.memory_slots,
                "memory_dim": self.policy.memory_dim,
            },
        }
        if self.asymmetric_critic is not None:
            ckpt["critic_state_dict"] = self.asymmetric_critic.state_dict()
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path)

    def save_submission_weights(
        self,
        path: str,
        *,
        deterministic: bool = False,
        metadata: dict | None = None,
    ) -> None:
        """Save plain-tensor weights_only=True-compatible submission checkpoint."""
        cpu_state = {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}
        payload = {
            "model_state_dict": cpu_state,
            "arch_version": 2,
            "ray_dim": int(self.policy.ray_dim),
            "entity_dim": int(self.policy.entity_dim),
            "vitals_dim": int(self.policy.vitals_dim),
            "gru_hidden_size": int(self.policy.gru_hidden_size),
            "gru_layers": int(self.policy.gru_layers),
            "use_memory": bool(self.policy.use_memory),
            "memory_slots": int(self.policy.memory_slots),
            "memory_dim": int(self.policy.memory_dim),
            "deterministic": bool(deterministic),
            "global_step": int(self.global_step),
        }
        if metadata:
            payload.update(metadata)
        torch.save(payload, path)
