"""Subprocess vectorized environment for DoomEnv / MapPoolEnv.

ViZDoom incurs a ~50x slowdown when multiple DoomGame instances live in the same
process on Windows. Running each MapPoolEnv + RewardTracker in its own worker
process eliminates contention and parallelizes sensors, rewards, and resets.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from typing import Sequence

import numpy as np

from training.map_sampler import MapEntry, MapPoolEnv, MapSampler
from training.rewards import PRIV_FEATURE_DIM, RewardConfig, RewardTracker, extract_privileged_features


def _strip_obs(obs: dict, keep_pixels: bool) -> dict:
    if keep_pixels:
        return obs
    return {
        "vitals": obs["vitals"],
        "rays": obs["rays"],
        "visible_entities": obs["visible_entities"],
    }


def _worker(
    conn,
    entries: list[MapEntry],
    stage: str,
    episodes_per_map: int,
    tick_override: int | None,
    reward_cfg: RewardConfig,
    seed: int,
    keep_pixels: bool,
) -> None:
    try:
        sampler = MapSampler(entries, allowed_split="train", stage=stage, seed=seed)
        env = MapPoolEnv(
            sampler,
            episodes_per_map=episodes_per_map,
            render_buffers=False,
            episode_ticks_override=tick_override,
            seed=seed + 1000,
        )
        tracker = RewardTracker(reward_cfg)

        def _priv_vec(priv: dict) -> np.ndarray:
            return extract_privileged_features(
                priv,
                spawn_x=tracker.spawn_x,
                spawn_y=tracker.spawn_y,
                spawn_angle_deg=tracker.spawn_angle_deg,
                cells_visited=tracker.cells_visited,
                doors_opened=tracker.doors_opened,
            )

        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                ep_seed = data
                obs, _info = env.reset(seed=ep_seed)
                priv = env.privileged_state()
                tracker.reset(priv)
                conn.send((_strip_obs(obs, keep_pixels), _priv_vec(priv)))
            elif cmd == "step":
                obs, _r, terminated, truncated, _info = env.step(data)
                priv = env.privileged_state()
                reward, components = tracker.step(priv)
                priv_vec = _priv_vec(priv)
                done = bool(terminated or truncated)
                ep_summary = None
                if done:
                    ep_summary = {
                        "terminated": bool(terminated),
                        "truncated": bool(truncated and not terminated),
                        "exit": bool(priv.get("exit_reached", False)),
                        "dead": bool(priv.get("dead", False)),
                        "kills": int(priv.get("kills", 0)),
                        "keys": int(np.sum(np.asarray(priv.get("keys", np.zeros(6))) > 0.5)),
                        "doors": tracker.doors_opened,
                        "locked_doors": tracker.locked_doors_opened,
                        "cells": tracker.cells_visited,
                        "terminal_obs": _strip_obs(obs, keep_pixels) if (truncated and not terminated) else None,
                        "terminal_priv": priv_vec if (truncated and not terminated) else None,
                    }
                    obs, _ = env.reset()
                    priv_new = env.privileged_state()
                    tracker.reset(priv_new)
                    priv_vec = _priv_vec(priv_new)
                conn.send((_strip_obs(obs, keep_pixels), priv_vec, reward, components, done, ep_summary))
            elif cmd == "set_stage":
                env.sampler.set_stage(data)
                conn.send(True)
            elif cmd == "close":
                env.close()
                conn.send(True)
                break
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class SubprocMapVecEnv:
    """Vectorized environment running each MapPoolEnv in a dedicated process."""

    def __init__(
        self,
        entries: Sequence[MapEntry],
        num_envs: int,
        *,
        stage: str = "all",
        episodes_per_map: int = 4,
        tick_override: int | None = None,
        reward_config: RewardConfig | None = None,
        seed: int = 42,
        keep_pixels: bool = False,
    ):
        self.num_envs = num_envs
        self.closed = False
        ctx = mp.get_context("spawn")
        self._remotes, self._work_remotes = zip(*[ctx.Pipe() for _ in range(num_envs)])
        cfg = reward_config or RewardConfig()
        entry_list = list(entries)

        # Prevent OpenBLAS/OMP thread oversubscription & memory exhaustion in worker processes
        thread_keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        saved_env = {k: os.environ.get(k) for k in thread_keys}
        for k in thread_keys:
            os.environ[k] = "1"

        self._procs = []
        try:
            for i, work_remote in enumerate(self._work_remotes):
                p = ctx.Process(
                    target=_worker,
                    args=(work_remote, entry_list, stage, episodes_per_map, tick_override, cfg, seed + i, keep_pixels),
                    daemon=True,
                )
                p.start()
                work_remote.close()
                self._procs.append(p)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def reset(self, base_seed: int = 0) -> tuple[list[dict], np.ndarray]:
        for i, remote in enumerate(self._remotes):
            remote.send(("reset", base_seed + i))
        obs_list = []
        priv_list = []
        for remote in self._remotes:
            res = remote.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(f"Worker reset error:\n{res[1]}")
            obs, priv = res
            obs_list.append(obs)
            priv_list.append(priv)
        return obs_list, np.stack(priv_list).astype(np.float32)

    def step(self, actions: np.ndarray):
        for remote, act in zip(self._remotes, actions):
            remote.send(("step", act))
        obs_list, priv_list, rewards, comps, dones, summaries = [], [], [], [], [], []
        for remote in self._remotes:
            res = remote.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(f"Worker step error:\n{res[1]}")
            obs, priv_vec, rew, comp, done, ep_sum = res
            obs_list.append(obs)
            priv_list.append(priv_vec)
            rewards.append(rew)
            comps.append(comp)
            dones.append(done)
            summaries.append(ep_sum)
        return (
            obs_list,
            np.stack(priv_list).astype(np.float32),
            np.array(rewards, dtype=np.float32),
            comps,
            np.array(dones, dtype=bool),
            summaries,
        )

    def set_stage(self, stage: str) -> None:
        for remote in self._remotes:
            remote.send(("set_stage", stage))
        for remote in self._remotes:
            remote.recv()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
                remote.recv()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
