#!/usr/bin/env python
"""Diagnostic & benchmarking helper for Gyatso's training pipeline.

Measures:
  1. Single-env and multi-env step/reset throughput (with render_buffers=False vs True)
  2. DoomAgent CPU (1-thread) and CUDA inference latency + memory footprint
  3. Checkpoint evaluation on specified maps (exit rate, keys, doors, kills, cells, USE edges)

Usage:
    python -m training.benchmark --map maps/two_rooms.wad --episodes 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from doom_env import action_space, make_env, observation_space
from submission.agent import DoomAgent
from training.rewards import RewardConfig, RewardTracker


def benchmark_env(wad: str, map_name: str = "MAP01", steps: int = 300) -> dict:
    results = {}
    for render in (False, True):
        t0 = time.perf_counter()
        env = make_env(wad, map_name, episode_ticks=2100, render_buffers=render)
        init_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        env.reset(seed=0)
        reset_ms = (time.perf_counter() - t1) * 1000.0

        action = np.zeros(9, dtype=np.int8)
        action[0] = 1
        t2 = time.perf_counter()
        for _ in range(steps):
            _, _, term, trunc, _ = env.step(action)
            if term or trunc:
                env.reset(seed=0)
        elapsed = time.perf_counter() - t2
        env.close()
        results[f"render_{render}"] = {
            "init_ms": round(init_ms, 1),
            "reset_ms": round(reset_ms, 1),
            "steps_per_sec": round(steps / max(1e-6, elapsed), 1),
        }
    return results


def evaluate_agent(
    wad: str,
    map_name: str = "MAP01",
    episodes: int = 5,
    device: str = "cpu",
    ticks: int = 2100,
    weights_path: Path | None = None,
) -> dict:
    env = make_env(wad, map_name, episode_ticks=ticks, render_buffers=False)
    t_init = time.perf_counter()
    agent = DoomAgent(observation_space(), action_space(), device, weights_path=weights_path)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    ep_metrics = []
    act_latencies_ms = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        agent.reset()
        tracker = RewardTracker(RewardConfig())
        tracker.reset(env.privileged_state())
        total_r = 0.0
        use_edges = 0
        prev_use = 0
        steps = 0

        while True:
            t0 = time.perf_counter()
            act = agent.act(obs)
            act_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if int(act[7]) == 1 and prev_use == 0:
                use_edges += 1
            prev_use = int(act[7])

            obs, _, term, trunc, info = env.step(act)
            r, _ = tracker.step(env.privileged_state())
            total_r += r
            steps += 1
            if term or trunc:
                priv = env.privileged_state()
                ep_metrics.append({
                    "seed": ep,
                    "steps": steps,
                    "exit": bool(priv.get("exit_reached", False)),
                    "dead": bool(priv.get("dead", False)),
                    "kills": int(priv.get("kills", 0)),
                    "keys": int(np.sum(np.asarray(priv.get("keys", np.zeros(6))) > 0.5)),
                    "doors": tracker.doors_opened,
                    "locked_doors": tracker.locked_doors_opened,
                    "cells": tracker.cells_visited,
                    "use_edges": use_edges,
                    "shaped_reward": round(total_r, 3),
                })
                break

    env.close()
    lat = np.array(act_latencies_ms)
    return {
        "device": device,
        "weights": str(weights_path.resolve()) if weights_path is not None else "submission/weights/agent.pt",
        "param_count": sum(p.numel() for p in agent.policy.parameters()),
        "init_ms": round(init_ms, 1),
        "act_p50_ms": round(float(np.percentile(lat, 50)), 3),
        "act_p95_ms": round(float(np.percentile(lat, 95)), 3),
        "act_max_ms": round(float(np.max(lat)), 3),
        "exit_rate": round(float(np.mean([m["exit"] for m in ep_metrics])), 3),
        "mean_reward": round(float(np.mean([m["shaped_reward"] for m in ep_metrics])), 3),
        "episodes": ep_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="maps/two_rooms.wad", help="WAD[:MAP]")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "both"], default="auto")
    parser.add_argument("--skip-env-bench", action="store_true")
    parser.add_argument("--weights", type=Path, default=None, help="Optional checkpoint path")
    args = parser.parse_args()

    wad, _, map_name = args.map.partition(":")
    map_name = map_name or "MAP01"

    if not args.skip_env_bench:
        print("Environment throughput:", benchmark_env(wad, map_name))

    if args.device == "both":
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    else:
        dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
            "cpu" if args.device == "auto" else args.device
        )
        devices = [dev]
    for dev in devices:
        print("Agent eval:", evaluate_agent(wad, map_name, episodes=args.episodes, device=dev, weights_path=args.weights))


if __name__ == "__main__":
    main()
