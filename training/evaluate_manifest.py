#!/usr/bin/env python
"""Evaluate one policy on a held-out split in maps/manifest.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from doom_env import action_space, make_env, observation_space
from submission.agent import DoomAgent
from training.rewards import RewardConfig, RewardTracker


def evaluate(manifest: Path, split: str, weights: Path | None, device: str, limit: int, seed: int) -> dict:
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    records = raw["maps"] if isinstance(raw, dict) else raw
    selected = [r for r in records if r.get("split") == split]
    if limit > 0:
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"No maps found for split={split!r}")

    agent = DoomAgent(observation_space(), action_space(), device, weights_path=weights)
    rows: list[dict] = []
    started = time.perf_counter()
    for map_index, rec in enumerate(selected):
        wad = Path(rec["wad"])
        if not wad.is_absolute():
            wad = (ROOT / wad).resolve()
        env = make_env(wad, rec.get("lump", "MAP01"), episode_ticks=int(rec["episode_ticks"]), render_buffers=False)
        try:
            obs, _ = env.reset(seed=seed + map_index)
            agent.reset()
            tracker = RewardTracker(RewardConfig())
            tracker.reset(env.privileged_state())
            total_reward = 0.0
            use_edges = 0
            previous_use = 0
            actions = np.zeros(9, dtype=np.int64)
            latencies: list[float] = []
            steps = 0
            displacement: list[tuple[float, float]] = []
            while True:
                t0 = time.perf_counter()
                action = agent.act(obs)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                actions += action
                use = int(action[7])
                use_edges += int(use == 1 and previous_use == 0)
                previous_use = use
                obs, _, terminated, truncated, _ = env.step(action)
                shaped, _ = tracker.step(env.privileged_state())
                total_reward += shaped
                state = env.privileged_state()
                displacement.append((float(state["x"]), float(state["y"])))
                steps += 1
                if terminated or truncated:
                    break
            final = env.privileged_state()
            recent = np.asarray(displacement[-50:], dtype=np.float64)
            movement = float(np.linalg.norm(recent[-1] - recent[0])) if len(recent) > 1 else 0.0
            rows.append({
                "map_id": rec["map_id"],
                "family": rec.get("template", "unknown"),
                "steps": steps,
                "exit": bool(final["exit_reached"]),
                "dead": bool(final["dead"]),
                "kills": int(final["kills"]),
                "keys": int(np.sum(np.asarray(final["keys"]) > 0.5)),
                "doors": tracker.doors_opened,
                "locked_doors": tracker.locked_doors_opened,
                "cells": tracker.cells_visited,
                "use_edges": use_edges,
                "last_50_step_displacement": round(movement, 1),
                "low_motion": len(recent) >= 20 and movement < 64.0,
                "button_presses": actions.tolist(),
                "reward": round(total_reward, 3),
                "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
            })
            print(f"{split.upper():<4} {len(rows):>3}/{len(selected)} {rec['map_id']} {rec.get('template')} "
                  f"exit={int(rows[-1]['exit'])} death={int(rows[-1]['dead'])} kills={rows[-1]['kills']} "
                  f"keys={rows[-1]['keys']} doors={rows[-1]['doors']} cells={rows[-1]['cells']}", flush=True)
        finally:
            env.close()

    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    summary = {
        "manifest": str(manifest.resolve()),
        "split": split,
        "weights": str(weights.resolve()) if weights is not None else "submission/weights/agent.pt",
        "device": device,
        "maps": len(rows),
        "exit_rate": float(np.mean([r["exit"] for r in rows])),
        "death_rate": float(np.mean([r["dead"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "mean_kills": float(np.mean([r["kills"] for r in rows])),
        "mean_keys": float(np.mean([r["keys"] for r in rows])),
        "mean_doors": float(np.mean([r["doors"] for r in rows])),
        "mean_cells": float(np.mean([r["cells"] for r in rows])),
        "low_motion_rate": float(np.mean([r["low_motion"] for r in rows])),
        "agent_latency_p50_ms": float(np.median([r["latency_p50_ms"] for r in rows])),
        "agent_latency_p95_ms": float(np.median([r["latency_p95_ms"] for r in rows])),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "by_family": {
            family: {
                "maps": len(family_rows),
                "exit_rate": float(np.mean([r["exit"] for r in family_rows])),
                "mean_kills": float(np.mean([r["kills"] for r in family_rows])),
                "mean_cells": float(np.mean([r["cells"] for r in family_rows])),
                "low_motion_rate": float(np.mean([r["low_motion"] for r in family_rows])),
            }
            for family, family_rows in sorted(by_family.items())
        },
        "episodes": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "maps" / "manifest.json")
    parser.add_argument("--split", choices=("dev", "val"), default="dev")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Only evaluate the first N maps; 0 evaluates the full split")
    parser.add_argument("--seed", type=int, default=91000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate(args.manifest.resolve(), args.split, args.weights, args.device, args.limit, args.seed)
    target = args.output or (ROOT / "runs" / "eval" / f"{args.split}_{(args.weights.stem if args.weights else 'submission')}.json")
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps({k: v for k, v in report.items() if k not in ("episodes", "by_family")}, indent=2))
    print("BY_FAMILY", json.dumps(report["by_family"], indent=2))
    print(f"Report saved: {target}")


if __name__ == "__main__":
    main()
