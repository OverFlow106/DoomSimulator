#!/usr/bin/env python
"""Record one DoomAgent episode as a GIF with bottleneck diagnostics.

Example:
    python -m training.watch_agent --map maps/two_rooms.wad --seed 0
    python -m training.watch_agent --map path/to/freedoom2.wad:MAP04 --device cuda

Frames come from DoomEnv's RGB observation only for recording. The agent still
receives the same rays, entities, and vitals as the evaluator.
"""

from __future__ import annotations

import argparse
import json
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


BUTTON_NAMES = (
    "forward", "backward", "strafe_left", "strafe_right", "turn_left", "turn_right",
    "attack", "use", "next_weapon",
)


def _gif_lzw(indices: np.ndarray) -> bytes:
    """Encode indexed pixels with a simple valid 9-bit GIF LZW stream."""
    packed = bytearray()
    accumulator = 0
    available_bits = 0

    def push(code: int) -> None:
        nonlocal accumulator, available_bits
        accumulator |= int(code) << available_bits
        available_bits += 9
        while available_bits >= 8:
            packed.append(accumulator & 0xFF)
            accumulator >>= 8
            available_bits -= 8

    # Clear before each literal to keep the code width fixed at nine bits.
    for value in indices.reshape(-1):
        push(256)
        push(int(value))
    push(257)
    if available_bits:
        packed.append(accumulator & 0xFF)
    return bytes(packed)


def _write_gif(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        raise ValueError("No frames were recorded")
    height, width = frames[0].shape[:2]
    if width > 65535 or height > 65535:
        raise ValueError("GIF dimensions exceed the format limit")

    palette = bytearray()
    for idx in range(256):
        red = ((idx >> 5) & 0x07) * 255 // 7
        green = ((idx >> 2) & 0x07) * 255 // 7
        blue = (idx & 0x03) * 255 // 3
        palette.extend((red, green, blue))

    delay = max(1, round(100.0 / max(fps, 0.1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(b"GIF89a")
        out.write(width.to_bytes(2, "little"))
        out.write(height.to_bytes(2, "little"))
        out.write(bytes((0xF7, 0, 0)))  # 256-entry global color table
        out.write(palette)
        out.write(b"!\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

        for frame in frames:
            rgb = np.asarray(frame, dtype=np.uint8)
            if rgb.shape != (height, width, 3):
                raise ValueError(f"Frame shape {rgb.shape} does not match {(height, width, 3)}")
            # 3 bits red, 3 bits green, 2 bits blue.
            indexed = ((rgb[..., 0] >> 5) << 5) | ((rgb[..., 1] >> 5) << 2) | (rgb[..., 2] >> 6)
            out.write(b"!\xF9\x04\x04" + delay.to_bytes(2, "little") + b"\x00\x00")
            out.write(b",\x00\x00\x00\x00")
            out.write(width.to_bytes(2, "little"))
            out.write(height.to_bytes(2, "little"))
            out.write(b"\x00\x08")  # no local palette; 9-bit minimum code size
            compressed = _gif_lzw(indexed)
            for start in range(0, len(compressed), 255):
                block = compressed[start : start + 255]
                out.write(bytes((len(block),)))
                out.write(block)
            out.write(b"\x00")
        out.write(b";")


def _longest_identical_run(actions: list[tuple[int, ...]]) -> int:
    longest = current = 0
    previous = None
    for action in actions:
        current = current + 1 if action == previous else 1
        longest = max(longest, current)
        previous = action
    return longest


def record_episode(
    map_spec: str,
    *,
    seed: int,
    device: str,
    output: Path,
    episode_ticks: int,
    fps: float,
    frame_stride: int,
    weights_path: Path | None = None,
) -> dict:
    wad, separator, map_name = map_spec.partition(":")
    map_name = map_name.upper() if separator else "MAP01"
    env = make_env(wad, map_name, episode_ticks=episode_ticks, render_buffers=True)
    agent = DoomAgent(observation_space(), action_space(), device, weights_path=weights_path)
    tracker = RewardTracker(RewardConfig())
    frames: list[np.ndarray] = []
    actions: list[tuple[int, ...]] = []
    positions: list[tuple[float, float]] = []
    latencies_ms: list[float] = []
    use_edges = 0
    previous_use = 0
    total_reward = 0.0
    frame_stride = max(1, int(frame_stride))

    try:
        obs, _ = env.reset(seed=seed)
        agent.reset()
        tracker.reset(env.privileged_state())
        frames.append(obs["rgb"].copy())

        while True:
            t0 = time.perf_counter()
            action = agent.act(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            actions.append(tuple(int(value) for value in action))
            use = int(action[7])
            use_edges += int(use == 1 and previous_use == 0)
            previous_use = use

            obs, _, terminated, truncated, _ = env.step(action)
            reward, _components = tracker.step(env.privileged_state())
            total_reward += reward
            priv = env.privileged_state()
            positions.append((float(priv["x"]), float(priv["y"])))
            if terminated or truncated:
                frames.append(obs["rgb"].copy())
                break
            if len(actions) % frame_stride == 0:
                frames.append(obs["rgb"].copy())

        _write_gif(output, frames, fps)
        lat = np.asarray(latencies_ms, dtype=np.float64)
        last_positions = positions[-50:]
        displacement = 0.0
        if len(last_positions) > 1:
            p = np.asarray(last_positions)
            displacement = float(np.linalg.norm(p[-1] - p[0]))
        final = env.privileged_state()
        summary = {
            "map": f"{Path(wad).name}:{map_name}",
            "seed": seed,
            "requested_device": device,
            "effective_device": str(agent.device),
            "weights": str(Path(weights_path).resolve()) if weights_path is not None else "submission/weights/agent.pt",
            "parameters": sum(parameter.numel() for parameter in agent.policy.parameters()),
            "steps": len(actions),
            "exit": bool(final["exit_reached"]),
            "dead": bool(final["dead"]),
            "kills": int(final["kills"]),
            "keys": int(np.sum(np.asarray(final["keys"]) > 0.5)),
            "doors": tracker.doors_opened,
            "locked_doors": tracker.locked_doors_opened,
            "cells_visited": tracker.cells_visited,
            "use_edges": use_edges,
            "button_presses": {
                name: int(sum(action[i] for action in actions))
                for i, name in enumerate(BUTTON_NAMES)
            },
            "longest_identical_action_run": _longest_identical_run(actions),
            "last_50_step_displacement": round(displacement, 1),
            "low_motion_last_50_steps": len(last_positions) >= 20 and displacement < 64.0,
            "agent_latency_ms": {
                "p50": round(float(np.percentile(lat, 50)), 3),
                "p95": round(float(np.percentile(lat, 95)), 3),
                "max": round(float(np.max(lat)), 3),
                "total": round(float(np.sum(lat)) / 1000.0, 3),
            },
            "shaped_reward": round(total_reward, 3),
            "frames": len(frames),
            "frame_stride": frame_stride,
            "gif": str(output.resolve()),
        }
        metrics_path = output.with_suffix(".json")
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="maps/two_rooms.wad", help="WAD[:MAP]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--fps", type=float, default=8.75)
    parser.add_argument("--frame-stride", type=int, default=1, help="Capture every N decisions; final frame is always kept")
    parser.add_argument("--weights", type=Path, default=None, help="Optional checkpoint path; defaults to submission/weights/agent.pt")
    parser.add_argument("--output", type=Path, default=Path("runs/watch/two_rooms_seed0.gif"))
    args = parser.parse_args()

    output = args.output if args.output.is_absolute() else (ROOT / args.output)
    summary = record_episode(
        args.map,
        seed=args.seed,
        device=args.device,
        output=output,
        episode_ticks=args.ticks,
        fps=args.fps,
        frame_stride=args.frame_stride,
        weights_path=args.weights,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
