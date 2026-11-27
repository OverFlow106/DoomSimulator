#!/usr/bin/env python
"""Training entry point for DoomAgent.

Usage:
    python -m training.train --manifest maps/manifest.json --stage D
    python -m training.train --map maps/two_rooms.wad --total-steps 20000
    python -m training.train --maps-dir maps/train/ --use-memory
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from submission.model import DoomPolicy, NUM_BUTTONS, policy_config_from_checkpoint
from training.map_sampler import MapEntry, MapPoolEnv, MapSampler
from training.ppo import PPOConfig, PPOTrainer, RolloutBuffer
from training.rewards import RewardConfig, RewardTracker
from training.vec_env import SubprocMapVecEnv


def build_sampler(args) -> tuple[MapSampler, str]:
    """Create a MapSampler from --manifest, --maps-dir, or --map (never sampling dev/val)."""
    if args.freedoom2_aux:
        if args.map:
            raise ValueError("--map and --freedoom2-aux are mutually exclusive")
        import vizdoom
        from doom_env.wad import list_maps, read_wad

        freedoom_wad = Path(vizdoom.__file__).resolve().parent / "freedoom2.wad"
        map_names = list_maps(read_wad(freedoom_wad))
        # Keep the final quarter untouched for local zero-shot checks instead
        # of training on every bundled layout.
        train_map_names = map_names[: max(1, len(map_names) - 8)]
        entries = [
            MapEntry(
                map_id=f"freedoom2_{map_name.lower()}",
                wad=str(freedoom_wad),
                lump=map_name,
                split="train",
                tier_tags=("mixed",),
                layout_family="freedoom2_campaign",
                seed=index,
                episode_ticks=args.episode_ticks,
            )
            for index, map_name in enumerate(train_map_names)
        ]
        if not entries:
            raise RuntimeError(f"No maps found in bundled Freedoom WAD: {freedoom_wad}")
        return MapSampler(entries, allowed_split="train", stage=args.stage, seed=args.seed), (
            f"bundled-freedoom2:{freedoom_wad} ({len(train_map_names)} train maps; "
            f"{len(map_names) - len(train_map_names)} held out)"
        )

    manifest = Path(args.manifest) if args.manifest else (ROOT / "maps" / "manifest.json")
    if args.map:
        wad_path = Path(args.map)
        wad_str, _, lump = str(wad_path).partition(":")
        wad_resolved = Path(wad_str) if Path(wad_str).is_absolute() else (ROOT / wad_str).resolve()
        entries = [
            MapEntry(
                map_id=wad_resolved.stem,
                wad=str(wad_resolved),
                lump=(lump or "MAP01").upper(),
                split="train",
                tier_tags=("mixed",),
                episode_ticks=args.episode_ticks,
            )
        ]
        return MapSampler(entries, allowed_split="train", stage=args.stage, seed=args.seed), "single_map"

    if manifest.is_file():
        sampler = MapSampler.from_manifest(
            manifest, repo_root=ROOT, split="train", stage=args.stage, seed=args.seed
        )
        if args.freedoom2_mix:
            import vizdoom
            from doom_env.wad import list_maps, read_wad

            freedoom_wad = Path(vizdoom.__file__).resolve().parent / "freedoom2.wad"
            map_names = list_maps(read_wad(freedoom_wad))
            train_map_names = map_names[: max(1, len(map_names) - 8)]
            aux = [
                MapEntry(
                    map_id=f"freedoom2_{map_name.lower()}",
                    wad=str(freedoom_wad),
                    lump=map_name,
                    split="train",
                    tier_tags=("mixed",),
                    layout_family="freedoom2_campaign",
                    seed=index,
                    episode_ticks=args.episode_ticks,
                )
                for index, map_name in enumerate(train_map_names)
            ]
            sampler = MapSampler(
                [*sampler.entries, *aux], allowed_split="train", stage=args.stage, seed=args.seed
            )
            return sampler, f"manifest+bundled-freedoom2:{manifest} (+{len(aux)} train maps; final 8 held out)"
        return sampler, f"manifest:{manifest}"

    if args.maps_dir and Path(args.maps_dir).is_dir():
        wads = sorted(Path(args.maps_dir).glob("*.wad"))
        if wads:
            entries = [
                MapEntry(
                    map_id=w.stem,
                    wad=str(w.resolve()),
                    lump="MAP01",
                    split="train",
                    tier_tags=("mixed",),
                    episode_ticks=args.episode_ticks,
                )
                for w in wads
            ]
            return MapSampler(entries, allowed_split="train", stage=args.stage, seed=args.seed), f"dir:{args.maps_dir}"

    fallback = (ROOT / "maps" / "two_rooms.wad").resolve()
    entries = [
        MapEntry(
            map_id="two_rooms",
            wad=str(fallback),
            lump="MAP01",
            split="train",
            tier_tags=("mixed",),
            episode_ticks=args.episode_ticks,
        )
    ]
    return MapSampler(entries, allowed_split="train", stage=args.stage, seed=args.seed), "fallback:two_rooms"


def load_config_file(path: str | None) -> dict:
    if not path:
        default_cfg = ROOT / "training" / "configs" / "default.json"
        if default_cfg.is_file():
            return json.loads(default_cfg.read_text(encoding="utf-8"))
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DoomAgent with recurrent PPO")
    parser.add_argument("--config", type=str, default=None, help="JSON config file")
    parser.add_argument("--manifest", type=str, default=None, help="Path to maps/manifest.json")
    parser.add_argument("--map", type=str, default=None, help="Single WAD[:MAP] for smoke training")
    parser.add_argument("--maps-dir", type=str, default=None, help="Directory of training WADs")
    parser.add_argument(
        "--freedoom2-aux",
        action="store_true",
        help="Use bundled Freedoom 2 as auxiliary data (first 24 train maps; final 8 held out)",
    )
    parser.add_argument("--freedoom2-mix", action="store_true", help="Add bundled Freedoom2 maps to a manifest-backed pool")
    parser.add_argument("--stage", type=str, default="all", choices=["A", "B", "C", "D", "all"], help="Curriculum stage")
    parser.add_argument("--episodes-per-map", type=int, default=2, help="Episodes before rotating map per worker")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of parallel environments")
    parser.add_argument("--total-steps", type=int, default=None, help="Total training timesteps")
    parser.add_argument("--num-steps", type=int, default=None, help="Steps per rollout per env")
    parser.add_argument("--chunk-length", type=int, default=None, help="BPTT chunk length")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--ent-coef", type=float, default=None, help="Entropy bonus coefficient override")
    parser.add_argument("--episode-ticks", type=int, default=2100, help="Default/fallback episode tick cap")
    parser.add_argument("--tick-override", type=int, default=None, help="Force tick cap across all maps (smoke)")
    parser.add_argument("--use-memory", action="store_true", help="Enable bounded episodic memory ablation")
    parser.add_argument("--no-asym-critic", action="store_true", help="Disable asymmetric privileged critic")
    parser.add_argument("--deterministic-export", action="store_true", help="Mark exported weights deterministic=True")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume weights from")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu")
    parser.add_argument("--torch-threads", type=int, default=None, help="CPU threads for the trainer process")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-dir", type=str, default="runs", help="Directory for logs and checkpoints")
    parser.add_argument("--run-name", type=str, default=None, help="Run name")
    parser.add_argument("--no-export-submission", action="store_true", help="Skip overwriting submission/weights/agent.pt")
    parser.add_argument("--submission-path", type=Path, default=None, help="Write exported weights here instead of the default submission path")
    parser.add_argument("--no-subproc", action="store_true", help="Use in-process sequential envs instead of SubprocMapVecEnv")
    args = parser.parse_args()

    file_cfg = load_config_file(args.config)
    num_envs = args.num_envs or int(file_cfg.get("num_envs", 4))
    torch_threads = args.torch_threads or int(file_cfg.get("torch_threads", 1))
    torch.set_num_threads(max(1, torch_threads))
    total_steps = args.total_steps or int(file_cfg.get("total_steps", 500_000))
    num_steps = args.num_steps or int(file_cfg.get("num_steps", 256))
    chunk_length = args.chunk_length or int(file_cfg.get("chunk_length", 16))
    lr = args.lr or float(file_cfg.get("learning_rate", 3e-4))
    pol_cfg = file_cfg.get("policy", {})
    ppo_extra = file_cfg.get("ppo", {})
    rew_dict = file_cfg.get("reward", {})

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )
    if device == "cuda":
        # Use the GPU's accelerated matrix paths for PPO updates; inference
        # remains full precision to keep action behavior stable.
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    run_name = args.run_name or f"doom_{args.stage}_{int(time.time())}"
    save_dir = Path(args.save_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = save_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    sampler, map_source = build_sampler(args)
    print(f"Map source: {map_source} ({len(sampler.entries)} train layout(s), stage={args.stage})")
    print(
        f"Device: {device} | Envs: {num_envs} | Torch threads: {torch.get_num_threads()} "
        f"| TF32: {device == 'cuda'} | Total steps: {total_steps:,}"
    )
    print(f"Save dir: {save_dir}")

    reward_cfg = RewardConfig(**{k: v for k, v in rew_dict.items() if hasattr(RewardConfig, k)})

    use_subproc = not args.no_subproc
    vec_env: SubprocMapVecEnv | None = None
    envs: list[MapPoolEnv] = []
    if use_subproc:
        vec_env = SubprocMapVecEnv(
            sampler.entries,
            num_envs=num_envs,
            stage=args.stage,
            episodes_per_map=args.episodes_per_map,
            tick_override=args.tick_override,
            reward_config=reward_cfg,
            seed=args.seed,
            keep_pixels=False,
        )
    else:
        envs = [
            MapPoolEnv(
                MapSampler(sampler.entries, allowed_split="train", stage=args.stage, seed=args.seed + i),
                episodes_per_map=args.episodes_per_map,
                render_buffers=False,
                episode_ticks_override=args.tick_override,
                seed=args.seed + 1000 + i,
            )
            for i in range(num_envs)
        ]

    policy = DoomPolicy(
        ray_dim=int(pol_cfg.get("ray_dim", 64)),
        entity_dim=int(pol_cfg.get("entity_dim", 64)),
        vitals_dim=int(pol_cfg.get("vitals_dim", 32)),
        gru_hidden=int(pol_cfg.get("gru_hidden", 256)),
        gru_layers=int(pol_cfg.get("gru_layers", 1)),
        use_memory=bool(args.use_memory or pol_cfg.get("use_memory", False)),
        memory_slots=int(pol_cfg.get("memory_slots", 24)),
        memory_dim=int(pol_cfg.get("memory_dim", 64)),
    )

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        state = resume_ckpt["model_state_dict"] if "model_state_dict" in resume_ckpt else resume_ckpt
        missing, unexpected = policy.load_state_dict(state, strict=False)
        if missing:
            print(f"Resumed weights from {args.resume} (new modules initialized fresh: {len(missing)} keys)")
        else:
            print(f"Resumed weights from {args.resume}")

    param_count = sum(p.numel() for p in policy.parameters())
    print(f"Policy parameters: {param_count:,} (use_memory={policy.use_memory})")

    ent_coef = args.ent_coef if args.ent_coef is not None else float(ppo_extra.get("ent_coef", 0.01))
    ppo_config = PPOConfig(
        num_steps=num_steps,
        num_envs=num_envs,
        gamma=float(ppo_extra.get("gamma", 0.99)),
        gae_lambda=float(ppo_extra.get("gae_lambda", 0.95)),
        num_epochs=int(ppo_extra.get("num_epochs", 4)),
        num_minibatches=int(ppo_extra.get("num_minibatches", 4)),
        clip_eps=float(ppo_extra.get("clip_eps", 0.2)),
        vf_coef=float(ppo_extra.get("vf_coef", 0.5)),
        ent_coef=ent_coef,
        max_grad_norm=float(ppo_extra.get("max_grad_norm", 0.5)),
        total_timesteps=total_steps,
        learning_rate=lr,
        chunk_length=chunk_length,
        use_asymmetric_critic=not args.no_asym_critic,
        device=device,
        reward_config=reward_cfg,
    )

    config_snapshot = {
        "seed": args.seed,
        "device": device,
        "map_source": map_source,
        "stage": args.stage,
        "train_map_ids": [e.map_id for e in sampler.entries],
        "num_envs": num_envs,
        "torch_threads": torch.get_num_threads(),
        "total_steps": total_steps,
        "num_steps": num_steps,
        "chunk_length": chunk_length,
        "lr": lr,
        "ppo_num_epochs": ppo_config.num_epochs,
        "ppo_num_minibatches": ppo_config.num_minibatches,
        "use_asymmetric_critic": ppo_config.use_asymmetric_critic,
        "param_count": param_count,
        "policy": policy_config_from_checkpoint({
            "ray_dim": policy.ray_dim,
            "entity_dim": policy.entity_dim,
            "vitals_dim": policy.vitals_dim,
            "gru_hidden_size": policy.gru_hidden_size,
            "gru_layers": policy.gru_layers,
            "use_memory": policy.use_memory,
            "memory_slots": policy.memory_slots,
            "memory_dim": policy.memory_dim,
        }),
        "reward": reward_cfg.__dict__,
    }
    config_json = json.dumps(config_snapshot, indent=2, sort_keys=True)
    config_hash = hashlib.sha256(config_json.encode()).hexdigest()[:12]
    (save_dir / "config.json").write_text(config_json, encoding="utf-8")

    trainer = PPOTrainer(policy, ppo_config)
    if resume_ckpt is not None and isinstance(resume_ckpt, dict) and "critic_state_dict" in resume_ckpt and trainer.asymmetric_critic is not None:
        trainer.asymmetric_critic.load_state_dict(resume_ckpt["critic_state_dict"])
        print("Resumed asymmetric critic weights")
    buffer = RolloutBuffer(ppo_config.num_steps, num_envs, device=device)

    obs_list: list[dict] = []
    priv_array: np.ndarray | None = None
    reward_trackers: list[RewardTracker] = []

    if vec_env is not None:
        obs_list, priv_array = vec_env.reset(base_seed=args.seed)
        zero_acts = np.zeros((num_envs, NUM_BUTTONS), dtype=np.int8)
        t_b0 = time.perf_counter()
        bench_iters = 32
        for _ in range(bench_iters):
            vec_env.step(zero_acts)
        bench_sps = (bench_iters * num_envs) / max(1e-6, time.perf_counter() - t_b0)
        print(f"Benchmark SubprocMapVecEnv ({num_envs} workers, render_buffers=False): {bench_sps:.0f} steps/sec")
        obs_list, priv_array = vec_env.reset(base_seed=args.seed)
    else:
        for i, env in enumerate(envs):
            obs, _ = env.reset(seed=args.seed + i)
            obs_list.append(obs)
            tracker = RewardTracker(reward_cfg)
            tracker.reset(env.privileged_state())
            reward_trackers.append(tracker)

        t_b0 = time.perf_counter()
        for _ in range(100):
            obs_b, _, term_b, trunc_b, _ = envs[0].step(np.zeros(9, dtype=np.int8))
            if term_b or trunc_b:
                envs[0].reset(seed=args.seed)
        bench_sps = 100.0 / max(1e-6, time.perf_counter() - t_b0)
        print(f"Benchmark single-env throughput (render_buffers=False): {bench_sps:.0f} steps/sec")
        obs_list[0], _ = envs[0].reset(seed=args.seed)
        reward_trackers[0].reset(envs[0].privileged_state())

    hx = policy.initial_state(num_envs, device=device)
    mem = policy.initial_memory(num_envs, device=device)
    prev_actions = torch.zeros(num_envs, NUM_BUTTONS, device=device)
    episode_starts = torch.ones(num_envs, dtype=torch.bool, device=device)

    num_updates = max(1, total_steps // (ppo_config.num_steps * num_envs))
    print(f"Starting training: {num_updates} updates (config_hash={config_hash})\n")

    all_rewards: list[float] = []
    all_exits: list[float] = []

    trainer.start_time = time.time()
    try:
        for update in range(1, num_updates + 1):
            rollout_t0 = time.perf_counter()
            if vec_env is not None:
                assert priv_array is not None
                obs_list, priv_array, hx, prev_actions, episode_starts, mem, ep_stats = trainer.collect_rollout_vec(
                    vec_env, buffer, obs_list, priv_array, hx, prev_actions, episode_starts, mem=mem
                )
            else:
                obs_list, hx, prev_actions, episode_starts, mem, ep_stats = trainer.collect_rollout(
                    envs, buffer, obs_list, hx, prev_actions, reward_trackers, episode_starts, mem=mem
                )
            rollout_seconds = max(time.perf_counter() - rollout_t0, 1e-6)
            update_t0 = time.perf_counter()
            train_metrics = trainer.update(buffer)
            update_seconds = max(time.perf_counter() - update_t0, 1e-6)
            train_metrics["rollout_sps"] = int((num_envs * num_steps) / rollout_seconds)
            train_metrics["update_ms"] = round(update_seconds * 1000.0, 1)

            all_rewards.extend(ep_stats["episode_rewards"])
            all_exits.extend(ep_stats["episode_exits"])

            n_eps = len(ep_stats["episode_rewards"])
            if update % ppo_config.log_interval == 0:
                msg = f"Upd {update}/{num_updates} | Step {trainer.global_step:,} | SPS {train_metrics['sps']} | "
                if n_eps > 0:
                    msg += (
                        f"Eps {n_eps} | R {np.mean(ep_stats['episode_rewards']):.2f} | "
                        f"Exit {np.mean(ep_stats['episode_exits']):.1%} | "
                        f"Kills {np.mean(ep_stats['episode_kills']):.1f} | "
                        f"Keys {np.mean(ep_stats['episode_keys']):.1f} | "
                        f"Doors {np.mean(ep_stats['episode_doors']):.1f} | "
                        f"Cells {np.mean(ep_stats['episode_cells']):.0f} | "
                    )
                else:
                    msg += "Eps 0 | "
                msg += (
                    f"PL {train_metrics['policy_loss']:.4f} | VL {train_metrics['value_loss']:.4f} | "
                    f"Ent {train_metrics['entropy']:.3f} | KL {train_metrics['approx_kl']:.4f} | "
                    f"Rollout {train_metrics['rollout_sps']} SPS | PPO {train_metrics['update_ms']:.0f} ms"
                )
                print(msg, flush=True)

                entry = {
                    "update": update,
                    "global_step": trainer.global_step,
                    "time": round(time.time() - trainer.start_time, 2),
                    **train_metrics,
                    "episodes": n_eps,
                }
                if n_eps > 0:
                    entry.update({
                        "mean_reward": float(np.mean(ep_stats["episode_rewards"])),
                        "mean_length": float(np.mean(ep_stats["episode_lengths"])),
                        "exit_rate": float(np.mean(ep_stats["episode_exits"])),
                        "death_rate": float(np.mean(ep_stats["episode_deaths"])),
                        "mean_kills": float(np.mean(ep_stats["episode_kills"])),
                        "mean_keys": float(np.mean(ep_stats["episode_keys"])),
                        "mean_doors": float(np.mean(ep_stats["episode_doors"])),
                        "mean_locked_doors": float(np.mean(ep_stats["episode_locked_doors"])),
                        "mean_cells": float(np.mean(ep_stats["episode_cells"])),
                        "components": ep_stats["component_means"],
                    })
                with open(save_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

            if update % ppo_config.save_interval == 0:
                ckpt_path = str(ckpt_dir / f"checkpoint_{update:06d}.pt")
                trainer.save_checkpoint(ckpt_path, extra={"config_hash": config_hash})
                print(f"  Saved checkpoint: {ckpt_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        final_path = str(ckpt_dir / "checkpoint_final.pt")
        trainer.save_checkpoint(final_path, extra={"config_hash": config_hash})
        print(f"Final checkpoint saved: {final_path}")

        if not args.no_export_submission:
            sub_path = args.submission_path or (ROOT / "submission" / "weights" / "agent.pt")
            if not sub_path.is_absolute():
                sub_path = (ROOT / sub_path).resolve()
            sub_path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save_submission_weights(
                str(sub_path),
                deterministic=bool(args.deterministic_export),
                metadata={"config_hash": config_hash, "stage": args.stage},
            )
            print(f"Submission weights saved: {sub_path}")

        if vec_env is not None:
            vec_env.close()
        for env in envs:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
