# Training Pipeline (Gyatso Work Package)

Original recurrent PPO training pipeline and model architecture for the DevForge DOOM agent.

## Architecture (`submission/model.py`)
- **Directional `RayEncoder`**: circular 1D convolutions over the 360° 64-ray ring (`distance` + 6-class `hit_type`), rolled to center bin 0 straight ahead and pooled into 8 compass octants.
- **Multi-head `EntityEncoder`**: shared MLP over `(distance/1024, sin_rel_angle, cos_rel_angle, scaled rel_vel, entity_type_oh, nearest_first_rank)` with 4-head masked attention pooling over the 32 slots.
- **`VitalsEncoder`**: scaled vitals + 8-class weapon one-hot + 5 binary ammo-available flags + previous 9-button action (so the recurrent network can learn `USE` and `SELECT_NEXT_WEAPON` edge triggering).
- **Recurrent Core**: fused latent → 1-layer `GRU(256)` (`use_memory=False` baseline) or `GRU(256)` + 24-slot gated `EpisodicMemory` (`use_memory=True` ablation).
- **Factorised Actor Heads**: categorical `move` (3), `strafe` (3), `turn` (3) and independent Bernoulli `attack`, `use`, `next_weapon`, decoded to `MultiBinary(9)`.

## Training Components
- `training/ppo.py`: Custom recurrent PPO with separate `episode_starts` (GRU/memory/prev-action reset) vs `terminated`/`truncated` (GAE boundary + terminal bootstrapping), truncated BPTT sequence chunking, clipped policy/value objectives, entropy annealing, and `weights_only=True` submission weight export.
- `training/critic.py`: Asymmetric `PrivilegedCritic` (training-only) using spawn-relative coordinates, heading delta, health, kills, damage, keys, cells visited, doors opened, and episode progress. Never loaded at evaluation.
- `training/rewards.py`: Exit-dominant reward shaping tracking exit, health/time efficiency, keycards, door/locked-door openings (once per door), capped grid novelty, kills, damage, death/early-death, and time cost.
- `training/map_sampler.py`: Manifest loader (`maps/manifest.json`) strictly enforcing `split == "train"` and `qa.status == "pass"`, curriculum stage weighting (`A`–`D`), and `MapPoolEnv` multi-map rotation.
- `training/vec_env.py`: `SubprocMapVecEnv` running each `MapPoolEnv` + `RewardTracker` in a dedicated worker process (pinning BLAS/OMP threads to 1 per worker on Windows) to avoid in-process ViZDoom contention. Use `--no-subproc` to fall back to sequential in-process envs.
- `training/benchmark.py`: Host throughput, CPU/CUDA latency, and component evaluation helper.
- `training/evaluate_manifest.py`: Held-out dev/validation scorecard by map family, including exits, combat, progression, stuck motion, and action latency.

The default preset uses 24 ViZDoom worker processes, 256-step rollouts, and 64-step recurrent chunks for a 28-logical-CPU host with a CUDA GPU. Worker BLAS threads and the trainer's PyTorch CPU pool are each limited to one thread to avoid oversubscription. Training logs separate rollout SPS from PPO update time so the environment and optimizer bottlenecks are visible. Override worker count on smaller machines with `--num-envs`; override the trainer thread count with `--torch-threads`.

Submission inference also pins PyTorch to one CPU thread, matching the scorer. The policy stays small and uses batched action sampling to reduce per-call overhead. The checkpoint exports stochastic actions by default because thresholding the current Bernoulli logits stalls on doors.

## Commands

```bash
# 1. Run Gyatso unit/integration tests
uv run --no-sync pytest tests/test_gyatso.py -q

# 2. Benchmark environment throughput & agent latency on both backends
uv run --no-sync python -m training.benchmark --map maps/two_rooms.wad --episodes 5
uv run --no-sync python -m training.benchmark --map maps/two_rooms.wad --episodes 5 --device both

# 3. Smoke training run (saves submission/weights/agent.pt)
uv run --no-sync python -m training.train --config training/configs/smoke.json --map maps/two_rooms.wad

# 4. Generate 512 train + 64 dev + 64 validation maps and engine-QA them
uv run --no-sync python -m tools.maps.generate --train 512 --dev 64 --val 64 --output maps/generated_v2 --manifest maps/manifest.json
uv run --no-sync python -m tools.maps.qa --manifest maps/manifest.json

# 5. Curriculum training against the generated manifest; add 24 bundled Freedoom2 campaign maps.
#    --submission-path keeps candidate weights separate from the live submission.
uv run --no-sync python -m training.train --config training/configs/default.json --manifest maps/manifest.json --freedoom2-mix --stage A --submission-path runs/candidate_A.pt
uv run --no-sync python -m training.train --config training/configs/default.json --manifest maps/manifest.json --freedoom2-mix --stage B --resume runs/<stageA>/checkpoints/checkpoint_final.pt --submission-path runs/candidate_B.pt
uv run --no-sync python -m training.train --config training/configs/default.json --manifest maps/manifest.json --freedoom2-mix --stage C --resume runs/<stageB>/checkpoints/checkpoint_final.pt --submission-path runs/candidate_C.pt
uv run --no-sync python -m training.train --config training/configs/default.json --manifest maps/manifest.json --freedoom2-mix --stage D --resume runs/<stageC>/checkpoints/checkpoint_final.pt --submission-path runs/candidate_D.pt

# 6. Compare candidates on dev; keep validation unseen until final selection
uv run --no-sync python -m training.evaluate_manifest --split dev --weights runs/candidate_D.pt

# 7. Memory ablation (paired seed & map manifest)
uv run --no-sync python -m training.train --config training/configs/memory_ablation.json --manifest maps/manifest.json --stage D

# 8. Validate submission package
uv run --no-sync python validate.py

# 9. Watch an agent episode (writes an animated GIF and a JSON bottleneck report)
uv run --no-sync python -m training.watch_agent --map maps/two_rooms.wad --seed 0
uv run --no-sync python -m training.watch_agent --map path/to/freedoom2.wad:MAP25 --seed 0 --frame-stride 2
uv run --no-sync python -m training.watch_agent --map maps/generated_v2/val/gen_v2_val_0001_arena.wad --weights runs/candidate_D.pt --output runs/watch/candidate.gif

# 10. Train only on the bundled Freedoom 2 campaign (24 train, 8 held out; no WAD copied)
uv run --no-sync python -m training.train --config training/configs/default.json --freedoom2-aux --stage all
```

Freedoom 2 is a broad vanilla-compatible source for auxiliary experience, but its large campaign levels can be slow and do not replace maps designed around the four evaluation tiers. The last eight levels stay out of this training sampler so they can serve as a small zero-shot check. The bundled pool is tagged as mixed, not as a hand-curated A–D curriculum; use `--stage all`. `/idgames` has far more user-made WADs; inspect each WAD's IWAD/source-port requirements, license, and runtime compatibility before adding it to a manifest. Keep downloaded/community WADs out of the repository unless redistribution is clearly allowed.
