"""Map manifest loader, curriculum sampler, and rotating multi-map Gym wrapper.

Consumes Rafey's maps/manifest.json (PRD_RAFEY.md) strictly respecting splits:
training only ever samples split="train" with qa.status == "pass".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class MapEntry:
    """One validated map entry from maps/manifest.json (or CLI fallback)."""

    map_id: str
    wad: str
    lump: str = "MAP01"
    split: str = "train"
    tier_tags: tuple[str, ...] = ("mixed",)
    layout_family: str = "unknown"
    seed: int = 0
    episode_ticks: int = 2100
    objectives: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict, repo_root: Path) -> "MapEntry":
        wad_rel = d["wad"]
        wad_path = Path(wad_rel)
        if not wad_path.is_absolute():
            wad_path = (repo_root / wad_rel).resolve()
        return cls(
            map_id=str(d.get("map_id", wad_path.stem)),
            wad=str(wad_path),
            lump=str(d.get("lump", "MAP01")).upper(),
            split=str(d.get("split", "train")).lower(),
            tier_tags=tuple(str(t).lower() for t in d.get("tier_tags", ("mixed",))),
            layout_family=str(d.get("layout_family", "unknown")),
            seed=int(d.get("seed", 0)),
            episode_ticks=int(d.get("episode_ticks", 2100)),
            objectives=dict(d.get("objectives", {})),
        )


# Curriculum stage weights over tier_tags (PRD_GYATSO §4)
CURRICULUM_STAGES: dict[str, dict[str, float]] = {
    "A": {"combat": 1.0, "survival": 1.0},
    "B": {"exploration": 0.65, "multi_room": 0.65, "navigation": 0.65, "combat": 0.35, "survival": 0.35},
    "C": {"progression": 0.60, "keys": 0.60, "locked_door": 0.60, "exploration": 0.25, "combat": 0.15},
    "D": {"gauntlet": 0.40, "progression": 0.30, "exploration": 0.20, "combat": 0.10, "mixed": 0.25},
    "all": {},
}


class MapSampler:
    """Deterministic weighted sampler over QA-passed maps of a single split."""

    def __init__(
        self,
        entries: Sequence[MapEntry],
        *,
        allowed_split: str = "train",
        stage: str = "all",
        seed: int = 42,
    ):
        self.allowed_split = allowed_split.lower()
        for e in entries:
            if e.split != self.allowed_split:
                raise ValueError(
                    f"Split isolation violation: map {e.map_id!r} has split={e.split!r}, "
                    f"expected {self.allowed_split!r}"
                )
        if not entries:
            raise ValueError(f"MapSampler requires at least one map entry for split={allowed_split!r}")
        self.entries = list(entries)
        self.rng = np.random.default_rng(seed)
        self.stage = stage
        self._weights = self._compute_weights(stage)

    def _compute_weights(self, stage: str) -> np.ndarray:
        tag_weights = CURRICULUM_STAGES.get(stage, {})
        if not tag_weights:
            w = np.ones(len(self.entries), dtype=np.float64)
        else:
            w = np.zeros(len(self.entries), dtype=np.float64)
            for i, e in enumerate(self.entries):
                matched = [tag_weights[t] for t in e.tier_tags if t in tag_weights]
                w[i] = max(matched) if matched else 0.0
            if w.sum() <= 0:
                # Fallback to uniform if no maps carry the requested stage tags yet
                w = np.ones(len(self.entries), dtype=np.float64)
        return w / w.sum()

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self._weights = self._compute_weights(stage)

    def sample(self) -> MapEntry:
        idx = int(self.rng.choice(len(self.entries), p=self._weights))
        return self.entries[idx]

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        repo_root: Path | None = None,
        split: str = "train",
        stage: str = "all",
        seed: int = 42,
        require_qa_pass: bool = True,
    ) -> "MapSampler":
        if split.lower() != "train":
            raise ValueError(f"Training sampler must only load split='train', got {split!r}")
        mpath = Path(manifest_path).resolve()
        root = repo_root or mpath.parent.parent
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        records = raw["maps"] if isinstance(raw, dict) else raw

        entries: list[MapEntry] = []
        for rec in records:
            if str(rec.get("split", "")).lower() != "train":
                continue
            if require_qa_pass:
                qa = rec.get("qa", {})
                if isinstance(qa, dict) and qa.get("status", "pass").lower() != "pass":
                    continue
            entry = MapEntry.from_dict(rec, root)
            if Path(entry.wad).is_file():
                entries.append(entry)

        if not entries:
            raise ValueError(f"No valid split='train' entries found in {mpath}")
        return cls(entries, allowed_split="train", stage=stage, seed=seed)


class MapPoolEnv(gym.Env):
    """Gymnasium wrapper that samples across a MapSampler every N episodes.

    Exposes the exact same API as DoomEnv (including privileged_state()) so
    PPOTrainer can train across 50-300+ layouts with a fixed worker count.
    """

    def __init__(
        self,
        sampler: MapSampler,
        *,
        episodes_per_map: int = 2,
        render_buffers: bool = False,
        episode_ticks_override: int | None = None,
        seed: int = 0,
    ):
        from doom_env import action_space, observation_space

        self.sampler = sampler
        self.episodes_per_map = max(1, int(episodes_per_map))
        self.render_buffers = render_buffers
        self.episode_ticks_override = episode_ticks_override
        self._rng = np.random.default_rng(seed)

        self.observation_space = observation_space()
        self.action_space = action_space()

        self._env = None
        self.current_entry: MapEntry | None = None
        self._episodes_on_current = 0

    def _open_new_env(self, entry: MapEntry) -> None:
        from doom_env import make_env

        if self._env is not None:
            self._env.close()
            self._env = None
        ticks = self.episode_ticks_override or entry.episode_ticks
        self._env = make_env(
            entry.wad,
            entry.lump,
            episode_ticks=ticks,
            render_buffers=self.render_buffers,
        )
        self.current_entry = entry
        self._episodes_on_current = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        need_swap = (
            self._env is None
            or (len(self.sampler.entries) > 1 and self._episodes_on_current >= self.episodes_per_map)
        )
        if need_swap:
            entry = self.sampler.sample()
            if self.current_entry is None or entry.wad != self.current_entry.wad or entry.lump != self.current_entry.lump:
                self._open_new_env(entry)
            else:
                self.current_entry = entry
                self._episodes_on_current = 0

        self._episodes_on_current += 1
        ep_seed = int(self._rng.integers(0, 2**31 - 1)) if seed is None else seed
        obs, info = self._env.reset(seed=ep_seed, options=options)
        info["map_id"] = self.current_entry.map_id
        info["tier_tags"] = self.current_entry.tier_tags
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        if self.current_entry is not None:
            info["map_id"] = self.current_entry.map_id
        return obs, reward, terminated, truncated, info

    def privileged_state(self) -> dict:
        return self._env.privileged_state()

    def sector_polygons(self):
        return self._env.sector_polygons()

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
