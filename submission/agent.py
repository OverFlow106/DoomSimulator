"""Evaluation entry point for DoomAgent.

Loads a trained DoomPolicy checkpoint from submission/weights/agent.pt using
weights_only=True, resets recurrent state between maps, and produces valid
MultiBinary(9) actions strictly from official DoomEnv observations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

try:
    from submission.model import (
        DoomPolicy,
        NUM_BUTTONS,
        policy_config_from_checkpoint,
        preprocess_obs,
        sample_action,
    )
except ImportError:
    from model import (
        DoomPolicy,
        NUM_BUTTONS,
        policy_config_from_checkpoint,
        preprocess_obs,
        sample_action,
    )

SUBMISSION_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = SUBMISSION_DIR / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "agent.pt"


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str, weights_path: str | Path | None = None):
        """Called once. Load the compact policy on the fastest batch-one device."""
        self.observation_space = observation_space
        self.action_space = action_space
        requested_device = torch.device(device)
        # This policy is only about 2 MB. On the target-shaped one-thread
        # benchmark, CPU inference is roughly 2.5x faster than CUDA because
        # per-step transfers and kernel launches outweigh the small model's
        # compute. The scorer permits a compact CPU model, so keep all policy
        # state and observations on CPU even when CUDA is available.
        self.device = torch.device("cpu") if requested_device.type == "cuda" else requested_device

        # The scorer grants one CPU thread. Set this locally as well so a
        # workstation's default PyTorch pool does not add launch overhead to
        # the batch-size-one inference path.
        try:
            if torch.get_num_threads() != 1:
                torch.set_num_threads(1)
        except RuntimeError:
            pass

        ckpt_path = Path(weights_path).resolve() if weights_path is not None else DEFAULT_WEIGHTS
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Trained checkpoint not found at {ckpt_path}. "
                "Run `python -m training.train` to generate submission/weights/agent.pt."
            )

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            cfg = policy_config_from_checkpoint(ckpt)
            state_dict = ckpt["model_state_dict"]
            self.deterministic = bool(ckpt.get("deterministic", False))
        else:
            cfg = {}
            state_dict = ckpt
            self.deterministic = False

        self.policy = DoomPolicy(**cfg).to(self.device)
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

        self.hx: torch.Tensor | None = None
        self.mem: torch.Tensor | None = None
        self.prev_action: torch.Tensor | None = None
        self._use_cooldown = 0
        self._rng = torch.Generator(device=self.device)
        self.reset()

    def reset(self) -> None:
        """Called before every map. Clear recurrent state, memory slots, previous action, and RNG."""
        self.hx = self.policy.initial_state(1, device=self.device)
        self.mem = self.policy.initial_memory(1, device=self.device)
        self.prev_action = torch.zeros(1, NUM_BUTTONS, dtype=torch.float32, device=self.device)
        self._use_cooldown = 0
        self._rng.manual_seed(0)

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        """Return a MultiBinary(9) int8 array with values in {0, 1}."""
        if self.hx is None or self.prev_action is None:
            self.reset()

        obs_t = preprocess_obs(observation, device=self.device)
        out = self.policy(
            obs_t,
            self.prev_action,
            self.hx,
            mem=self.mem,
            return_latent=False,
        )
        if self.policy.use_memory:
            action_dist, _value, hx_new, mem_new = out
        else:
            action_dist, _value, hx_new = out
            mem_new = None

        _raw, buttons = sample_action(action_dist, deterministic=self.deterministic, generator=self._rng)
        # Only issue USE when the ego-centric rays show a nearby door in front.
        # This prevents the factorized policy's Bernoulli USE head from wasting
        # edge presses on empty walls or combat movement.
        rays = observation.get("rays", {})
        ray_type = np.asarray(rays.get("hit_type", ()))
        ray_distance = np.asarray(rays.get("distance", ()))
        near_usable_door = False
        if ray_type.shape == (64,) and ray_distance.shape == (64,):
            # Ray 0 points forward; indices 60-4 cover a forward 45-degree cone.
            forward = np.r_[np.arange(60, 64), np.arange(0, 5)]
            hit = ray_type[forward]
            close = ray_distance[forward] <= 0.10  # about 102 map units
            regular = np.any(close & (hit == 2))
            locked = np.any(close & (hit == 3))
            vitals = np.asarray(observation.get("vitals", ()))
            has_key = vitals.shape == (17,) and bool(np.any(vitals[8:14] > 0.5))
            near_usable_door = bool(regular or (locked and has_key))

        # USE is edge-triggered in Doom and a second press on a moving door
        # reverses it. The contract recommends waiting 1–2 seconds between
        # attempts; at four tics per decision, 14 decisions is about 1.6 sec.
        if not near_usable_door:
            buttons[0, 7] = 0
        elif self._use_cooldown > 0:
            buttons[0, 7] = 0
            self._use_cooldown -= 1
        elif bool(buttons[0, 7].item()):
            self._use_cooldown = 14
        self.hx = hx_new
        self.mem = mem_new
        self.prev_action = buttons.float()

        return buttons[0].detach().to(device="cpu", dtype=torch.int8).numpy()
