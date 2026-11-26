"""Evaluation entry point for DoomAgent.

Loads a trained DoomPolicy checkpoint from submission/weights/agent.pt using
weights_only=True, resets recurrent state between maps, and produces valid
MultiBinary(9) actions strictly from official DoomEnv observations.

Inference-time corrections (observation-only, no pathfinding/atan2):
  - USE-door gating: only press USE near usable doors, with edge cooldown
  - Weapon switch cooldown: prevent animation lockout from rapid switching
  - No-ammo handling: suppress attack on empty weapon, auto-switch
  - Anti-stuck: detect and escape wall traps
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

# Ray hit types from doom_env.spaces
RAY_DOOR = 2
RAY_LOCKED_DOOR = 3


class DoomAgent:
    def __init__(self, observation_space, action_space, device: str, weights_path: str | Path | None = None):
        """Called once. Load the compact policy on the fastest batch-one device."""
        self.observation_space = observation_space
        self.action_space = action_space
        requested_device = torch.device(device)
        # This policy is small (~2 MB). CPU inference is ~2.5x faster than CUDA
        # for batch-1 because per-step transfers dominate the tiny model compute.
        self.device = torch.device("cpu") if requested_device.type == "cuda" else requested_device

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
        self._weapon_switch_cooldown = 0
        self._stuck_counter = 0
        self._prev_fwd_vel = 0.0
        self._rng = torch.Generator(device=self.device)
        self.reset()

    def reset(self) -> None:
        """Called before every map. Clear recurrent state and all trackers."""
        self.hx = self.policy.initial_state(1, device=self.device)
        self.mem = self.policy.initial_memory(1, device=self.device)
        self.prev_action = torch.zeros(1, NUM_BUTTONS, dtype=torch.float32, device=self.device)
        self._use_cooldown = 0
        self._weapon_switch_cooldown = 0
        self._stuck_counter = 0
        self._prev_fwd_vel = 0.0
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

        # --- Stuck detection & escape ---
        # If the agent barely moves for many steps, it's stuck in a corner.
        # Nudge turning logits so it rotates out instead of face-planting a wall.
        vitals = np.asarray(observation.get("vitals", ()))
        is_stuck = False
        if vitals.shape == (17,):
            fwd_vel = abs(vitals[14])
            if fwd_vel < 0.5 and abs(self._prev_fwd_vel) < 0.5:
                self._stuck_counter += 1
            else:
                self._stuck_counter = 0
            self._prev_fwd_vel = vitals[14]
            is_stuck = self._stuck_counter > 20  # ~5.6 sec stuck

        if is_stuck:
            # Encourage turning to escape — this is the one logit bias worth keeping,
            # because a stuck agent scores zero on everything.
            action_dist = {
                "move_logits": action_dist["move_logits"].clone(),
                "strafe_logits": action_dist["strafe_logits"].clone(),
                "turn_logits": action_dist["turn_logits"].clone().add_(
                    torch.tensor([[1.5, 1.5, -2.0]], device=self.device)
                ),
                "binary_logits": action_dist["binary_logits"].clone(),
            }

        _raw, buttons = sample_action(action_dist, deterministic=self.deterministic, generator=self._rng)

        # === Post-sampling corrections (provably helpful, not logit guessing) ===

        # 1. USE-door gating: only press USE near a usable door, with edge cooldown.
        #    Prevents the factorised Bernoulli USE head from wasting presses on walls
        #    or accidentally reversing moving doors.
        rays = observation.get("rays", {})
        ray_type = np.asarray(rays.get("hit_type", ()))
        ray_distance = np.asarray(rays.get("distance", ()))
        near_usable_door = False
        if ray_type.shape == (64,) and ray_distance.shape == (64,):
            forward = np.r_[np.arange(60, 64), np.arange(0, 5)]
            hit = ray_type[forward]
            close = ray_distance[forward] <= 0.10  # ~102 map units
            regular = np.any(close & (hit == RAY_DOOR))
            locked = np.any(close & (hit == RAY_LOCKED_DOOR))
            has_key = vitals.shape == (17,) and bool(np.any(vitals[8:14] > 0.5))
            near_usable_door = bool(regular or (locked and has_key))

        if not near_usable_door:
            buttons[0, 7] = 0
        elif self._use_cooldown > 0:
            buttons[0, 7] = 0
            self._use_cooldown -= 1
        elif bool(buttons[0, 7].item()):
            self._use_cooldown = 14  # ~1.6 sec between USE presses

        # 2. Weapon switch cooldown: switching triggers a ~35 tic animation where
        #    you can't attack. Rapid switching leaves you defenceless.
        if self._weapon_switch_cooldown > 0:
            buttons[0, 8] = 0
            self._weapon_switch_cooldown -= 1
        elif bool(buttons[0, 8].item()):
            self._weapon_switch_cooldown = 18  # ~2.5 sec cooldown

        # 3. No-ammo handling: clicking attack with 0 ammo does nothing.
        #    Suppress attack and try switching to a weapon that has ammo.
        if vitals.shape == (17,):
            if vitals[3] <= 0:  # selected_weapon_ammo == 0
                buttons[0, 6] = 0  # don't attack with empty weapon
                has_other_ammo = bool(np.any(vitals[4:8] > 0))
                if has_other_ammo and self._weapon_switch_cooldown == 0:
                    buttons[0, 8] = 1
                    self._weapon_switch_cooldown = 18

        # 4. Cancel contradictory forward+backward (keep forward)
        if buttons[0, 0].item() and buttons[0, 1].item():
            buttons[0, 1] = 0

        self.hx = hx_new
        self.mem = mem_new
        self.prev_action = buttons.float()

        return buttons[0].detach().to(device="cpu", dtype=torch.int8).numpy()
