"""DoomPolicy: compact recurrent policy for DOOM agent.

Architecture:
  - Directional circular 1D-conv ray encoder (64 rays -> 8 compass octants)
  - Multi-head masked attention entity encoder (up to 32 nearest-first slots)
  - Vitals + weapon one-hot + ammo flags + previous-action MLP
  - Feature fusion -> GRU (+ optional bounded neural episodic memory) -> action heads

All inputs come strictly from the official DoomEnv observation dict (CONTRACT.md §2).
No privileged state, no absolute coordinates, no pathfinding, no atan2 aiming.

Inference-time performance notes:
  - ~506K parameters (256-hidden) or ~1.2M (384-hidden with memory)
  - CPU inference: ~1.5ms/step at batch=1 on a single thread
  - GPU memory: ~32 MB (well within 2 GB VRAM limit)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants from doom_env.spaces
# ---------------------------------------------------------------------------
NUM_RAYS = 64
NUM_HIT_TYPES = 6        # none, wall, door, locked_door, enemy, item
NUM_ENTITY_TYPES = 12    # pad + 11 real types
ENTITY_FEAT_DIM = 5      # distance, sin_rel_angle, cos_rel_angle, rel_vel_fwd, rel_vel_right
MAX_ENTITIES = 32
NUM_VITALS = 17
NUM_WEAPONS = 8          # slots 0..7
NUM_BUTTONS = 9

# Factorised action space
MOVE_CHOICES = 3         # 0: forward, 1: backward, 2: neutral
STRAFE_CHOICES = 3       # 0: left, 1: right, 2: neutral
TURN_CHOICES = 3         # 0: left, 1: right, 2: neutral
NUM_BINARY_ACTIONS = 3   # attack, use, next_weapon

ARCH_VERSION = 2


def _make_mlp(dims: list[int], act: type = nn.SiLU, out_act: bool = False, norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = i == len(dims) - 2
        if not is_last or out_act:
            if norm:
                layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(act())
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Observation sub-encoders
# ---------------------------------------------------------------------------
class RayEncoder(nn.Module):
    """Directional 1D circular convolution over the 360° ray ring.

    Rolling by +4 aligns bin 0 around ray 0 (straight ahead: -22.5°..+22.5°),
    preserving all 8 compass octants while honoring circular wrap-around.
    """

    def __init__(self, out_dim: int = 64, channels: int = 32, kernel: int = 5, num_octants: int = 8):
        super().__init__()
        in_ch = 1 + NUM_HIT_TYPES  # distance (1) + one-hot hit_type (6)
        self.pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, channels, kernel, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=0)
        self.num_octants = num_octants
        bin_size = NUM_RAYS // num_octants
        self.avg_pool = nn.AvgPool1d(kernel_size=bin_size, stride=bin_size)
        self.max_pool = nn.MaxPool1d(kernel_size=bin_size, stride=bin_size)
        self.proj = nn.Sequential(
            nn.Linear(channels * 2 * num_octants, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, ray_distance: torch.Tensor, ray_hit_type: torch.Tensor) -> torch.Tensor:
        """
        ray_distance: (B, 64) float32 [0, 1]
        ray_hit_type: (B, 64) int64   [0, 5]
        Returns: (B, out_dim)
        """
        hit_oh = F.one_hot(ray_hit_type.long().clamp(0, NUM_HIT_TYPES - 1), NUM_HIT_TYPES).float()
        x = torch.cat([ray_distance.unsqueeze(-1), hit_oh], dim=-1)  # (B, 64, 7)
        x = x.permute(0, 2, 1)  # (B, 7, 64)

        x = F.pad(x, (self.pad, self.pad), mode="circular")
        x = F.silu(self.conv1(x))
        x = F.pad(x, (self.pad, self.pad), mode="circular")
        x = F.silu(self.conv2(x))

        # Center bin 0 on straight ahead (index 0) and pool 8 directional octants
        x_rolled = torch.roll(x, shifts=NUM_RAYS // (2 * self.num_octants), dims=-1)
        x_avg = self.avg_pool(x_rolled)  # (B, C, 8)
        x_max = self.max_pool(x_rolled)  # (B, C, 8)
        pooled = torch.cat([x_avg, x_max], dim=1).flatten(start_dim=1)  # (B, 2*C*8)
        return self.proj(pooled)


class EntityEncoder(nn.Module):
    """Shared MLP + multi-head masked attention pooling over nearest-first entity slots."""

    def __init__(self, out_dim: int = 64, hidden: int = 64, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        # 5 scaled features + 12 type one-hot + 1 nearest-first rank feature = 18
        entity_in = ENTITY_FEAT_DIM + NUM_ENTITY_TYPES + 1
        self.register_buffer(
            "feat_scale",
            torch.tensor([1.0, 1.0, 1.0, 1.0 / 30.0, 1.0 / 30.0], dtype=torch.float32),
        )
        rank = torch.linspace(1.0, 1.0 / MAX_ENTITIES, MAX_ENTITIES, dtype=torch.float32)
        self.register_buffer("slot_rank", rank.view(1, MAX_ENTITIES, 1))

        self.embed = _make_mlp([entity_in, hidden, hidden], out_act=True, norm=True)
        self.attn_queries = nn.Parameter(torch.randn(num_heads, hidden) * (1.0 / math.sqrt(hidden)))
        self.proj = nn.Sequential(
            nn.Linear(num_heads * hidden, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        features: torch.Tensor,
        entity_type: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        features:    (B, 32, 5) float32
        entity_type: (B, 32) int64
        mask:        (B, 32) 0/1
        Returns: (B, out_dim)
        """
        B = features.shape[0]
        scaled_feat = features * self.feat_scale.view(1, 1, ENTITY_FEAT_DIM)
        type_oh = F.one_hot(entity_type.long().clamp(0, NUM_ENTITY_TYPES - 1), NUM_ENTITY_TYPES).float()
        rank = self.slot_rank.expand(B, -1, -1)
        x = torch.cat([scaled_feat, type_oh, rank], dim=-1)  # (B, 32, 18)
        x = self.embed(x)  # (B, 32, H)

        mask_bool = mask.bool()  # (B, 32)
        # (B, 32, H) x (K, H) -> (B, K, 32)
        scores = torch.einsum("bnh,kh->bkn", x, self.attn_queries)
        scores = scores.masked_fill(~mask_bool.unsqueeze(1), -1e4)
        weights = F.softmax(scores, dim=-1) * mask_bool.unsqueeze(1).float()  # zero when all masked

        pooled = torch.einsum("bkn,bnh->bkh", weights, x).reshape(B, -1)  # (B, K*H)
        return self.proj(pooled)


class VitalsEncoder(nn.Module):
    """MLP over scaled vitals, weapon one-hot, ammo availability, and previous action."""

    def __init__(self, out_dim: int = 32):
        super().__init__()
        # vitals (17) + weapon one-hot (8) + ammo > 0 flags (5) + prev_action (9) = 39
        in_dim = NUM_VITALS + NUM_WEAPONS + 5 + NUM_BUTTONS
        self.net = _make_mlp([in_dim, 64, out_dim], out_act=True, norm=True)
        self.register_buffer(
            "vitals_scale",
            torch.tensor(
                [
                    1 / 200, 1 / 200, 1 / 7, 1 / 200,  # health, armor, weapon, weapon_ammo
                    1 / 200, 1 / 200, 1 / 200, 1 / 200,  # bullets, shells, rockets, cells
                    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,        # 6 key flags
                    1 / 30, 1 / 30, 1 / 30,              # vel_forward, vel_right, vel_up
                ],
                dtype=torch.float32,
            ),
        )

    def forward(self, vitals: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """
        vitals:      (B, 17) float32
        prev_action: (B, 9) float32
        """
        v_scaled = vitals * self.vitals_scale.unsqueeze(0)
        weapon_idx = vitals[:, 2].long().clamp(0, NUM_WEAPONS - 1)
        weapon_oh = F.one_hot(weapon_idx, NUM_WEAPONS).float()
        has_ammo = (vitals[:, 3:8] > 0).float()
        x = torch.cat([v_scaled, weapon_oh, has_ammo, prev_action], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Optional bounded learned episodic memory (PRD_GYATSO §5)
# ---------------------------------------------------------------------------
class EpisodicMemory(nn.Module):
    """Bounded K-slot neural memory with attention reads and gated writes.

    Stores learned observation summaries only (no coordinates or route graphs).
    """

    def __init__(self, hidden_dim: int, num_slots: int = 24, slot_dim: int = 64):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.scale = 1.0 / math.sqrt(slot_dim)

        self.query_proj = nn.Linear(hidden_dim, slot_dim)
        self.key_proj = nn.Linear(hidden_dim, slot_dim)
        self.val_proj = nn.Linear(hidden_dim, slot_dim)
        self.write_gate = nn.Linear(hidden_dim, 1)
        self.out_proj = nn.Linear(hidden_dim + slot_dim, hidden_dim)

    def initial_memory(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.num_slots, self.slot_dim, device=device, dtype=torch.float32)

    def step(self, h: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single step read & write on slots: h (B, H), slots (B, K, D)."""
        q = self.query_proj(h).unsqueeze(1)  # (B, 1, D)
        scores = torch.bmm(q, slots.transpose(1, 2)).squeeze(1) * self.scale  # (B, K)
        read_w = F.softmax(scores, dim=-1)  # (B, K)
        read_vec = torch.bmm(read_w.unsqueeze(1), slots).squeeze(1)  # (B, D)

        # Write gate and address: attend to least-used / matching slot
        g = torch.sigmoid(self.write_gate(h)).unsqueeze(-1)  # (B, 1, 1)
        wk = self.key_proj(h).unsqueeze(1)  # (B, 1, D)
        # Prefer slots with low norm (empty) or high key similarity
        slot_norm = slots.norm(dim=-1)  # (B, K)
        write_logits = torch.bmm(wk, slots.transpose(1, 2)).squeeze(1) * self.scale - 0.5 * slot_norm
        write_w = F.softmax(write_logits, dim=-1).unsqueeze(-1)  # (B, K, 1)
        val = torch.tanh(self.val_proj(h)).unsqueeze(1)  # (B, 1, D)

        alpha = g * write_w  # (B, K, 1)
        slots_new = (1.0 - alpha) * slots + alpha * val
        h_out = F.silu(self.out_proj(torch.cat([h, read_vec], dim=-1))) + h
        return h_out, slots_new


# ---------------------------------------------------------------------------
# Full policy with GRU
# ---------------------------------------------------------------------------
class DoomPolicy(nn.Module):
    """Recurrent actor-critic for DOOM.

    Actor outputs factorised action distributions:
      - Categorical: move (3), strafe (3), turn (3)
      - Bernoulli: attack, use, next_weapon
    """

    def __init__(
        self,
        ray_dim: int = 64,
        entity_dim: int = 64,
        vitals_dim: int = 32,
        gru_hidden: int = 256,
        gru_layers: int = 1,
        use_memory: bool = False,
        memory_slots: int = 24,
        memory_dim: int = 64,
    ):
        super().__init__()
        self.ray_dim = ray_dim
        self.entity_dim = entity_dim
        self.vitals_dim = vitals_dim
        self.gru_hidden_size = gru_hidden
        self.gru_layers = gru_layers
        self.use_memory = use_memory
        self.memory_slots = memory_slots
        self.memory_dim = memory_dim

        self.ray_enc = RayEncoder(out_dim=ray_dim)
        self.entity_enc = EntityEncoder(out_dim=entity_dim)
        self.vitals_enc = VitalsEncoder(out_dim=vitals_dim)

        fused_dim = ray_dim + entity_dim + vitals_dim
        self.fusion = _make_mlp([fused_dim, gru_hidden], out_act=True, norm=True)
        self.gru = nn.GRU(gru_hidden, gru_hidden, num_layers=gru_layers, batch_first=True)

        self.memory: Optional[EpisodicMemory] = (
            EpisodicMemory(gru_hidden, num_slots=memory_slots, slot_dim=memory_dim)
            if use_memory
            else None
        )

        self.head_move = nn.Linear(gru_hidden, MOVE_CHOICES)
        self.head_strafe = nn.Linear(gru_hidden, STRAFE_CHOICES)
        self.head_turn = nn.Linear(gru_hidden, TURN_CHOICES)
        self.head_binary = nn.Linear(gru_hidden, NUM_BINARY_ACTIONS)
        self.critic = nn.Linear(gru_hidden, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for head in (self.head_move, self.head_strafe, self.head_turn, self.head_binary):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        # Keep initial USE and SELECT_NEXT_WEAPON probs modest so doors aren't immediately
        # reversed and weapons aren't stuck in constant switch animations during early exploration.
        with torch.no_grad():
            self.head_binary.bias.copy_(torch.tensor([-0.2, -0.3, -2.0]))
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def initial_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return zero GRU hidden state: (num_layers, B, H)."""
        return torch.zeros(self.gru_layers, batch_size, self.gru_hidden_size, device=device, dtype=torch.float32)

    def initial_memory(self, batch_size: int = 1, device: torch.device | str = "cpu") -> Optional[torch.Tensor]:
        if self.memory is None:
            return None
        return self.memory.initial_memory(batch_size, device=device)

    def _encode_obs(self, obs: dict, prev_action: torch.Tensor) -> torch.Tensor:
        ray_feat = self.ray_enc(obs["ray_distance"], obs["ray_hit_type"])
        ent_feat = self.entity_enc(obs["entity_features"], obs["entity_type"], obs["entity_mask"])
        vit_feat = self.vitals_enc(obs["vitals"], prev_action)
        fused = torch.cat([ray_feat, ent_feat, vit_feat], dim=-1)
        return self.fusion(fused)

    def _heads(self, out: torch.Tensor) -> tuple[dict, torch.Tensor]:
        action_dist = {
            "move_logits": self.head_move(out),
            "strafe_logits": self.head_strafe(out),
            "turn_logits": self.head_turn(out),
            "binary_logits": self.head_binary(out),
        }
        value = self.critic(out).squeeze(-1)
        return action_dist, value

    def forward(
        self,
        obs: dict,
        prev_action: torch.Tensor,
        hx: torch.Tensor,
        done_mask: Optional[torch.Tensor] = None,
        mem: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ):
        """Single-step forward for inference and rollout collection.

        done_mask: (B,) bool — True if episode just started (resets recurrent state).
        """
        B = prev_action.shape[0]
        if done_mask is not None and done_mask.any():
            keep = (~done_mask).float()
            hx = hx * keep.view(1, B, 1)
            if mem is not None:
                mem = mem * keep.view(B, 1, 1)

        feat = self._encode_obs(obs, prev_action).unsqueeze(1)  # (B, 1, H)
        out, hx_new = self.gru(feat, hx)
        out = out.squeeze(1)  # (B, H)

        mem_new = mem
        if self.memory is not None:
            if mem is None:
                mem = self.memory.initial_memory(B, device=out.device)
            out, mem_new = self.memory.step(out, mem)

        action_dist, value = self._heads(out)
        if return_latent:
            return action_dist, value, hx_new, mem_new, out
        if self.use_memory:
            return action_dist, value, hx_new, mem_new
        return action_dist, value, hx_new

    def forward_sequence(
        self,
        obs_seq: dict,
        prev_action_seq: torch.Tensor,
        hx: torch.Tensor,
        episode_starts: torch.Tensor,
        mem: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ):
        """Vectorized sequence forward for recurrent PPO (truncated BPTT).

        obs_seq:         each tensor (B, T, ...)
        prev_action_seq: (B, T, 9)
        hx:              (num_layers, B, H) initial hidden state for chunk
        episode_starts:  (B, T) bool — True where a new episode begins at step t
        """
        B, T = prev_action_seq.shape[:2]

        # Vectorize observation encoding over B*T in one GPU/CPU call
        flat_obs = {k: v.reshape(B * T, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_prev = prev_action_seq.reshape(B * T, NUM_BUTTONS)
        feats = self._encode_obs(flat_obs, flat_prev).reshape(B, T, self.gru_hidden_size)

        # Run GRU across contiguous spans between episode resets
        has_reset = episode_starts.any(dim=0)  # (T,)
        if not has_reset.any():
            out_seq, hx = self.gru(feats, hx)
        else:
            reset_steps = torch.nonzero(has_reset, as_tuple=False).flatten().tolist()
            outputs = []
            cur = 0
            for t in reset_steps:
                if t > cur:
                    seg, hx = self.gru(feats[:, cur:t, :], hx)
                    outputs.append(seg)
                keep = (~episode_starts[:, t]).float().view(1, B, 1)
                hx = hx * keep
                cur = t
            if cur < T:
                seg, hx = self.gru(feats[:, cur:T, :], hx)
                outputs.append(seg)
            out_seq = torch.cat(outputs, dim=1)  # (B, T, H)

        mem_new = mem
        if self.memory is not None:
            if mem is None:
                mem = self.memory.initial_memory(B, device=out_seq.device)
            mem_outs = []
            for t in range(T):
                if episode_starts[:, t].any():
                    mem = mem * (~episode_starts[:, t]).float().view(B, 1, 1)
                h_t, mem = self.memory.step(out_seq[:, t, :], mem)
                mem_outs.append(h_t)
            out_seq = torch.stack(mem_outs, dim=1)
            mem_new = mem

        action_dists, values = self._heads(out_seq)
        if return_latent:
            return action_dists, values, hx, mem_new, out_seq
        if self.use_memory:
            return action_dists, values, hx, mem_new
        return action_dists, values, hx


# ---------------------------------------------------------------------------
# Action sampling and decoding
# ---------------------------------------------------------------------------
def sample_action(
    action_dist: dict,
    deterministic: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[dict, torch.Tensor]:
    """Sample or argmax actions from the factorised distribution."""
    # Treat the three categorical heads as a small batch. This keeps inference
    # reproducible while replacing three separate sampling launches with one.
    categorical_logits = torch.stack(
        (
            action_dist["move_logits"],
            action_dist["strafe_logits"],
            action_dist["turn_logits"],
        ),
        dim=-2,
    )
    if deterministic:
        categorical = categorical_logits.argmax(dim=-1)
        binary = (action_dist["binary_logits"] > 0).long()
    elif generator is not None:
        probs = F.softmax(categorical_logits, dim=-1)
        categorical = torch.multinomial(
            probs.reshape(-1, probs.shape[-1]), 1, generator=generator
        ).reshape(probs.shape[:-1])
        binary = torch.bernoulli(torch.sigmoid(action_dist["binary_logits"]), generator=generator).long()
    else:
        categorical = torch.distributions.Categorical(logits=categorical_logits).sample()
        binary = torch.distributions.Bernoulli(logits=action_dist["binary_logits"]).sample().long()

    raw_actions = {
        "move": categorical[..., 0],
        "strafe": categorical[..., 1],
        "turn": categorical[..., 2],
        "binary": binary,
    }
    buttons = decode_buttons(raw_actions)
    return raw_actions, buttons


def decode_buttons(raw: dict) -> torch.Tensor:
    """Convert factorised action indices to 9-button MultiBinary."""
    move = raw["move"]
    strafe = raw["strafe"]
    turn = raw["turn"]
    binary = raw["binary"]

    buttons = torch.zeros(*move.shape, NUM_BUTTONS, dtype=torch.long, device=move.device)
    buttons[..., 0] = (move == 0).long()    # MOVE_FORWARD
    buttons[..., 1] = (move == 1).long()    # MOVE_BACKWARD
    buttons[..., 2] = (strafe == 0).long()  # MOVE_LEFT
    buttons[..., 3] = (strafe == 1).long()  # MOVE_RIGHT
    buttons[..., 4] = (turn == 0).long()    # TURN_LEFT
    buttons[..., 5] = (turn == 1).long()    # TURN_RIGHT
    buttons[..., 6] = binary[..., 0]        # ATTACK
    buttons[..., 7] = binary[..., 1]        # USE
    buttons[..., 8] = binary[..., 2]        # SELECT_NEXT_WEAPON
    return buttons


def log_prob_action(action_dist: dict, raw_actions: dict) -> torch.Tensor:
    lp_move = torch.distributions.Categorical(logits=action_dist["move_logits"]).log_prob(raw_actions["move"])
    lp_strafe = torch.distributions.Categorical(logits=action_dist["strafe_logits"]).log_prob(raw_actions["strafe"])
    lp_turn = torch.distributions.Categorical(logits=action_dist["turn_logits"]).log_prob(raw_actions["turn"])
    lp_binary = torch.distributions.Bernoulli(logits=action_dist["binary_logits"]).log_prob(
        raw_actions["binary"].float()
    ).sum(dim=-1)
    return lp_move + lp_strafe + lp_turn + lp_binary


def entropy_action(action_dist: dict) -> torch.Tensor:
    ent_move = torch.distributions.Categorical(logits=action_dist["move_logits"]).entropy()
    ent_strafe = torch.distributions.Categorical(logits=action_dist["strafe_logits"]).entropy()
    ent_turn = torch.distributions.Categorical(logits=action_dist["turn_logits"]).entropy()
    ent_binary = torch.distributions.Bernoulli(logits=action_dist["binary_logits"]).entropy().sum(dim=-1)
    return ent_move + ent_strafe + ent_turn + ent_binary


# ---------------------------------------------------------------------------
# Observation preprocessing (numpy -> torch dict)
# ---------------------------------------------------------------------------
def preprocess_obs(obs: dict, device: torch.device | str = "cpu") -> dict:
    """Convert a single DoomEnv observation dict to batched tensors (B=1)."""
    def to_t(x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=device).unsqueeze(0)

    return {
        "ray_distance": to_t(obs["rays"]["distance"]),
        "ray_hit_type": to_t(obs["rays"]["hit_type"], torch.long),
        "entity_features": to_t(obs["visible_entities"]["features"]),
        "entity_type": to_t(obs["visible_entities"]["entity_type"], torch.long),
        "entity_mask": to_t(obs["visible_entities"]["mask"]),
        "vitals": to_t(obs["vitals"]),
    }


def preprocess_obs_batch(obs_list: list[dict], device: torch.device | str = "cpu") -> dict:
    """Preprocess a list of observation dicts into batched tensors."""
    return {
        "ray_distance": torch.as_tensor(np.stack([o["rays"]["distance"] for o in obs_list]), dtype=torch.float32, device=device),
        "ray_hit_type": torch.as_tensor(np.stack([o["rays"]["hit_type"] for o in obs_list]), dtype=torch.long, device=device),
        "entity_features": torch.as_tensor(np.stack([o["visible_entities"]["features"] for o in obs_list]), dtype=torch.float32, device=device),
        "entity_type": torch.as_tensor(np.stack([o["visible_entities"]["entity_type"] for o in obs_list]), dtype=torch.long, device=device),
        "entity_mask": torch.as_tensor(np.stack([o["visible_entities"]["mask"] for o in obs_list]), dtype=torch.float32, device=device),
        "vitals": torch.as_tensor(np.stack([o["vitals"] for o in obs_list]), dtype=torch.float32, device=device),
    }


def policy_config_from_checkpoint(ckpt: dict) -> dict:
    """Extract architecture kwargs from a saved checkpoint dict."""
    return {
        "ray_dim": int(ckpt.get("ray_dim", 64)),
        "entity_dim": int(ckpt.get("entity_dim", 64)),
        "vitals_dim": int(ckpt.get("vitals_dim", 32)),
        "gru_hidden": int(ckpt.get("gru_hidden_size", 256)),
        "gru_layers": int(ckpt.get("gru_layers", 1)),
        "use_memory": bool(ckpt.get("use_memory", False)),
        "memory_slots": int(ckpt.get("memory_slots", 24)),
        "memory_dim": int(ckpt.get("memory_dim", 64)),
    }
