"""Asymmetric privileged critic for training only (never loaded at evaluation).

Actor consumes ONLY official DoomEnv observations (submission/model.py).
During training, PrivilegedCritic takes the observation-only GRU latent plus
normalized privileged training features (spawn-relative position, heading change,
health, kills, damage, keys, exploration cells, opened doors, episode progress).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from training.rewards import PRIV_FEATURE_DIM, extract_privileged_features


class PrivilegedCritic(nn.Module):
    """Training-only value head combining GRU latent with privileged state."""

    def __init__(self, gru_hidden: int = 256, priv_in_dim: int = PRIV_FEATURE_DIM, priv_dim: int = 32):
        super().__init__()
        self.priv_enc = nn.Sequential(
            nn.Linear(priv_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, priv_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(gru_hidden + priv_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head[-1].weight, gain=1.0)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, gru_latent: torch.Tensor, priv_features: torch.Tensor) -> torch.Tensor:
        """
        gru_latent:    (..., gru_hidden)
        priv_features: (..., PRIV_FEATURE_DIM)
        Returns:       (...,) scalar value estimate
        """
        p = self.priv_enc(priv_features)
        return self.head(torch.cat([gru_latent, p], dim=-1)).squeeze(-1)


class MemoryAuxHead(nn.Module):
    """Training-only auxiliary head supervising episodic recall of keys, doors, and exploration."""

    def __init__(self, gru_hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(gru_hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [any_key_held, any_door_opened, cells_visited_norm]
        )

    def loss(self, latent_seq: torch.Tensor, priv_seq: torch.Tensor) -> torch.Tensor:
        """Compute auxiliary recall loss from GRU/memory latent and privileged targets."""
        pred = self.net(latent_seq)
        any_key = (priv_seq[..., 9:15].sum(dim=-1) > 0.5).float()
        any_door = (priv_seq[..., 16] > 0.0).float()
        cells_norm = priv_seq[..., 15]

        bce = nn.functional.binary_cross_entropy_with_logits
        l_key = bce(pred[..., 0], any_key)
        l_door = bce(pred[..., 1], any_door)
        l_cells = nn.functional.mse_loss(pred[..., 2], cells_norm)
        return l_key + l_door + 0.5 * l_cells
