"""Model architecture for generative baseball model.

MLP baseline with player encoders. Transformer upgrade path included
but not active by default.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .data import STATE_DIM, PlayerStatsLookup

NUM_OUTCOMES = 13  # PAOutcome enum size

# Empirical class frequencies from 2024 data (used for bias init + class weights)
# Order matches PAOutcome enum: K, GO, FO, DP, SF, SB, BB, 1B, 2B, 3B, HR, FC, Other
DEFAULT_CLASS_FREQS = np.array([
    0.226, 0.192, 0.234, 0.020, 0.007, 0.002,
    0.091, 0.148, 0.043, 0.004, 0.030, 0.002, 0.001,
], dtype=np.float32)


@dataclass
class ModelConfig:
    d_player: int = 32
    hidden_dim: int = 128
    n_hidden: int = 2
    dropout: float = 0.1
    batter_input_dim: int = PlayerStatsLookup.BATTER_DIM  # 3
    pitcher_input_dim: int = PlayerStatsLookup.PITCHER_DIM  # 3
    n_outcomes: int = NUM_OUTCOMES
    init_bias_to_prior: bool = True  # initialize output bias to log(class_freq)
    class_freqs: np.ndarray | None = None  # override default class frequencies


class PlayerEncoder(nn.Module):
    """Encode player stats into a fixed-size embedding."""

    def __init__(self, input_dim: int, d_player: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_player),
            nn.GELU(),
            nn.Linear(d_player, d_player),
            nn.LayerNorm(d_player),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaseballMLP(nn.Module):
    """MLP baseline: predict PA outcome from state + player embeddings.

    Each PA prediction is independent given the state + player identity.
    The game state (base-out-inning-score + batting order) captures nearly
    all decision-relevant information (baseball is nearly Markov).
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        self.batter_encoder = PlayerEncoder(config.batter_input_dim, config.d_player)
        self.pitcher_encoder = PlayerEncoder(config.pitcher_input_dim, config.d_player)

        input_dim = STATE_DIM + config.d_player * 2  # state + batter + pitcher

        layers = []
        for i in range(config.n_hidden):
            layers.extend([
                nn.Linear(input_dim if i == 0 else config.hidden_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            ])
        self.trunk = nn.Sequential(*layers)

        self.head = nn.Linear(config.hidden_dim, config.n_outcomes)

        # Initialize output bias to log(class_freq) so the model starts
        # predicting the correct marginal distribution. Without this,
        # the model wastes capacity learning base rates from random init.
        if config.init_bias_to_prior:
            freqs = config.class_freqs if config.class_freqs is not None else DEFAULT_CLASS_FREQS
            freqs = np.clip(freqs, 1e-6, 1.0)
            freqs = freqs / freqs.sum()
            with torch.no_grad():
                self.head.bias.copy_(torch.from_numpy(np.log(freqs).astype(np.float32)))

    def forward(
        self,
        states: torch.Tensor,       # [B, T, state_dim]
        batter_stats: torch.Tensor,  # [B, T, batter_input_dim]
        pitcher_stats: torch.Tensor, # [B, T, pitcher_input_dim]
    ) -> torch.Tensor:
        """Returns logits [B, T, n_outcomes]."""
        bat_emb = self.batter_encoder(batter_stats)   # [B, T, d_player]
        pit_emb = self.pitcher_encoder(pitcher_stats)  # [B, T, d_player]
        x = torch.cat([states, bat_emb, pit_emb], dim=-1)
        x = self.trunk(x)
        return self.head(x)

    def predict_step(
        self,
        state: torch.Tensor,        # [B, state_dim]
        batter_stats: torch.Tensor,  # [B, batter_input_dim]
        pitcher_stats: torch.Tensor, # [B, pitcher_input_dim]
    ) -> torch.Tensor:
        """Single-step prediction for simulation. Returns logits [B, n_outcomes]."""
        bat_emb = self.batter_encoder(batter_stats)
        pit_emb = self.pitcher_encoder(pitcher_stats)
        x = torch.cat([state, bat_emb, pit_emb], dim=-1)
        x = self.trunk(x)
        return self.head(x)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
