#!/usr/bin/env python3
"""
xpworld_world_model/model.py
Trajectory prediction Transformer — the heart of XP World Model.
Input:   past N frames of object tracks (positions, velocities)
Output:  future M frames of predicted positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""

    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """
        Args:
            x: (B, T, d_model)
        Returns:
            x + positional encoding: (B, T, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class TrajectoryTransformer(nn.Module):
    """
    Transformer-based trajectory prediction model.

    Architecture:
      Input (B, obs_len, input_dim)
        -> Linear projection to d_model
        -> Positional encoding
        -> Transformer Encoder (memory)
        -> Transformer Decoder (autoregressive generation)
        -> Linear projection to output_dim

    This is the core "world model" that learns how objects move in the world.
    """

    def __init__(
        self,
        input_dim=3,          # (x, y, heading) or (x, y, speed)
        output_dim=2,         # predicted (x, y)
        d_model=128,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        obs_len=50,           # past timesteps
        pred_len=30,          # future timesteps
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.obs_len = obs_len
        self.pred_len = pred_len

        # ---- Input projection ----
        self.input_proj = nn.Linear(input_dim, d_model)

        # ---- Positional encoding ----
        self.pos_encoder = PositionalEncoding(d_model, max_len=obs_len + pred_len)

        # ---- Transformer Encoder ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        # ---- Transformer Decoder ----
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        # ---- Output projection ----
        self.output_proj = nn.Linear(d_model, output_dim)

        # ---- Learnable query tokens for decoder ----
        # Each query corresponds to one future timestep
        self.query_tokens = nn.Parameter(
            torch.randn(1, pred_len, d_model) * 0.02
        )

        # ---- Uncertainty head (optional) ----
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable training."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, obs_trajectory):
        """
        Predict future trajectory from past observations.

        Args:
            obs_trajectory: (B, obs_len, input_dim)
                Past trajectory: [x, y, heading] at each timestep.

        Returns:
            pred_trajectory: (B, pred_len, output_dim)
                Predicted future [x, y] positions.
            confidence: (B, pred_len, 1)
                Per-timestep prediction confidence.
        """
        B = obs_trajectory.size(0)

        # ---- Encode past trajectory ----
        x = self.input_proj(obs_trajectory)  # (B, obs_len, d_model)
        x = self.pos_encoder(x)
        memory = self.encoder(x)  # (B, obs_len, d_model)

        # ---- Decode: generate future trajectory ----
        # Expand learnable queries to batch
        queries = self.query_tokens.expand(B, -1, -1)  # (B, pred_len, d_model)
        queries = self.pos_encoder(queries)

        decoder_output = self.decoder(
            tgt=queries,
            memory=memory,
        )  # (B, pred_len, d_model)

        # ---- Project to output space ----
        pred_trajectory = self.output_proj(decoder_output)  # (B, pred_len, 2)
        confidence = self.confidence_head(decoder_output)    # (B, pred_len, 1)

        return pred_trajectory, confidence

    def predict_single(self, history_np):
        """
        Convenience method for single-track inference from numpy.

        Args:
            history_np: numpy array (obs_len, input_dim)

        Returns:
            pred_np: numpy array (pred_len, 2)
            conf_np: numpy array (pred_len,)
        """
        self.eval()
        with torch.no_grad():
            obs = torch.from_numpy(history_np).float().unsqueeze(0)
            if next(self.parameters()).is_cuda:
                obs = obs.cuda()
            pred, conf = self.forward(obs)
            pred_np = pred.squeeze(0).cpu().numpy()
            conf_np = conf.squeeze(-1).squeeze(0).cpu().numpy()
        return pred_np, conf_np


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

class TrajectoryLoss(nn.Module):
    """Combined MSE + smoothness + confidence loss."""

    def __init__(self, smoothness_weight=0.1, confidence_weight=0.05):
        super().__init__()
        self.smoothness_weight = smoothness_weight
        self.confidence_weight = confidence_weight

    def forward(self, pred, target, confidence):
        """
        Args:
            pred: (B, pred_len, 2) predicted trajectory
            target: (B, pred_len, 2) ground truth trajectory
            confidence: (B, pred_len, 1) predicted confidence
        """
        # Position error
        pos_loss = F.mse_loss(pred, target)

        # Smoothness: penalize large accelerations
        accel = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
        smooth_loss = torch.mean(accel ** 2)

        # Confidence: should be low when error is high
        error = torch.norm(pred - target, dim=-1, keepdim=True)  # (B, pred_len, 1)
        conf_loss = F.mse_loss(confidence, torch.exp(-error))

        total = (
            pos_loss
            + self.smoothness_weight * smooth_loss
            + self.confidence_weight * conf_loss
        )
        return total, {
            'pos_loss': pos_loss.item(),
            'smooth_loss': smooth_loss.item(),
            'conf_loss': conf_loss.item(),
        }


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def create_model(
    input_dim=3,
    output_dim=2,
    d_model=128,
    nhead=8,
    obs_len=50,
    pred_len=30,
    pretrained_path=None,
):
    """Create and optionally load a pretrained TrajectoryTransformer."""
    model = TrajectoryTransformer(
        input_dim=input_dim,
        output_dim=output_dim,
        d_model=d_model,
        nhead=nhead,
        obs_len=obs_len,
        pred_len=pred_len,
    )

    if pretrained_path is not None:
        state_dict = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)

    return model
