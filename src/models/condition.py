from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.LayerNorm(channels),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
        )
        self.out_norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.net[0](x.transpose(1, 2)).transpose(1, 2)
        y = self.net[1](y)
        y = self.net[2](y)
        y = self.net[3](y.transpose(1, 2)).transpose(1, 2)
        return self.out_norm(residual + y)


class RawConditionEstimator(nn.Module):
    """Estimate noise-conditioned cues from raw noisy WavLM frame states."""

    def __init__(
        self,
        hidden_size: int,
        raw_condition_dim: int = 64,
        num_distill_layers: int = 12,
        num_snr_classes: int = 0,
        num_noise_classes: int = 0,
        use_aux_snr: bool = False,
        use_aux_noise: bool = False,
        layer_weight_temperature: float = 3.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.raw_condition_dim = int(raw_condition_dim)
        self.num_distill_layers = int(num_distill_layers)
        self.num_snr_classes = int(num_snr_classes)
        self.num_noise_classes = int(num_noise_classes)
        self.use_aux_snr = bool(use_aux_snr)
        self.use_aux_noise = bool(use_aux_noise)
        self.layer_weight_temperature = max(1e-3, float(layer_weight_temperature))

        self.temporal = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            _TemporalResidualBlock(self.hidden_size),
            _TemporalResidualBlock(self.hidden_size),
        )
        self.attn = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.Tanh(),
            nn.Linear(self.hidden_size // 2, 1),
        )
        self.shared = nn.Sequential(
            nn.LayerNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.raw_condition_dim),
            nn.GELU(),
            nn.LayerNorm(self.raw_condition_dim),
        )
        self.layer_head = nn.Linear(self.raw_condition_dim, self.num_distill_layers)
        self.snr_head = (
            nn.Linear(self.raw_condition_dim, self.num_snr_classes)
            if self.use_aux_snr and self.num_snr_classes > 0
            else None
        )
        self.noise_head = (
            nn.Linear(self.raw_condition_dim, self.num_noise_classes)
            if self.use_aux_noise and self.num_noise_classes > 0
            else None
        )

    def _attentive_stats(
        self, hidden: torch.Tensor, feature_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        attn_logits = self.attn(hidden).squeeze(-1)
        if feature_mask is not None:
            mask = feature_mask.to(device=hidden.device, dtype=torch.bool)
            if mask.shape[1] != hidden.shape[1]:
                if mask.shape[1] > hidden.shape[1]:
                    mask = mask[:, : hidden.shape[1]]
                else:
                    pad = hidden.shape[1] - mask.shape[1]
                    mask = F.pad(mask, (0, pad), value=False)
            attn_logits = attn_logits.masked_fill(~mask, torch.finfo(attn_logits.dtype).min)
        weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        mean = (hidden * weights).sum(dim=1)
        var = ((hidden - mean.unsqueeze(1)).pow(2) * weights).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)

    def forward(
        self, hidden: torch.Tensor, feature_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, Optional[torch.Tensor]]:
        hidden = self.temporal(hidden)
        stats = self._attentive_stats(hidden, feature_mask)
        shared = self.shared(stats)
        cond_feat = self.cond_proj(shared)
        layer_logits = self.layer_head(cond_feat)
        return {
            "cond_feat": cond_feat,
            "snr_logits": self.snr_head(cond_feat) if self.snr_head is not None else None,
            "noise_logits": self.noise_head(cond_feat) if self.noise_head is not None else None,
            "layer_logits": layer_logits,
            "layer_weights_dynamic": torch.softmax(
                layer_logits / self.layer_weight_temperature, dim=-1
            ),
        }
