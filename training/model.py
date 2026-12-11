import math

import torch
from torch import nn
import torch.nn.functional as F


def sinusoidal_embedding(values: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000) / max(half - 1, 1)
    frequencies = torch.exp(torch.arange(half, device=values.device) * -scale)
    angles = values.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class FiLMResBlock3D(nn.Module):
    def __init__(self, channels: int, condition_dim: int):
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.condition = nn.Linear(condition_dim, channels * 2)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.condition(F.silu(condition)).chunk(2, dim=1)
        h = self.norm2(h)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(h))
        return x + h * 0.5


class TextVideoDenoiser(nn.Module):
    """Small RGB-space 3D denoiser; all parameters start from random initialization."""

    def __init__(
        self,
        base_channels: int = 32,
        text_vocab_size: int = 257,
        text_dim: int = 128,
        time_dim: int = 128,
    ):
        super().__init__()
        channels = base_channels
        self.token_embedding = nn.Embedding(text_vocab_size, text_dim, padding_idx=0)
        self.text_projection = nn.Sequential(
            nn.Linear(text_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.time_projection = nn.Sequential(
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )
        self.input = nn.Conv3d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList(
            [FiLMResBlock3D(channels, time_dim) for _ in range(4)]
        )
        self.output_norm = nn.GroupNorm(min(8, channels), channels)
        self.output = nn.Conv3d(channels, 3, 3, padding=1)

    def forward(
        self,
        noisy_video: torch.Tensor,
        timesteps: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        token_features = self.token_embedding(token_ids)
        mask = (token_ids != 0).float().unsqueeze(-1)
        pooled_text = (token_features * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        text_condition = self.text_projection(pooled_text)
        time_condition = self.time_projection(
            sinusoidal_embedding(timesteps, self.time_projection[0].in_features)
        )
        condition = text_condition + time_condition

        h = self.input(noisy_video)
        for block in self.blocks:
            h = block(h, condition)
        return self.output(F.silu(self.output_norm(h)))


def encode_caption(caption: str, max_length: int = 128) -> torch.Tensor:
    """UTF-8 byte tokenizer. 0 is padding; byte values are shifted by one."""
    raw = caption.encode("utf-8")[:max_length]
    ids = [byte + 1 for byte in raw]
    ids += [0] * (max_length - len(ids))
    return torch.tensor(ids, dtype=torch.long)
