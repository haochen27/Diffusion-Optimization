"""Microscopy diffusion prior: ported UNet + EDM preconditioner.

State-dict layout matches the upstream Lightning checkpoint produced by the
diffusion-prior repo, so checkpoints saved as `edm_preconditioner.model.*` /
`model.*` load cleanly via `MicroscopyEDMPrecond`.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, max_period: int = 10000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim, bias=True),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim, bias=True),
        )

    def _build_sinusoidal(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.embedding_dim // 2
        device = timesteps.device
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=device) / half
        )
        args = timesteps[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.embedding_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        base = self._build_sinusoidal(t)
        return self.mlp(base)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_ch)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        t_bias = self.time_proj(t_emb).view(t_emb.shape[0], -1, 1, 1)
        h = h + t_bias
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.op = nn.ConvTranspose2d(ch, ch, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class MidAttnBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = self.norm(x)
        y = y.permute(0, 2, 3, 1).reshape(b, h * w, c)
        y, _ = self.attn(y, y, y, need_weights=False)
        y = y.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + y


class MicroscopyUNet(nn.Module):
    """Minimal U-Net for diffusion. Signature forward(x, t, y=None)."""

    def __init__(
        self,
        dim: int = 64,
        dim_mults=(1, 2, 4, 8, 8),
        channels: int = 1,
        out_dim: Optional[int] = 1,
        resnet_block_groups: int = 8,
        mid_attn: bool = True,
        attn_heads: int = 4,
        time_embedding_dim: int = 256,
    ):
        super().__init__()
        self.in_channels = channels
        self.out_channels = out_dim or channels
        self.time_mlp = SinusoidalTimeEmbedding(time_embedding_dim)
        self.groups = resnet_block_groups

        levels = [dim * m for m in dim_mults]
        n_levels = len(levels)

        self.enc_in = nn.Conv2d(self.in_channels, levels[0], kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.skips_channels = []

        cur_ch = levels[0]
        for i, ch in enumerate(levels):
            self.down_blocks.append(ResidualBlock(cur_ch, ch, time_embedding_dim, groups=self.groups))
            self.skips_channels.append(ch)
            cur_ch = ch
            if i < n_levels - 1:
                self.downsamples.append(Downsample(cur_ch))

        mid_ch = levels[-1]
        self.mid1 = ResidualBlock(cur_ch, mid_ch, time_embedding_dim, groups=self.groups)
        self.mid2 = ResidualBlock(mid_ch, mid_ch, time_embedding_dim, groups=self.groups)
        self.mid_attn = MidAttnBlock(mid_ch, heads=attn_heads) if mid_attn else None

        self.upsamples = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for i in reversed(range(n_levels - 1)):
            self.upsamples.append(Upsample(cur_ch))
            cat_ch = cur_ch + self.skips_channels[i]
            out_ch = levels[i]
            self.up_blocks.append(ResidualBlock(cat_ch, out_ch, time_embedding_dim, groups=self.groups))
            cur_ch = out_ch

        self.out_norm = nn.GroupNorm(num_groups=self.groups, num_channels=cur_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(cur_ch, self.out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        t_emb = self.time_mlp(t)

        h = self.enc_in(x)
        skips = []
        for i, block in enumerate(self.down_blocks):
            h = block(h, t_emb)
            skips.append(h)
            if i < len(self.downsamples):
                h = self.downsamples[i](h)

        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)
        if self.mid_attn is not None:
            h = self.mid_attn(h)

        for i, (up, block) in enumerate(zip(self.upsamples, self.up_blocks)):
            h = up(h)
            skip = skips[-(i + 2)]
            h = torch.cat([h, skip], dim=1)
            h = block(h, t_emb)

        return self.out_conv(self.out_act(self.out_norm(h)))


class MicroscopyEDMPrecond(nn.Module):
    """EDM preconditioner wrapping MicroscopyUNet. Compatible with InverseBench's
    forward signature (x, sigma, class_labels=None, **model_kwargs)."""

    def __init__(
        self,
        img_resolution: int = 512,
        img_channels: int = 1,
        label_dim: int = 0,
        use_fp16: bool = False,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        sigma_data: float = 0.4,
        dim: int = 64,
        dim_mults=(1, 2, 4, 8, 8),
        time_embedding_dim: int = 256,
        mid_attn: bool = True,
        attn_heads: int = 4,
        resnet_block_groups: int = 8,
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = MicroscopyUNet(
            dim=dim,
            dim_mults=tuple(dim_mults),
            channels=img_channels,
            out_dim=img_channels,
            resnet_block_groups=resnet_block_groups,
            mid_attn=mid_attn,
            attn_heads=attn_heads,
            time_embedding_dim=time_embedding_dim,
        )

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten())
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
