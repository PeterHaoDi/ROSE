# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from DINOv3 for ROSE under the DINOv3 License Agreement.
"""Frozen ROSE ViT-L/16. Module names match the original teacher checkpoint."""

import math
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class RotaryEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("periods", torch.empty(16, dtype=torch.bfloat16))

    def forward(self, height, width):
        coords = [
            torch.arange(0.5, n, device=self.periods.device, dtype=self.periods.dtype) / n
            for n in (height, width)
        ]
        grid = torch.stack(torch.meshgrid(*coords, indexing="ij"), dim=-1).flatten(0, 1)
        angles = 2 * math.pi * (2 * grid - 1).unsqueeze(-1) / self.periods
        angles = angles.flatten(1).tile(2)
        return angles.sin(), angles.cos()


def rotate(x, sin, cos):
    # Only patch tokens receive rotary embeddings. Keep the CLS prefix.
    cls, patches = x.to(sin.dtype).split([1, sin.shape[0]], dim=2)
    left, right = patches.chunk(2, dim=-1)
    rotated = patches * cos + torch.cat((-right, left), dim=-1) * sin
    return torch.cat((cls, rotated), dim=2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, rope):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, 16, dim // 16)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(rotate(q, *rope), rotate(k, *rope), v)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            OrderedDict(fc1=nn.Linear(dim, 4 * dim), act=nn.GELU(), fc2=nn.Linear(4 * dim, dim))
        )
        self.ls2 = LayerScale(dim)

    def forward(self, x, rope):
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        return x + self.ls2(self.mlp(self.norm2(x)))


class ROSE(nn.Module):
    feature_dim = 2048

    def __init__(self):
        super().__init__()
        dim = 1024
        self.patch_embed = nn.Sequential(OrderedDict(proj=nn.Conv2d(3, dim, 16, stride=16)))
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        self.rope_embed = RotaryEmbedding()
        self.blocks = nn.ModuleList(Block(dim) for _ in range(24))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    @torch.no_grad()
    def forward(self, images):
        patches = self.patch_embed(images)
        rope = self.rope_embed(*patches.shape[-2:])
        cls = self.cls_token.expand(len(images), -1, -1)
        x = torch.cat((cls, patches.flatten(2).transpose(1, 2)), dim=1)
        for block in self.blocks:
            x = block(x, rope)
        x = self.norm(x)
        return torch.cat((x[:, 0], x[:, 1:].mean(dim=1)), dim=-1).float()


def load_backbone(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("teacher", checkpoint)
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    if any(k.startswith("backbone.") for k in state):
        state = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
    state.pop("mask_token", None)  # Used only during pretraining.
    with torch.device("meta"):
        model = ROSE()
    model.to_empty(device=device)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)
