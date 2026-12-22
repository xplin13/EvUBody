"""ViT-H image encoder used in SMPLest-X."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

WIDTH = 1280


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 16, 80).permute(2, 0, 3, 1, 4).unbind()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
            y = F.scaled_dot_product_attention(q, k, v, scale=80**-0.5)
        return self.proj(y.transpose(1, 2).reshape(b, n, WIDTH))


class Block(nn.Module):
    def __init__(self, drop_path):
        super().__init__()
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = Attention()
        self.mlp = nn.Sequential()
        self.mlp.add_module("fc1", nn.Linear(WIDTH, 4 * WIDTH))
        self.mlp.add_module("act", nn.GELU())
        self.mlp.add_module("fc2", nn.Linear(4 * WIDTH, WIDTH))

    def residual(self, branch):
        if self.training and self.drop_path:
            keep = 1 - self.drop_path
            mask = branch.new_empty((len(branch), 1, 1)).bernoulli_(keep)
            return branch * mask.div_(keep)
        return branch

    def forward(self, x):
        x = x + self.residual(self.attn(self.norm1(x)))
        return x + self.residual(self.mlp(self.norm2(x)))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential()
        self.patch_embed.add_module(
            "proj", nn.Conv2d(3, WIDTH, 16, stride=16, padding=2)
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 193, WIDTH))
        self.task_tokens = nn.Parameter(torch.zeros(1, 80, WIDTH))
        self.blocks = nn.Sequential(*(Block(0.55 * i / 31) for i in range(32)))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.task_tokens, std=0.02)
        self.last_norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def forward(self, image):
        b = len(image)
        patches = self.patch_embed(image).flatten(2).transpose(1, 2)
        patches = patches + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        x = torch.cat([self.task_tokens.expand(b, -1, -1), patches], dim=1)
        if self.training and torch.is_grad_enabled():
            for block in self.blocks:
                x = checkpoint(block, x, use_reentrant=False)
        else:
            x = self.blocks(x)
        encoded = self.last_norm(x)[:, 80:]
        return encoded.transpose(1, 2).reshape(b, WIDTH, 16, 12).contiguous()
