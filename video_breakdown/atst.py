"""ATST-Frame, a transformer that scores 447 kinds of sound every 40 ms.

Inference-only version of the model in https://github.com/fschmid56/PretrainedSED (MIT licence,
see models/LICENSE-pretrained-sed.txt). Layer names match its published weights.
"""

from __future__ import annotations

import torch
from torch import nn
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

CLASSES = 447
WINDOW = 160000        # samples: the model was trained on 10 s at 16 kHz
FRAMES = 250           # frames per window
MELS, PATCH = 64, 4


class Attention(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(size, size * 3, bias=False)
        self.proj = nn.Linear(size, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(size, size * 4), nn.Linear(size * 4, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(nn.functional.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(size, eps=1e-6), Attention(size, heads)
        self.norm2, self.mlp = nn.LayerNorm(size, eps=1e-6), Mlp(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Patches(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.patch_embed = nn.Linear(MELS * PATCH, size)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        b, _, t = mel.shape
        t -= t % PATCH
        return self.patch_embed(mel[:, :, :t].reshape(b, MELS, t // PATCH, PATCH).transpose(1, 2).flatten(2))


class Encoder(nn.Module):
    def __init__(self, size: int, depth: int, heads: int):
        super().__init__()
        self.patch_embed = Patches(size)
        self.mask_embed = nn.Parameter(torch.zeros(1, 1, size))  # only used in training; kept for the weights
        self.pos_embed = nn.Parameter(torch.zeros(1, FRAMES + 1, size))
        self.blocks = nn.ModuleList(Block(size, heads) for _ in range(depth))
        self.norm_frame = nn.LayerNorm(size, eps=1e-6)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(mel)
        x = x + self.pos_embed[:, 1:x.shape[1] + 1]
        for block in self.blocks:
            x = block(x)
        return self.norm_frame(x)


class SoundModel(nn.Module):
    def __init__(self, size: int = 768, depth: int = 12, heads: int = 12):
        super().__init__()
        self.mel = MelSpectrogram(16000, f_min=60, f_max=7800, hop_length=160, win_length=1024, n_fft=1024, n_mels=MELS)
        self.decibels = AmplitudeToDB(stype="power", top_db=80)
        self.atst = Encoder(size, depth, heads)
        self.strong_head = nn.Linear(size, CLASSES)

    def load(self, weights: dict[str, torch.Tensor]) -> "SoundModel":
        named = {k.removeprefix("model."): v for k, v in weights.items()
                 if not k.startswith("weak_head.") and "atst_mel" not in k}
        missing, unexpected = self.load_state_dict(named, strict=False)
        if unexpected or any(not k.startswith("mel.") for k in missing):
            raise RuntimeError(f"These sound weights do not fit the model: {unexpected or missing}")
        return self.eval()

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """(batch, WINDOW) samples to (batch, FRAMES, CLASSES) scores between 0 and 1."""
        mel = self.decibels(self.mel(audio)).clamp(-50, 80)
        mel = (mel + 79.6482) / (50.6842 + 79.6482) * 2 - 1
        return self.strong_head(self.atst(mel)).sigmoid()
