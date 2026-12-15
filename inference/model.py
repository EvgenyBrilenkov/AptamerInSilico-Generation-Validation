"""WGAN-GP generator used at inference. Same net as dna_seq_gen.py / rna_seq_gen.py."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

SEQ_LEN = 80
NOISE_DIM = 64
VOCABS = {
    "dna": ["A", "C", "G", "T", "X"],
    "rna": ["A", "C", "G", "U", "X"],
}
WEIGHTS = {
    "dna": "generator_dna.pth",
    "rna": "generator_rna.pth",
}
TAU = 0.6
MAX_N = 64


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.c2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.n1 = nn.BatchNorm1d(channels)
        self.n2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.n1(self.c1(x)))
        x = self.n2(self.c2(x))
        return F.relu(x + residual)


class Generator(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.fc = nn.Linear(NOISE_DIM, 128 * (SEQ_LEN // 4))
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv1d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(64, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.res = nn.Sequential(ResBlock(32), ResBlock(32))
        self.out = nn.Conv1d(32, vocab_size, 1)

    def forward(self, z: torch.Tensor, tau: float = TAU, hard: bool = True) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(-1, 128, SEQ_LEN // 4)
        x = self.up(x)
        x = self.res(x)
        x = self.out(x)
        x = x.transpose(1, 2)
        return F.gumbel_softmax(x, tau=tau, hard=hard)


def decode(batch: torch.Tensor, vocab: list[str]) -> list[str]:
    index_to_base = dict(enumerate(vocab))
    sequences = []
    for row in batch.argmax(dim=-1):
        text = "".join(index_to_base[int(i)] for i in row)
        sequences.append(text.split("X", 1)[0])
    return sequences


def gc_fraction(sequence: str) -> float:
    if not sequence:
        return 0.0
    return (sequence.count("G") + sequence.count("C")) / len(sequence)


class GeneratorService:
    def __init__(self, weights_dir: Path, device: str = "cpu"):
        self.device = torch.device(device)
        self.models: dict[str, Generator] = {}
        for alphabet, filename in WEIGHTS.items():
            model = Generator(len(VOCABS[alphabet]))
            path = weights_dir / filename
            state = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.models[alphabet] = model

    @torch.no_grad()
    def generate(self, alphabet: str, n: int, seed: int | None = None) -> list[dict]:
        if alphabet not in self.models:
            raise ValueError("alphabet must be dna or rna")
        if n < 1 or n > MAX_N:
            raise ValueError(f"n must be from 1 to {MAX_N}")
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        noise = torch.randn(n, NOISE_DIM, generator=generator).to(self.device)
        batch = self.models[alphabet](noise, tau=TAU, hard=True)
        rows = []
        for sequence in decode(batch, VOCABS[alphabet]):
            rows.append(
                {
                    "sequence": sequence,
                    "length": len(sequence),
                    "gc": round(gc_fraction(sequence), 4),
                }
            )
        return rows
