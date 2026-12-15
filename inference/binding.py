"""Binding score for an aptamer-protein pair.

The label in the training tables is binary: 1 is a known binder, 0 is a random
pair. The score is the predicted probability of label 1.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import numpy as np

ALPHABETS = {"dna": "ACGT", "rna": "ACGU"}
AMINO = "ACDEFGHIKLMNPQRSTVWY"
K_MIN = 1
K_MAX = 4
KMERS = {
    name: [
        "".join(chars)
        for width in range(K_MIN, K_MAX + 1)
        for chars in itertools.product(alphabet, repeat=width)
    ]
    for name, alphabet in ALPHABETS.items()
}


def clean_aptamer(sequence: str, alphabet: str) -> str:
    text = str(sequence).upper()
    if alphabet == "dna":
        text = text.replace("U", "T")
    else:
        text = text.replace("T", "U")
    allowed = ALPHABETS[alphabet]
    return "".join(char for char in text if char in allowed)


def clean_protein(sequence: str) -> str:
    return "".join(char for char in str(sequence).upper() if char in AMINO)


def pair_features(aptamer: str, protein: str, alphabet: str) -> np.ndarray:
    aptamer = clean_aptamer(aptamer, alphabet)
    protein = clean_protein(protein)
    counts = dict.fromkeys(KMERS[alphabet], 0.0)
    for width in range(K_MIN, K_MAX + 1):
        windows = max(len(aptamer) - width + 1, 1)
        if len(aptamer) < width:
            continue
        seen: dict[str, int] = {}
        for index in range(len(aptamer) - width + 1):
            token = aptamer[index : index + width]
            seen[token] = seen.get(token, 0) + 1
        for token, count in seen.items():
            if token in counts:
                counts[token] = count / windows
    kmer = np.array([counts[token] for token in KMERS[alphabet]], dtype=np.float64)
    prot_len = max(len(protein), 1)
    aa_counts = {amino: protein.count(amino) for amino in AMINO}
    amino = np.array([aa_counts[char] / prot_len for char in AMINO], dtype=np.float64)
    gc = 0.0 if not aptamer else (aptamer.count("G") + aptamer.count("C")) / len(aptamer)
    extra = np.array([len(aptamer), gc, len(protein)], dtype=np.float64)
    return np.concatenate([kmer, amino, extra])


def feature_matrix(aptamers: list[str], proteins: list[str], alphabet: str) -> np.ndarray:
    return np.vstack([pair_features(apt, prot, alphabet) for apt, prot in zip(aptamers, proteins)])


class BindingModel:
    def __init__(self, path: Path):
        payload = joblib.load(path)
        self.model = payload["model"]
        self.alphabet = payload["alphabet"]
        self.threshold = float(payload.get("threshold", 0.5))

    def probabilities(self, aptamers: list[str], protein: str) -> list[float]:
        matrix = feature_matrix(aptamers, [protein] * len(aptamers), self.alphabet)
        scores = self.model.predict_proba(matrix)[:, 1]
        return [round(float(score), 4) for score in scores]
