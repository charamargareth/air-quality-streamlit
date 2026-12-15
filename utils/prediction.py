"""Prediksi kategori dengan FT-Transformer (probabilitas softmax asli, kelas = probabilitas tertinggi)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .artefak import Artefak
from .preprocessing import ke_skala32


@dataclass
class HasilPrediksi:
    kelas: int
    nama_kelas: str
    proba: np.ndarray        # (3,) urutan BAIK, SEDANG, TIDAK SEHAT
    raw: np.ndarray          # (6,)
    x_scaled: np.ndarray     # (1, 6) float32


def prediksi(raw, art: Artefak) -> HasilPrediksi:
    raw = np.asarray(raw, dtype=float)
    x_s = ke_skala32(raw, art)
    p = art.backend.proba(x_s)[0]
    k = int(np.argmax(p))
    return HasilPrediksi(k, art.nama_kelas[k], p, raw, x_s)


def prediksi_batch(raw_2d, art: Artefak) -> np.ndarray:
    return art.backend.proba(ke_skala32(np.asarray(raw_2d, dtype=float), art))
