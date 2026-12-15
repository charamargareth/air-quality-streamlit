"""Wadah artefak model (tanpa dependensi torch/streamlit).

Dipisah dari model_loader agar modul preprocessing, prediksi, dan counterfactual
bisa diuji dengan backend apa pun (PyTorch di aplikasi; NumPy di sandbox pemeriksaan awal).

Antarmuka `backend` (duck typing) yang dipakai modul lain:
    backend.latent_dim                       -> int
    backend.proba(x_scaled)                  -> ndarray (n, 3)   softmax FT-Transformer
    backend.decode(z, target)                -> ndarray (n, 6)   keluaran decoder CVAE (terskala)
    backend.sample_z(n, seed)                -> ndarray (n, latent_dim)  z ~ N(0, I)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Artefak:
    config: dict
    kolom: list                 # nama kolom model (urutan training)
    nama_kelas: list            # ['BAIK', 'SEDANG', 'TIDAK SEHAT']
    scaler: Any                 # RobustScaler hasil training (tidak di-fit ulang)
    backend: Any
    X_latih: np.ndarray         # data latih lengkap terskala (n, 6), float32
    x_min: np.ndarray           # rentang min data latih (satuan asli)
    x_max: np.ndarray           # rentang max data latih (satuan asli)
    nn: Any                     # NearestNeighbors(1) di-fit pada X_latih
    ambang_nn: float
    prob_min: float
    n_kandidat: int
    batas_target: dict          # {kelas_target(int): batas ISPU}
    device: str = "cpu"
    info: dict = field(default_factory=dict)
