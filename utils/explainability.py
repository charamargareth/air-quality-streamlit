"""SHAP untuk skor keparahan S = P(SEDANG) + 2 * P(TIDAK SEHAT) (notebook sel 178).

Metode identik dengan notebook: shap.explainers.Exact + maskers.Independent, 50 background.
Background: `RandomState(42).choice(len(X_latih), 50, replace=False)` dari data latih lengkap terskala
(notebook: x_train.numpy(); pada tahap itu x_train = 2085 baris latih lengkap = X_latih_lengkap di .npz).
Kecocokan background diperiksa lewat nilai dasar (notebook mencetak 0,911) di tests/validasi_notebook.py.

SHAP di sini menjelaskan kontribusi fitur terhadap keluaran MODEL (skor keparahan), bukan hubungan sebab-akibat.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .artefak import Artefak
from .preprocessing import NAMA_TAMPIL, ke_skala32

NILAI_KELAS = np.array([0.0, 1.0, 2.0])
SEED_BACKGROUND = 42
N_BACKGROUND = 50


def buat_f_skor(art: Artefak):
    def f_skor(X):
        return art.backend.proba(np.asarray(X)) @ NILAI_KELAS
    return f_skor


class PenjelasSHAP:
    def __init__(self, art: Artefak):
        import shap  # impor lazy: hanya dibutuhkan saat SHAP dipakai
        self.art = art
        rng = np.random.RandomState(SEED_BACKGROUND)
        self.background = art.X_latih[rng.choice(len(art.X_latih), N_BACKGROUND, replace=False)]
        self.f_skor = buat_f_skor(art)
        self.explainer = shap.explainers.Exact(self.f_skor, shap.maskers.Independent(self.background, max_samples=N_BACKGROUND))

    def jelaskan_skala(self, x_scaled):
        """x_scaled: (n, 6). Mengembalikan (values (n,6), base_values (n,), skor (n,))."""
        x = np.asarray(x_scaled)
        e = self.explainer(x, silent=True)
        return np.asarray(e.values), np.asarray(e.base_values), self.f_skor(x)

    def jelaskan_raw(self, raw):
        """raw: (6,) atau (n, 6) dalam satuan asli (sub-indeks ISPU)."""
        return self.jelaskan_skala(ke_skala32(np.atleast_2d(raw), self.art))


@dataclass
class RingkasanSHAP:
    nilai: np.ndarray        # (6,) SHAP per fitur, urutan NAMA_TAMPIL
    dasar: float
    skor: float
    peringkat: list          # [(nama, shap, |shap|, persen)] urut |shap| menurun


def ringkas(values_1d, base, skor) -> RingkasanSHAP:
    v = np.asarray(values_1d, dtype=float)
    total = np.abs(v).sum() + 1e-12
    urut = np.argsort(-np.abs(v))
    return RingkasanSHAP(v, float(base), float(skor),
                         [(NAMA_TAMPIL[j], float(v[j]), float(abs(v[j])), float(100 * abs(v[j]) / total)) for j in urut])


def selisih_shap(phi_awal, phi_cf):
    """Δ SHAP = SHAP awal - SHAP counterfactual (notebook sel 192): positif = menyumbang penurunan skor."""
    return np.asarray(phi_awal) - np.asarray(phi_cf)
