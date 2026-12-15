"""Validasi input dan transformasi skala. Scaler hasil training dipakai apa adanya (tanpa fit ulang)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .artefak import Artefak

# Urutan identik dengan `cols` di notebook (sel 44) dan konfigurasi.json
NAMA_TAMPIL = ["PM10", "PM2.5", "SO2", "CO", "O3", "NO2"]

# Rentang input yang sah: sub-indeks ISPU (poin), bilangan bulat.
#  - Minimum 1 : notebook sel 77 menganggap nilai 0 pada polutan tidak valid (dikosongkan lalu diimputasi).
#  - Maksimum 200 : kategori "SANGAT TIDAK SEHAT" dibuang dari data (sel 75) dan batas kelas TIDAK SEHAT
#    di notebook adalah (100, 200] (sel 153), sehingga model tidak dilatih untuk nilai di atas 200.
BATAS_MIN = 1
BATAS_MAKS = 200


@dataclass
class HasilValidasi:
    valid: bool
    galat: list = field(default_factory=list)
    peringatan: list = field(default_factory=list)
    raw: np.ndarray | None = None      # (6,) float, urutan fitur training


def validasi_input(nilai, art: Artefak) -> HasilValidasi:
    """`nilai`: urutan 6 nilai (PM10, PM2.5, SO2, CO, O3, NO2). Tidak ada perubahan nilai secara diam-diam."""
    galat, peringatan, angka = [], [], []
    if nilai is None or len(nilai) != 6:
        return HasilValidasi(False, ["Input harus berisi tepat enam parameter."])
    for nama, v in zip(NAMA_TAMPIL, nilai):
        if v is None or (isinstance(v, str) and v.strip() == ""):
            galat.append(f"{nama}: nilai kosong."); angka.append(np.nan); continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            galat.append(f"{nama}: '{v}' bukan angka."); angka.append(np.nan); continue
        if not np.isfinite(x):
            galat.append(f"{nama}: nilai tidak valid (NaN/tak hingga)."); angka.append(np.nan); continue
        if x != round(x):
            galat.append(f"{nama}: sub-indeks ISPU harus bilangan bulat (diterima {x})."); angka.append(np.nan); continue
        if x < BATAS_MIN:
            galat.append(f"{nama}: minimal {BATAS_MIN} (nilai 0 atau negatif dianggap tidak valid pada data penelitian).")
        elif x > BATAS_MAKS:
            galat.append(f"{nama}: maksimal {BATAS_MAKS} (kategori di atas 200 tidak dimodelkan pada penelitian).")
        angka.append(x)
    if galat:
        return HasilValidasi(False, galat, peringatan, None)

    raw = np.array(angka, dtype=float)
    for j, nama in enumerate(NAMA_TAMPIL):
        lo, hi = float(art.x_min[j]), float(art.x_max[j])
        if raw[j] < lo or raw[j] > hi:
            peringatan.append(f"{nama} = {raw[j]:.0f} berada di luar rentang data latih ({lo:.0f}–{hi:.0f}); "
                              f"hasil model dan counterfactual kurang dapat diandalkan.")
    return HasilValidasi(True, galat, peringatan, raw)


def ke_skala(raw, art: Artefak) -> np.ndarray:
    """Padanan `ke_scaled` di notebook (sel 168): transform dengan DataFrame bernama kolom, keluaran float64."""
    return art.scaler.transform(pd.DataFrame(np.atleast_2d(raw), columns=art.kolom))


def ke_skala32(raw, art: Artefak) -> np.ndarray:
    """Seperti x_test di notebook: hasil transform dikonversi ke float32 (torch.tensor(..., dtype=float32))."""
    return ke_skala(raw, art).astype(np.float32)


def kembali_ke_satuan_asli(x_scaled, art: Artefak) -> np.ndarray:
    return art.scaler.inverse_transform(np.asarray(x_scaled))
