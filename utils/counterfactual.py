"""Counterfactual: CVAE (generator) + FT-Transformer (validator) + plausibility + pemilihan terdekat + sparsifikasi.

Disalin dari notebook sel 168-169, varian utama 'A: prior + sparsifikasi' (VARIAN_UTAMA, sel 173),
tanpa perubahan metode. Perbedaan yang disengaja hanya pada sumber seed (lihat SEED_TETAP).

CATATAN SEED (penting untuk perbandingan dengan notebook)
---------------------------------------------------------
Di notebook, kandidat untuk instans ke-i memakai `torch.Generator().manual_seed(SEED + i)` dengan SEED = 42
dan i = indeks baris pada data uji. Aplikasi tidak punya indeks baris, sehingga seed default dibuat TETAP
(`SEED_TETAP = 42`) untuk semua input. Akibatnya:
  * input yang sama selalu menghasilkan counterfactual yang sama (reprodusibel);
  * hasil aplikasi untuk sebuah baris uji TIDAK selalu identik dengan notebook, karena z yang dipakai berbeda;
    kualitasnya tetap dijamin oleh validasi yang sama (P >= 0,90, plausibility), bukan oleh kecocokan z;
  * untuk validasi, `cari_counterfactual(..., seed=42 + i)` mereproduksi hasil notebook persis (lihat tests/).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .artefak import Artefak
from .preprocessing import ke_skala, ke_skala32

SEED_TETAP = 42
SKENARIO = [(2, 1), (1, 0), (2, 0)]        # (kelas asal, kelas target) - notebook sel 168
PLAUSIBEL_SAAT_MEMILIH = True              # notebook sel 168


def target_tersedia(kelas_asal: int) -> list:
    return [t for a, t in SKENARIO if a == kelas_asal]


def _cek_valid(art, x_s, target):
    proba = art.backend.proba(x_s)
    kls = proba.argmax(1)
    return (kls == target) & (proba[:, target] >= art.prob_min), proba[:, target]


def _plausible(art, raw, x_s):
    dalam = ((raw >= art.x_min) & (raw <= art.x_max)).all(axis=-1)
    return dalam & (art.nn.kneighbors(x_s)[0][:, 0] <= art.ambang_nn)


def _buat_kandidat(art, target, seed):
    z = art.backend.sample_z(art.n_kandidat, seed)
    dec = art.backend.decode(z, target)
    return np.clip(np.round(art.scaler.inverse_transform(dec)), 0, None)


def _sparsifikasi(art, raw_asli, raw_cf, target, jaga_plausible=False):
    cur = raw_cf.copy()
    for j in np.argsort(np.abs(cur - raw_asli)):          # kembalikan perubahan terkecil lebih dulu
        if cur[j] == raw_asli[j]:
            continue
        coba = cur.copy(); coba[j] = raw_asli[j]
        xs = ke_skala(coba[None], art)
        if _cek_valid(art, xs, target)[0][0] and (not jaga_plausible or _plausible(art, coba[None], xs)[0]):
            cur = coba
    return cur


@dataclass
class HasilCF:
    berhasil: bool                 # ada kandidat valid (P(target) >= prob_min dan kelas prediksi = target)
    plausibel: bool                # hasil akhir lolos plausibility (rentang data latih + jarak tetangga terdekat)
    kelas_awal: int
    kelas_target: int
    seed: int
    n_kandidat: int
    frac_valid: float              # porsi kandidat yang valid
    frac_valid_plausibel: float    # porsi kandidat yang valid dan plausibel
    raw_awal: np.ndarray
    raw_cf: np.ndarray | None = None
    raw_sebelum_sparsifikasi: np.ndarray | None = None
    delta: np.ndarray | None = None
    proba_awal: np.ndarray | None = None
    proba_cf: np.ndarray | None = None
    kelas_cf: int | None = None
    n_ubah: int | None = None
    sesuai_batas: bool | None = None
    pesan: str = ""


def cari_counterfactual(raw_awal, kelas_awal: int, target: int, art: Artefak, seed: int = SEED_TETAP) -> HasilCF:
    if target not in target_tersedia(kelas_awal):
        raise ValueError(f"Skenario {art.nama_kelas[kelas_awal]} -> {art.nama_kelas[target]} tidak didukung.")
    raw_awal = np.asarray(raw_awal, dtype=float)
    x_awal = ke_skala32(raw_awal, art)                                   # setara x_test_np[i:i+1]
    proba_awal = art.backend.proba(x_awal)[0]

    raw_c = _buat_kandidat(art, target, seed)
    xs_c = ke_skala(raw_c, art)
    ok, _ = _cek_valid(art, xs_c, target)
    ok_pl = ok & _plausible(art, raw_c, xs_c)
    base = dict(kelas_awal=kelas_awal, kelas_target=target, seed=int(seed), n_kandidat=len(raw_c),
                frac_valid=float(ok.mean()), frac_valid_plausibel=float(ok_pl.mean()),
                raw_awal=raw_awal, proba_awal=proba_awal)

    if not ok.any():
        return HasilCF(berhasil=False, plausibel=False,
                       pesan="Counterfactual belum berhasil ditemukan: tidak ada kandidat yang lolos validasi FT-Transformer.", **base)

    pakai = ok_pl if (PLAUSIBEL_SAAT_MEMILIH and ok_pl.any()) else ok
    jarak = np.abs(xs_c - x_awal).sum(axis=1)
    jarak[~pakai] = np.inf
    rb = raw_c[int(np.argmin(jarak))]
    rs = _sparsifikasi(art, raw_awal, rb, target, jaga_plausible=PLAUSIBEL_SAAT_MEMILIH and bool(ok_pl.any()))

    xs = ke_skala(rs[None], art)
    p_cf = art.backend.proba(xs)[0]
    plaus = bool(_plausible(art, rs[None], xs)[0])
    delta = rs - raw_awal
    pesan = "Counterfactual valid dan plausibel." if plaus else \
        "Counterfactual lolos validasi probabilitas, tetapi TIDAK plausibel terhadap data latih; gunakan dengan hati-hati."
    return HasilCF(berhasil=True, plausibel=plaus, raw_cf=rs, raw_sebelum_sparsifikasi=rb, delta=delta,
                   proba_cf=p_cf, kelas_cf=int(p_cf.argmax()), n_ubah=int((np.abs(delta) >= 1).sum()),
                   sesuai_batas=bool(rs.max() <= art.batas_target[target]), pesan=pesan, **base)
