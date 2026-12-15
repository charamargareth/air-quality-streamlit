"""Uji asap backend dengan PyTorch asli (butuh requirements.txt terpasang). Tanpa UI.
Jalankan:  python tools/smoke_backend.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from utils.model_loader import muat_artefak
from utils import preprocessing as pp, prediction as pr, counterfactual as cf

art = muat_artefak()
print("Device:", art.device, "| torch", art.info["torch"], "| scikit-learn", art.info["sklearn"])
for w in art.info["peringatan_versi"]: print("PERINGATAN:", w)

contoh = [79, 132, 32, 19, 27, 59]            # contoh dari notebook sel 173 (DKI5 Kebon Jeruk, 2025-09-19)
v = pp.validasi_input(contoh, art); assert v.valid, v.galat
h = pr.prediksi(v.raw, art)
print("\nPrediksi:", h.nama_kelas, dict(zip(art.nama_kelas, np.round(h.proba, 4))))

for t in cf.target_tersedia(h.kelas):
    r = cf.cari_counterfactual(v.raw, h.kelas, t, art)
    print(f"\n{art.nama_kelas[h.kelas]} -> {art.nama_kelas[t]} | berhasil={r.berhasil} plausibel={r.plausibel} "
          f"kandidat valid={r.frac_valid:.1%} valid&plausibel={r.frac_valid_plausibel:.1%}")
    if r.berhasil:
        print("  awal:", r.raw_awal.astype(int).tolist(), "\n  cf  :", r.raw_cf.astype(int).tolist(),
              f"\n  P(target) {r.proba_awal[t]:.3f} -> {r.proba_cf[t]:.3f} | parameter berubah: {r.n_ubah}")
    else:
        print(" ", r.pesan)

try:
    from utils.explainability import PenjelasSHAP, ringkas
    pj = PenjelasSHAP(art)
    val, base, skor = pj.jelaskan_raw(v.raw)
    rs = ringkas(val[0], base[0], skor[0])
    print(f"\nSHAP: nilai dasar={rs.dasar:.3f} skor keparahan={rs.skor:.3f} (nilai dasar notebook: 0,911)")
    for nama, s, _, pct in rs.peringkat: print(f"  {nama:6s} {s:+.4f}  ({pct:.1f}%)")
except ImportError as e:
    print("\nSHAP dilewati (shap belum terpasang):", e)
