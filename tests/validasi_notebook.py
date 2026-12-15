"""Validasi aplikasi vs notebook MENGGUNAKAN MODEL PYTORCH ASLI.

Prasyarat:
  1. Jalankan sel tests/sel_ekspor_referensi.py di akhir notebook -> referensi_notebook.npz
  2. Salin ke folder tests/ pada project ini.
  3. pip install -r requirements.txt  (torch, shap, scikit-learn==1.6.1, ...)

Jalankan dari folder project:
    python tests/validasi_notebook.py [lokasi/referensi_notebook.npz]

Keluaran: daftar [LOLOS]/[GAGAL]. Kode keluar 0 bila semua lolos.
Catatan: pemeriksaan counterfactual memakai seed = 42 + indeks baris (seed notebook) agar hasil dapat
dibandingkan persis; aplikasi sendiri memakai seed tetap (lihat utils/counterfactual.py).
"""
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from utils import counterfactual as cf, prediction as pr, preprocessing as pp

# Toleransi untuk angka yang bergantung pada perangkat hitung. Referensi notebook dibuat di GPU (T4), backend diuji di CPU.
# Terukur (tools/diagnosa_perbedaan.py): CPU float32 vs float64 = 1,2e-7, sedangkan referensi GPU vs float64 = 1,5e-4,
# jadi selisih berasal dari referensi GPU, bukan dari backend. 1e-3 = sekitar 6,5x selisih terburuk yang teramati.
# Pemeriksaan yang tidak bergantung perangkat (scaler, z acak, decoder, nilai counterfactual, aditivitas) tetap ketat.
TOL_LINTAS_PERANGKAT = 1e-3


class Pencatat:
    def __init__(self): self.gagal = 0; self.total = 0
    def cek(self, nama, ok, info=""):
        self.total += 1; self.gagal += (not ok)
        print(("[LOLOS] " if ok else "[GAGAL] ") + nama + (f"  | {info}" if info else ""))


def jalankan(art, ref, penjelas=None, c=None):
    c = c or Pencatat()
    raw, xs_ref, p_ref = ref["raw"], ref["x_scaled"], ref["proba"]

    # --- A. Preprocessing ---
    xs = pp.ke_skala32(raw, art)
    c.cek("A1 scaler: transform(raw) == x_scaled notebook", np.allclose(xs, xs_ref, atol=1e-5), f"maks selisih {np.abs(xs - xs_ref).max():.2e}")
    c.cek("A2 inverse_transform(x_scaled) == raw", np.allclose(pp.kembali_ke_satuan_asli(xs_ref, art), raw, atol=1e-3))

    # --- B. Prediksi FT-Transformer ---
    p_app = pr.prediksi_batch(raw, art)
    c.cek("B1 probabilitas softmax == notebook (toleransi lintas perangkat GPU->CPU)", np.allclose(p_app, p_ref, atol=TOL_LINTAS_PERANGKAT), f"maks selisih {np.abs(p_app - p_ref).max():.2e}")
    c.cek("B2 kelas prediksi == notebook", bool((p_app.argmax(1) == ref["kelas"]).all()))
    c.cek("B3 jumlah probabilitas = 1", bool(np.allclose(p_app.sum(1), 1, atol=1e-5)))

    # --- C. CVAE (z tetap dari notebook) ---
    z = ref["z"]
    z_app = art.backend.sample_z(len(z), int(ref["seed"]))
    c.cek("C1 sample_z(seed) == torch.randn notebook", np.allclose(z_app, z, atol=1e-6))
    for k in range(3):
        d = art.backend.decode(z, k)
        c.cek(f"C2 decoder kelas {art.nama_kelas[k]}: keluaran terskala == notebook", np.allclose(d, ref["dec"][k], atol=1e-5), f"maks selisih {np.abs(d - ref['dec'][k]).max():.2e}")
        c.cek(f"C3 decoder kelas {art.nama_kelas[k]}: inverse transform == notebook", np.allclose(art.scaler.inverse_transform(d), ref["dec_raw"][k], atol=1e-3))
        c.cek(f"C4 kondisi kelas {art.nama_kelas[k]}: sampel diprediksi FT = kelas target (>=50%)", (art.backend.proba(d).argmax(1) == k).mean() >= 0.5,
              f"{(art.backend.proba(d).argmax(1) == k).mean():.0%}")

    # --- D. Counterfactual (seed notebook = 42 + indeks baris) ---
    ids = list(ref["ids"]); beda, identik_tetap, n = [], 0, len(ref["cf_idx"])
    for m in range(n):
        i, a, t = int(ref["cf_idx"][m]), int(ref["cf_asal"][m]), int(ref["cf_target"][m])
        r_awal = raw[ids.index(i)]
        h = cf.cari_counterfactual(r_awal, a, t, art, seed=int(ref["seed"]) + i)
        sama = (h.berhasil == bool(ref["cf_valid"][m]))
        if sama and h.berhasil:
            sama = (np.array_equal(h.raw_cf, ref["cf_raw"][m]) and h.plausibel == bool(ref["cf_plausible"][m])
                    and h.n_ubah == int(ref["cf_n_ubah"][m]) and abs(h.proba_cf[t] - ref["cf_p_cf"][m]) < TOL_LINTAS_PERANGKAT
                    and abs(h.proba_awal[t] - ref["cf_p_awal"][m]) < TOL_LINTAS_PERANGKAT)
        if not sama: beda.append((i, art.nama_kelas[a], art.nama_kelas[t]))
        if h.berhasil:   # hanya informasi untuk catatan seed tetap
            h2 = cf.cari_counterfactual(r_awal, a, t, art, seed=cf.SEED_TETAP)
            identik_tetap += int(h2.berhasil and np.array_equal(h2.raw_cf, ref["cf_raw"][m]))
        # aturan keras aplikasi: CF yang dilaporkan berhasil harus benar-benar lolos validasi
        if h.berhasil:
            c.cek(f"D0 idx {i}: CF berhasil memenuhi P(target) >= {art.prob_min} dan kelas = target",
                  h.kelas_cf == t and h.proba_cf[t] >= art.prob_min, f"P={h.proba_cf[t]:.4f}")
    c.cek(f"D1 counterfactual identik dengan notebook (seed 42+idx), {n} instans", len(beda) == 0, f"berbeda: {beda}" if beda else "")
    print(f"[INFO] Seed tetap {cf.SEED_TETAP}: {identik_tetap}/{n} CF identik dengan notebook (selisih ini WAJAR; lihat catatan seed di utils/counterfactual.py).")

    # --- E. SHAP ---
    if penjelas is not None:
        v, b, s = penjelas.jelaskan_skala(xs_ref)
        c.cek("E1 skor keparahan f(x) == notebook", np.allclose(s, ref["skor"], atol=TOL_LINTAS_PERANGKAT))
        c.cek("E2 nilai dasar SHAP == notebook (memverifikasi background)", np.allclose(b, ref["base_values"], atol=TOL_LINTAS_PERANGKAT), f"app {b[0]:.4f} vs notebook {ref['base_values'][0]:.4f}")
        c.cek("E3 nilai SHAP per fitur == notebook (urutan fitur benar)", np.allclose(v, ref["phi"], atol=TOL_LINTAS_PERANGKAT), f"maks selisih {np.abs(v - ref['phi']).max():.2e}")
        c.cek("E4 aditivitas: base + sum(SHAP) == skor", np.allclose(b + v.sum(1), s, atol=1e-5), f"maks galat {np.abs(b + v.sum(1) - s).max():.2e}")
    return c


def main():
    from utils.model_loader import muat_artefak
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("referensi_notebook.npz")
    if not path.exists():
        sys.exit(f"File referensi tidak ditemukan: {path}\nJalankan tests/sel_ekspor_referensi.py di notebook terlebih dahulu.")
    ref = dict(np.load(path, allow_pickle=False))
    art = muat_artefak()
    print(f"Artefak dimuat | device={art.device} | torch {art.info['torch']} | scikit-learn {art.info['sklearn']}")
    for w in art.info["peringatan_versi"]: print("[PERINGATAN]", w)
    penjelas = None
    try:
        from utils.explainability import PenjelasSHAP
        penjelas = PenjelasSHAP(art)
    except ImportError as e:
        print("[PERINGATAN] shap tidak terpasang, pemeriksaan SHAP dilewati:", e)
    c = jalankan(art, ref, penjelas)
    print(f"\nRINGKASAN: {c.total - c.gagal}/{c.total} lolos" + ("" if c.gagal == 0 else f" | {c.gagal} GAGAL (telusuri sebelum deployment)"))
    sys.exit(1 if c.gagal else 0)


if __name__ == "__main__":
    main()
