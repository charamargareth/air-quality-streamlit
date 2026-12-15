"""Uji halaman dengan Streamlit asli (streamlit.testing.AppTest). Dijalankan di komputer Anda, setelah requirements terpasang.

    python tests/uji_ui.py

Memeriksa: setiap halaman dapat dijalankan tanpa exception, validasi masukan, alur prediksi -> counterfactual -> SHAP,
dan perilaku halaman saat prasyarat belum ada. CATATAN: API AppTest dapat berbeda antarversi Streamlit; jika skrip ini
gagal karena API (bukan karena isi halaman), pengujian manual dengan `streamlit run app.py` tetap menjadi acuan.
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from streamlit.testing.v1 import AppTest

gagal = 0
def cek(nama, ok, info=""):
    global gagal
    gagal += (not ok); print(("[LOLOS] " if ok else "[GAGAL] ") + nama + (f"  | {info}" if info else ""))

def at_halaman(nama, state=None):
    at = AppTest.from_file(str(BASE / "pages" / nama), default_timeout=120)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    return at

def tanpa_exception(at):
    return len(at.exception) == 0

def tombol(at, label):
    return [b for b in at.button if b.label == label][0]

# 1. Dashboard
at = at_halaman("1_Dashboard.py").run(); cek("1 Dashboard tanpa exception", tanpa_exception(at), str([e.value for e in at.exception]))

# 2. Prediksi: masukan tidak valid lalu valid
at = at_halaman("2_Prediksi.py").run(); cek("2a Prediksi dibuka tanpa exception", tanpa_exception(at), str([e.value for e in at.exception]))
for j, v in enumerate([0, 50, 50, 50, 50, 50]):
    at.number_input[j].set_value(v)
tombol(at, "Prediksi Kualitas Udara").click(); at.run()
cek("2b masukan 0 ditolak (ada pesan error, tanpa hasil)", len(at.error) >= 1 and "hasil" not in at.session_state)
for j, v in enumerate([79, 132, 32, 19, 27, 59]):
    at.number_input[j].set_value(v)
tombol(at, "Prediksi Kualitas Udara").click(); at.run()
ok = tanpa_exception(at) and "hasil" in at.session_state
cek("2c masukan valid menghasilkan prediksi", ok, str([e.value for e in at.exception]))
if ok:
    h = at.session_state["hasil"]["pred"]
    cek("2d prediksi = TIDAK SEHAT (contoh notebook)", h.nama_kelas == "TIDAK SEHAT", f"proba={h.proba.round(4)}")
    state = {"hasil": at.session_state["hasil"]}

    # 3. Counterfactual
    at3 = at_halaman("3_Counterfactual.py", state).run(); cek("3a Counterfactual dibuka", tanpa_exception(at3), str([e.value for e in at3.exception]))
    tombol(at3, "Cari Counterfactual").click(); at3.run()
    ok3 = tanpa_exception(at3) and "cf" in at3.session_state
    cek("3b pencarian counterfactual berjalan", ok3, str([e.value for e in at3.exception]))
    if ok3:
        r = at3.session_state["cf"]
        cek("3c hasil berhasil dan lolos P >= 0,90", r.berhasil and r.proba_cf[r.kelas_target] >= 0.9, f"P={r.proba_cf[r.kelas_target]:.4f} n_ubah={r.n_ubah}")
        # 4. SHAP dengan counterfactual
        at4 = at_halaman("4_SHAP.py", {**state, "cf": r}).run(); cek("4a SHAP (dengan counterfactual) tanpa exception", tanpa_exception(at4), str([e.value for e in at4.exception]))
    at4b = at_halaman("4_SHAP.py", state).run(); cek("4b SHAP (tanpa counterfactual) tanpa exception", tanpa_exception(at4b), str([e.value for e in at4b.exception]))

# Prasyarat belum ada
for nama in ("3_Counterfactual.py", "4_SHAP.py"):
    a = at_halaman(nama).run(); cek(f"{nama} tanpa prediksi: halaman tampil tanpa exception dan tanpa hasil", tanpa_exception(a) and "hasil" not in a.session_state and len(a.markdown) >= 1)

# 5. Informasi model
at = at_halaman("5_Informasi_Model.py").run(); cek("5 Informasi Model tanpa exception", tanpa_exception(at), str([e.value for e in at.exception]))

print("\nRINGKASAN:", "SEMUA LOLOS" if gagal == 0 else f"{gagal} GAGAL")
sys.exit(1 if gagal else 0)
