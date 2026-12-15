import streamlit as st

from utils import hasil_notebook as H, komponen as K, preprocessing as pp
from utils.ui import dapatkan_artefak, status_model, tampil
from utils.visualization import fmt_angka

art = dapatkan_artefak()
tampil(K.header("Ringkasan sistem", "Air Quality Analysis & Optimization",
                "Prediksi, simulasi perubahan, dan penjelasan kualitas udara dari enam parameter polutan.", status_model(art)))

m = H.METRIK_TEST_SEMUA_BARIS
validitas_min = min(v["validity_pct"] for v in H.EVALUASI_CF.values())
tampil(K.grid(
    K.kpi("Akurasi uji", K.pct(m["akurasi"]), f"Baris uji · n = {m['n']}", aksen=True),
    K.kpi("Macro-F1 uji", fmt_angka(m["macro_f1"], 3), "Rata-rata tiga kategori"),
    K.kpi("Validitas", f"{validitas_min:.0f}%", "Counterfactual · uji"),
    K.kpi("Cakupan data", f"{H.JUMLAH_STASIUN} stasiun", "Des 2022 – Sep 2025"),
))

b1, b2 = art.batas_target[0], art.batas_target[1]
kontribusi = sorted(H.SHAP_KONTRIBUSI_GLOBAL_PCT.items(), key=lambda kv: -kv[1])
tampil(K.grid(
    K.kartu("Kategori kualitas udara", K.skala_kategori(b1, b2, pp.BATAS_MAKS) + K.legenda_kategori(b1, b2, pp.BATAS_MAKS), "Sub-indeks ISPU tertinggi"),
    K.kartu("Kontribusi parameter", K.bar_horizontal(kontribusi), f"SHAP global · n = {H.SHAP_N_INSTANS}"),
    cls="g75",
))

tampil(K.kartu("Alur kerja", K.alur([
    ("Masukan", "Enam sub-indeks polutan"),
    ("Prediksi", "Kategori dan probabilitas"),
    ("Target", "Pilih kategori yang lebih baik"),
    ("Counterfactual", "Kandidat CVAE divalidasi"),
    ("Penjelasan", "Kontribusi tiap parameter"),
])))

tampil(K.seksi("Metode", K.metode([
    ("FT-Transformer", "Klasifikasi", "Tiga kategori beserta probabilitasnya."),
    ("CVAE", "Generatif", "Kandidat kondisi polutan per kategori target."),
    ("Counterfactual", "Optimasi", "Alternatif kondisi dengan perubahan minimal."),
    ("SHAP", "Interpretasi", "Kontribusi parameter terhadap skor keparahan."),
])))

st.page_link("pages/2_Prediksi.py", label="Mulai prediksi", icon=":material/arrow_forward:")
