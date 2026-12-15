import numpy as np
import streamlit as st

from utils import komponen as K, prediction as pr, preprocessing as pp
from utils.ui import dapatkan_artefak, status_model, tampil

art = dapatkan_artefak()
tampil(K.header("Klasifikasi", "Prediksi Kualitas Udara",
                "Masukkan enam sub-indeks ISPU untuk memperoleh kategori dan probabilitasnya.", status_model(art)))

NAMA = pp.NAMA_TAMPIL
CONTOH = {
    "Isi manual": None,
    "Kebon Jeruk, 19 Sep 2025": [79, 132, 32, 19, 27, 59],
    "Bundaran HI, 1 Sep 2025": [54, 87, 35, 10, 19, 26],
}

kiri, kanan = st.columns([4, 7], gap="medium")
galat = False

with kiri:
    tampil(K.bagian("Masukan parameter"))
    def isi_contoh():
        v = CONTOH[st.session_state["contoh"]]
        if v is not None:
            st.session_state["_isian"] = v

    st.selectbox("Contoh dari data penelitian", list(CONTOH.keys()), key="contoh", on_change=isi_contoh,
                 help="Memilih contoh langsung mengisi keenam parameter. Nilai tetap dapat diubah.")
    awal = st.session_state.get("_isian", [None] * 6)

    with st.form("form_prediksi"):
        kol = st.columns(2)
        nilai = []
        for j, nama in enumerate(NAMA):
            lo, hi = int(art.x_min[j]), int(art.x_max[j])
            with kol[j % 2]:
                nilai.append(st.number_input(f"{nama}", value=awal[j], step=1, min_value=-999, max_value=9999, format="%d",
                                             help=f"Sub-indeks ISPU. Rentang data latih {lo}–{hi}."))
        kirim = st.form_submit_button("Prediksi Kualitas Udara", type="primary")

    if kirim:
        v = pp.validasi_input(nilai, art)
        if not v.valid:
            galat = True
            for g in v.galat:
                st.error(g)
        else:
            st.session_state["_isian"] = [int(x) for x in v.raw]
            st.session_state["hasil"] = {"raw": v.raw, "pred": pr.prediksi(v.raw, art), "peringatan": v.peringatan}
            st.session_state.pop("cf", None)   # counterfactual lama tidak berlaku untuk masukan baru
    tampil(K.catatan(f"Sub-indeks ISPU berupa bilangan bulat {pp.BATAS_MIN}–{pp.BATAS_MAKS}. Nilai tidak diubah otomatis."))

with kanan:
    tampil(K.bagian("Hasil prediksi"))
    if galat or "hasil" not in st.session_state:
        tampil(K.kosong("Hasil prediksi akan tampil di sini",
                        "Perbaiki masukan yang ditandai." if galat else "Isi enam parameter lalu jalankan prediksi."))
    else:
        hasil = st.session_state["hasil"]; h = hasil["pred"]; raw = hasil["raw"]
        for w in hasil["peringatan"]:
            tampil(K.catatan(w, "warn"))
        tampil(K.hasil_utama(h.nama_kelas, h.proba, art.nama_kelas, h.kelas))
        j_maks = int(np.argmax(raw))
        tampil(K.kartu("Posisi pada skala ISPU",
                       K.skala_kategori(art.batas_target[0], art.batas_target[1], marker=float(raw[j_maks])) +
                       f'<div class="aq-kpi-k">Penanda: sub-indeks tertinggi, {NAMA[j_maks]} = {int(raw[j_maks])}</div>'))
        tampil(K.kartu("Masukan terhadap data latih", K.rentang_input(NAMA, raw, art.x_min, art.x_max)))
        urut = np.argsort(-h.proba)
        tampil(K.catatan(f"Probabilitas tertinggi kedua ada pada {art.nama_kelas[urut[1]]} ({K.pct(h.proba[urut[1]])}). "
                         "Probabilitas adalah keluaran model, bukan kepastian kondisi udara."))
        st.page_link("pages/3_Counterfactual.py", label="Cari kondisi alternatif", icon=":material/arrow_forward:")
