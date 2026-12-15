"""Penghubung Streamlit: cache model, injeksi gaya, merek aplikasi, dan helper render komponen."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from . import komponen as K

NAMA_APLIKASI = "Air Quality Analysis & Optimization"
ASSETS = Path(__file__).resolve().parent.parent / "assets"


@st.cache_resource(show_spinner="Memuat model dan artefak penelitian...")
def dapatkan_artefak():
    from .model_loader import muat_artefak
    return muat_artefak()


@st.cache_resource(show_spinner="Menyiapkan penjelas SHAP...")
def dapatkan_penjelas():
    from .explainability import PenjelasSHAP
    return PenjelasSHAP(dapatkan_artefak())


def tampil(html: str):
    """Render komponen HTML (satu blok, tanpa baris kosong)."""
    st.markdown(K.mini(html), unsafe_allow_html=True)


def terapkan_gaya():
    st.markdown(K.CSS, unsafe_allow_html=True)


def pasang_merek():
    """Logo aplikasi di sidebar. Bila st.logo / SVG tidak didukung, aplikasi tetap berjalan tanpa logo."""
    try:
        st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "ikon.svg"))
    except Exception:
        pass


def status_model(art):
    return [K.chip("Model aktif", "ok dot"), K.chip(f"Perangkat: {art.device.upper()}")]


def butuh_prediksi():
    """Halaman 3 dan 4 membutuhkan hasil prediksi dari halaman 2. Menghentikan halaman bila belum ada."""
    if "hasil" not in st.session_state:
        tampil(K.kosong("Belum ada kondisi yang diprediksi", "Lakukan prediksi pada halaman Prediksi Kualitas Udara terlebih dahulu."))
        st.page_link("pages/2_Prediksi.py", label="Buka halaman Prediksi", icon=":material/arrow_forward:")
        st.stop()
    return st.session_state["hasil"]
