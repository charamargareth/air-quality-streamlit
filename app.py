"""Titik masuk aplikasi: konfigurasi halaman, gaya, merek, dan navigasi lima halaman."""
import streamlit as st

from utils.ui import pasang_merek, terapkan_gaya

st.set_page_config(page_title="Air Quality Analysis & Optimization", page_icon=":material/air:", layout="wide")
terapkan_gaya()
pasang_merek()

halaman = st.navigation([
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Prediksi.py", title="Prediksi Kualitas Udara", icon=":material/query_stats:"),
    st.Page("pages/3_Counterfactual.py", title="Counterfactual & Optimasi", icon=":material/tune:"),
    st.Page("pages/4_SHAP.py", title="SHAP Explainability", icon=":material/insights:"),
    st.Page("pages/5_Informasi_Model.py", title="Informasi Model", icon=":material/info:"),
])
halaman.run()
