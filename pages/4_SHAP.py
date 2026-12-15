import numpy as np
import streamlit as st

from utils import komponen as K, preprocessing as pp
from utils.explainability import ringkas, selisih_shap
from utils.ui import butuh_prediksi, dapatkan_artefak, dapatkan_penjelas, status_model, tampil

art = dapatkan_artefak()
tampil(K.header("Interpretasi", "SHAP Explainability",
                "Kontribusi tiap parameter terhadap skor keparahan keluaran model.", status_model(art)))

hasil = butuh_prediksi()
h, raw = hasil["pred"], hasil["raw"]
NAMA = pp.NAMA_TAMPIL

pj = dapatkan_penjelas()
v, base, skor = pj.jelaskan_raw(raw)
rs = ringkas(v[0], base[0], skor[0])
dom = rs.peringkat[0]

tampil(K.grid(
    K.kpi("Skor keparahan S", f"{rs.skor:.3f}".replace(".", ","), f"Kategori prediksi: {h.nama_kelas}", aksen=True),
    K.kpi("Nilai dasar", f"{rs.dasar:.3f}".replace(".", ","), "Rata-rata skor pada data latar"),
    K.kpi("Parameter dominan", dom[0], f"{dom[3]:.1f}% dari total |SHAP|".replace(".", ",")),
    cls="g3"))

tampil(K.kartu("Skor keparahan",
               '<div class="aq-kpi-k">S = P(SEDANG) + 2 × P(TIDAK SEHAT). Nilai SHAP positif menaikkan skor dari nilai dasar, nilai negatif menurunkannya.</div>'
               + K.skala_skor(rs.skor)))

urut = [(n, s) for n, s, _, _ in rs.peringkat]
baris = [[str(i + 1), f"<b>{n}</b>", str(int(raw[NAMA.index(n)])), f"{pct:.1f}%".replace(".", ","),
          f'<span class="aq-dl {"up" if s > 0 else ("dn" if s < 0 else "z")}">{"menaikkan" if s > 0 else ("menurunkan" if s < 0 else "netral")}</span>']
         for i, (n, s, a, pct) in enumerate(rs.peringkat)]
tampil(K.grid(
    K.kartu("Kontribusi parameter", K.shap_diverging(urut), "Kondisi awal"),
    K.kartu("Peringkat berdasarkan |SHAP|", K.tabel(["#", "Parameter", "Nilai", "Kontribusi", "Arah"], baris, ["c", "", "r", "r", "c"])),
    cls="g57"))

JUDUL_BANDING = "Perbandingan dengan counterfactual"
res = st.session_state.get("cf")
if res is None or not res.berhasil or not np.array_equal(res.raw_awal, raw):
    tampil(K.seksi(JUDUL_BANDING, K.kosong("Belum ada counterfactual untuk kondisi ini", "Jalankan pencarian pada halaman Counterfactual & Optimasi untuk membandingkan kontribusi parameter.")))
    st.page_link("pages/3_Counterfactual.py", label="Buka Counterfactual & Optimasi", icon=":material/arrow_forward:")
    st.stop()

v2, base2, skor2 = pj.jelaskan_raw(res.raw_cf)
phi_a, phi_c = v[0], v2[0]
rentang = (float(min(0.0, phi_a.min(), phi_c.min())), float(max(0.0, phi_a.max(), phi_c.max())))   # skala sama untuk kedua panel
d = selisih_shap(phi_a, phi_c)
f4 = lambda x: f"{x:+.4f}".replace(".", ",").replace("-", "−")
tampil(K.seksi(
    JUDUL_BANDING,
    K.grid(
        K.kartu("Kondisi awal", K.shap_diverging(list(zip(NAMA, phi_a)), rentang), f"S = {skor[0]:.3f}".replace(".", ",")),
        K.kartu("Counterfactual", K.shap_diverging(list(zip(NAMA, phi_c)), rentang), f"S = {skor2[0]:.3f}".replace(".", ",")),
        cls="g2 s"),
    K.kartu("Perubahan kontribusi", K.tabel(
        ["Parameter", "Nilai awal", "Nilai counterfactual", "SHAP awal", "SHAP counterfactual", "Selisih (awal − counterfactual)"],
        [[f"<b>{n}</b>", str(int(res.raw_awal[j])), str(int(res.raw_cf[j])), f4(phi_a[j]), f4(phi_c[j]), f4(d[j])] for j, n in enumerate(NAMA)],
        ["", "r", "r", "r", "r", "r"]), f"{art.nama_kelas[res.kelas_awal]} → {art.nama_kelas[res.kelas_cf]}"),
))
tampil(K.catatan("Selisih positif berarti kontribusi parameter terhadap skor keparahan lebih kecil pada kondisi counterfactual. "
                 "SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat."))
