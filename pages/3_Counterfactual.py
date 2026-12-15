import numpy as np
import streamlit as st

from utils import counterfactual as cf, komponen as K, preprocessing as pp
from utils.ui import butuh_prediksi, dapatkan_artefak, status_model, tampil

art = dapatkan_artefak()
tampil(K.header("Optimasi", "Counterfactual & Optimasi",
                "Cari kondisi alternatif menurut model untuk mencapai kategori yang lebih baik.", status_model(art)))

hasil = butuh_prediksi()
h, raw = hasil["pred"], hasil["raw"]
NAMA = pp.NAMA_TAMPIL

fitur = '<div class="aq-feat">' + "".join(f"<span>{n}<em>{int(v)}</em></span>" for n, v in zip(NAMA, raw)) + "</div>"
tampil(K.kartu("Kondisi awal",
               f'<div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap">{K.lencana(h.nama_kelas)}'
               f'<span class="aq-kpi-k">Probabilitas {K.pct(h.proba[h.kelas])}</span>{fitur}</div>', "Sub-indeks ISPU"))

target_ok = cf.target_tersedia(h.kelas)
if not target_ok:
    tampil(K.kosong("Kondisi awal sudah BAIK", "Tidak ada kategori target yang lebih baik. Skenario yang didukung: TIDAK SEHAT → SEDANG, SEDANG → BAIK, dan TIDAK SEHAT → BAIK."))
    st.stop()

c1, c2 = st.columns([3, 2], gap="small", vertical_alignment="bottom")
with c1:
    target = st.selectbox("Kategori target", target_ok, format_func=lambda t: art.nama_kelas[t])
with c2:
    cari = st.button("Cari Counterfactual", type="primary")

if cari:
    with st.status("Mencari counterfactual...", expanded=True) as status:
        st.write(f"CVAE membangkitkan {art.n_kandidat} kandidat untuk kategori {art.nama_kelas[target]}.")
        res = cf.cari_counterfactual(raw, h.kelas, target, art)
        st.write(f"Validasi FT-Transformer (P ≥ {art.prob_min:.2f}): {K.pct(res.frac_valid)} kandidat lolos.")
        st.write(f"Validasi dan plausibilitas terhadap data latih: {K.pct(res.frac_valid_plausibel)} kandidat lolos.")
        if res.berhasil:
            st.write("Kandidat terdekat dipilih, lalu perubahan disederhanakan (sparsifikasi).")
        status.update(label="Pencarian selesai", state="complete", expanded=False)
    st.session_state["cf"] = res

res = st.session_state.get("cf")
if res is None or not np.array_equal(res.raw_awal, raw) or res.kelas_awal != h.kelas:
    st.stop()

judul_hasil = f"Hasil · {art.nama_kelas[res.kelas_awal]} → {art.nama_kelas[res.kelas_target]}"
if not res.berhasil:
    tampil(K.seksi(judul_hasil, K.catatan(res.pesan + " Tidak ada rekomendasi yang ditampilkan.", "warn")))
    st.stop()

t = res.kelas_target
valid_ok = res.kelas_cf == t and res.proba_cf[t] >= art.prob_min
tampil(K.seksi(
    judul_hasil,
    K.sebelum_sesudah(art.nama_kelas[res.kelas_awal], K.pct(res.proba_awal[res.kelas_awal]), f"probabilitas {art.nama_kelas[res.kelas_awal]}",
                      art.nama_kelas[res.kelas_cf], K.pct(res.proba_cf[res.kelas_cf]), f"probabilitas {art.nama_kelas[res.kelas_cf]}"),
    K.cek_status([
        ("Validasi model", f"P({art.nama_kelas[t]}) = {K.pct(res.proba_cf[t], 2)}; ambang ≥ {art.prob_min:.2f}", "ok" if valid_ok else "fail"),
        ("Plausibilitas", "Dalam rentang data latih dan dekat dengan data nyata" if res.plausibel else "Tidak lolos terhadap data latih; gunakan dengan hati-hati", "ok" if res.plausibel else "warn"),
        ("Batas kategori target", f"Sub-indeks tertinggi {int(res.raw_cf.max())}; batas ≤ {art.batas_target[t]}", "ok" if res.sesuai_batas else "warn"),
        ("Parameter berubah", f"{res.n_ubah} dari 6 parameter", "ok"),
    ]),
    K.kartu("Perbandingan kondisi awal dan alternatif", K.perbandingan(NAMA, res.raw_awal, res.raw_cf), "Sub-indeks ISPU"),
))

with st.expander("Rincian proses dan probabilitas"):
    tampil(K.tabel(["Kategori", "Probabilitas awal", "Probabilitas counterfactual"],
                   [[n, K.pct(res.proba_awal[j], 2), K.pct(res.proba_cf[j], 2)] for j, n in enumerate(art.nama_kelas)], ["", "r", "r"]))
    tampil(K.kv([("Kandidat dibangkitkan", res.n_kandidat), ("Kandidat valid", K.pct(res.frac_valid)),
                 ("Valid dan plausibel", K.pct(res.frac_valid_plausibel)), ("Seed pembangkit acak", res.seed)]))
    tampil(K.catatan("Seed tetap membuat input yang sama selalu menghasilkan hasil yang sama. Hasil dapat berbeda dari notebook yang memakai seed per baris data."))

tampil(K.catatan("Counterfactual adalah <b>alternatif kondisi menurut model</b>. Hasil ini bukan jaminan dampak yang sama di dunia nyata dan bukan klaim hubungan sebab-akibat."))
st.page_link("pages/4_SHAP.py", label="Lihat kontribusi parameter (SHAP)", icon=":material/arrow_forward:")
