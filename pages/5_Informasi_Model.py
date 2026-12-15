import streamlit as st

from utils import hasil_notebook as H, komponen as K, preprocessing as pp
from utils.ui import dapatkan_artefak, status_model, tampil
from utils.visualization import fmt_angka

art = dapatkan_artefak()
cfg = art.config
tampil(K.header("Dokumentasi teknis", "Informasi Model",
                "Konfigurasi aktual dan hasil evaluasi yang tercatat pada notebook penelitian.", status_model(art)))

try:
    n_param = f"{sum(p.numel() for p in art.backend.ft.parameters()):,}".replace(",", ".")
except AttributeError:
    n_param = "—"
f4 = lambda x: fmt_angka(x, 4)
TERPILIH = '<span class="aq-st">Terpilih</span>'

t = st.tabs(["Ringkasan", "FT-Transformer", "CVAE", "Counterfactual", "SHAP", "Fitur & kategori", "Teknis"])

# Setiap tab dirender sebagai SATU blok (K.tumpukan) agar jarak antar-card dikendalikan komponen, bukan jarak bawaan Streamlit.
with t[0]:
    tampil(K.tumpukan(
        K.metode([
            ("FT-Transformer", "Klasifikasi", "Tiga kategori beserta probabilitasnya."),
            ("CVAE", "Generatif", "Kandidat kondisi polutan per kategori target."),
            ("Counterfactual", "Optimasi", "Alternatif kondisi dengan perubahan minimal."),
            ("SHAP", "Interpretasi", "Kontribusi parameter terhadap skor keparahan."),
        ]),
        K.kartu("Konfigurasi aktual", K.kv([
            ("Fitur masukan", len(art.kolom)), ("Kategori keluaran", len(art.nama_kelas)), ("Parameter FT-Transformer", n_param),
            ("Dimensi laten CVAE", cfg["cvae"]["latent_dim"]), ("β CVAE", fmt_angka(cfg["beta_terpilih"], 2)), ("Kandidat per pencarian", art.n_kandidat)])),
    ))

with t[1]:
    ft = cfg["ft_transformer"]
    nb = H.LAPORAN_KLASIFIKASI_SEMUA_BARIS["BAIK"]
    ev = [["Semua baris", str(H.METRIK_TEST_SEMUA_BARIS["n"]), f4(H.METRIK_TEST_SEMUA_BARIS["akurasi"]), f4(H.METRIK_TEST_SEMUA_BARIS["macro_f1"]), f4(H.METRIK_TEST_SEMUA_BARIS["roc_auc_ovr"])],
          ["Baris lengkap", str(H.METRIK_TEST_BARIS_LENGKAP["n"]), f4(H.METRIK_TEST_BARIS_LENGKAP["akurasi"]), f4(H.METRIK_TEST_BARIS_LENGKAP["macro_f1"]), f4(H.METRIK_TEST_BARIS_LENGKAP["roc_auc_ovr"])]]
    lap = [[f"<b>{k}</b>", f4(v["presisi"]), f4(v["recall"]), f4(v["f1"]), str(v["n"])] for k, v in H.LAPORAN_KLASIFIKASI_SEMUA_BARIS.items()]
    tampil(K.tumpukan(
        K.kartu("Arsitektur terpilih", K.kv([("Dimensi token", ft["d_token"]), ("Jumlah layer", ft["n_layers"]), ("Parameter", n_param), ("Kategori", 3)]),
                "Hasil tuning pada data validasi"),
        K.kelompok(
            K.kartu("Hasil tuning", K.tabel(
                ["d_token", "Layer", "Parameter", "Loss val.", "Epoch terbaik", "Akurasi val.", "Macro-F1 val.", ""],
                [[str(r["d_token"]), str(r["n_layers"]), f"{r['parameter']:,}".replace(",", "."), f4(r["val_loss"]), str(r["epoch_terbaik"]), f4(r["val_acc"]), f4(r["val_macro_f1"]),
                  TERPILIH if (r["d_token"] == ft["d_token"] and r["n_layers"] == ft["n_layers"]) else ""] for r in H.TUNING_FT],
                ["", "", "r", "r", "r", "r", "r", ""]), "Data validasi"),
            K.catatan(H.ATURAN_PEMILIHAN_FT)),
        K.kelompok(
            K.grid(
                K.kartu("Evaluasi data uji", K.tabel(["Himpunan uji", "n", "Akurasi", "Macro-F1", "ROC-AUC"], ev, ["", "r", "r", "r", "r"]), "ROC-AUC: one-vs-rest"),
                K.kartu("Laporan per kategori · semua baris uji", K.tabel(["Kategori", "Presisi", "Recall", "F1", "Jumlah"], lap, ["", "r", "r", "r", "r"])),
                cls="g2"),
            K.catatan(f"Kategori BAIK hanya memiliki {nb['n']} sampel pada data uji, sehingga recall-nya ({f4(nb['recall'])}) kurang stabil dan perlu dibaca dengan hati-hati.", "warn")),
    ))

with t[2]:
    cv = cfg["cvae"]
    tampil(K.tumpukan(
        K.kartu("Konfigurasi", K.kv([("Dimensi masukan", cv["input_dim"]), ("Kelas", cv["num_classes"]), ("Dimensi laten", cv["latent_dim"]),
                                     ("Dimensi tersembunyi", cv["hidden_dim"]), ("β terpilih", fmt_angka(cfg["beta_terpilih"], 2))])),
        K.kelompok(
            K.kartu("Pemilihan β", K.tabel(
                ["β", "MSE rekonstruksi", "Wasserstein", "% sesuai batas ISPU", "% terendah antar seed", ""],
                [[fmt_angka(r["beta"], 2), f4(r["mse_rekonstruksi_val"]), f4(r["wasserstein"]), fmt_angka(r["pct_sesuai_ispu"], 2), fmt_angka(r["min_pct_sesuai_ispu"], 2),
                  TERPILIH if abs(r["beta"] - cfg["beta_terpilih"]) < 1e-9 else ""] for r in H.TABEL_BETA], ["r nu", "r", "r", "r", "r", ""]), "Rata-rata 3 seed · data validasi"),
            K.catatan(H.SYARAT_PEMILIHAN_BETA)),
    ))

with t[3]:
    tampil(K.tumpukan(
        K.kartu("Proses pencarian (metode utama: prior + sparsifikasi)", K.alur([
            ("Bangkitkan", f"CVAE membangkitkan {art.n_kandidat} kandidat untuk kategori target"),
            ("Validasi", f"Kelas prediksi = target dan P ≥ {art.prob_min:.2f}"),
            ("Plausibilitas", f"Dalam rentang data latih; jarak tetangga terdekat ≤ {art.ambang_nn:.4f}"),
            ("Pilih", "Kandidat dengan jarak L1 terkecil dari kondisi awal"),
            ("Sederhanakan", "Kembalikan perubahan terkecil selama masih valid dan plausibel"),
        ])),
        K.kelompok(
            K.kartu("Evaluasi pada data uji baris lengkap", K.tabel(
                ["Skenario", "Instans", "Validitas", "Plausibilitas", "Rata-rata parameter berubah"],
                [[f"<b>{k}</b>", str(v["n"]), f"{v['validity_pct']:.0f}%", f"{v['plausibility_pct']:.0f}%", fmt_angka(v["sparsity_rata2"], 2)] for k, v in H.EVALUASI_CF.items()],
                ["", "r", "r", "r", "r"]), "Keluaran notebook"),
            K.catatan("Aplikasi memakai seed tetap pada pembangkit acak, sehingga hasil untuk sebuah baris data dapat berbeda dari angka notebook. Setiap counterfactual yang ditampilkan tetap divalidasi oleh model yang sama.")),
    ))

with t[4]:
    tampil(K.tumpukan(
        K.kelompok(
            K.kartu("Metode", K.kv([("Penjelas", "SHAP Exact"), ("Masker", "Independent"), ("Data latar", "50 baris latih"), ("Nilai dasar (notebook)", fmt_angka(H.SHAP_NILAI_DASAR, 3))])),
            K.catatan("Skor keparahan <b>S = P(SEDANG) + 2 × P(TIDAK SEHAT)</b>. SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat.")),
    ))

with t[5]:
    tampil(K.tumpukan(
        K.grid(
            K.kartu("Enam fitur masukan", K.tabel(["#", "Parameter", "Kolom data", "Satuan", "Rentang data latih"],
                    [[str(j + 1), f"<b>{n}</b>", art.kolom[j], "sub-indeks ISPU", f"{art.x_min[j]:.0f}–{art.x_max[j]:.0f}"] for j, n in enumerate(pp.NAMA_TAMPIL)], ["c", "", "nw", "nw", "r nw"]), "Urutan sama dengan pelatihan"),
            K.kartu("Tiga kategori", K.tabel(["Label", "Kategori", "Sub-indeks tertinggi"],
                    [[str(j), K.lencana(n), r] for j, (n, r) in enumerate(zip(art.nama_kelas, [f"≤ {art.batas_target[0]}", f"{art.batas_target[0] + 1}–{art.batas_target[1]}", f"{art.batas_target[1] + 1}–{pp.BATAS_MAKS}"]))], ["c", "", "r"])),
            cls="g75"),
    ))

with t[6]:
    i = art.info
    tampil(K.tumpukan(
        K.kelompok(
            K.kartu("Lingkungan", K.kv([("Perangkat inferensi", art.device.upper()), ("PyTorch", i.get("torch", "—")), ("scikit-learn", i.get("sklearn", "—")),
                                       ("Data latih pendukung", f"{i.get('n_latih', '—')} baris"), ("Ambang probabilitas", f"{art.prob_min:.2f}"), ("Scaler", "RobustScaler (hasil pelatihan)")])),
            *[K.catatan(w, "warn") for w in i.get("peringatan_versi", [])]),
    ))
