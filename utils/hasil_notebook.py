"""Angka yang ditampilkan aplikasi. SEMUA nilai di sini disalin dari keluaran sel notebook
Skripsi_Terintegrasi_Revisi16_final2.ipynb (nomor sel tertera). Tidak ada angka lain yang boleh
ditampilkan sebagai hasil penelitian. Jika notebook dijalankan ulang dan angkanya berubah, perbarui file ini.
"""

# Sel 100-101: pembagian kronologis 70/15/15 berdasarkan tanggal unik
UKURAN_SPLIT = {"train": 2628, "validasi": 412, "test": 430}
UKURAN_SPLIT_LENGKAP = {"train": 2085, "validasi": 357, "test": 367}   # baris dengan keenam polutan teramati asli
RENTANG_DATA = "Desember 2022 – September 2025"      # sel 83
JUMLAH_STASIUN = 5                                    # sel 80 (assert nunique == 5)

# Sel 128: hasil tuning FT-Transformer pada validasi (konfigurasi terpilih: d_token=16, n_layers=1)
TUNING_FT = [
    {"d_token": 16, "n_layers": 1, "parameter": 3571,   "val_loss": 0.0302, "epoch_terbaik": 72, "val_acc": 0.9970, "val_macro_f1": 0.9954},
    {"d_token": 32, "n_layers": 1, "parameter": 13283,  "val_loss": 0.0100, "epoch_terbaik": 97, "val_acc": 1.0000, "val_macro_f1": 1.0000},
    {"d_token": 32, "n_layers": 2, "parameter": 25987,  "val_loss": 0.0261, "epoch_terbaik": 51, "val_acc": 0.9970, "val_macro_f1": 0.9954},
    {"d_token": 64, "n_layers": 2, "parameter": 101123, "val_loss": 0.0330, "epoch_terbaik": 95, "val_acc": 0.9970, "val_macro_f1": 0.9954},
    {"d_token": 32, "n_layers": 3, "parameter": 38691,  "val_loss": 0.0342, "epoch_terbaik": 73, "val_acc": 0.9970, "val_macro_f1": 0.9954},
    {"d_token": 64, "n_layers": 3, "parameter": 151107, "val_loss": 0.0556, "epoch_terbaik": 29, "val_acc": 0.9911, "val_macro_f1": 0.9864},
]
ATURAN_PEMILIHAN_FT = ("Model paling sederhana (parameter paling sedikit) di antara konfigurasi yang Macro-F1 validasinya "
                       "tidak lebih dari 0,01 di bawah yang terbaik (sel 128).")

# Sel 132: FT-Transformer (tuning) pada data test
METRIK_TEST_SEMUA_BARIS = {"akurasi": 0.9837, "macro_f1": 0.9161, "roc_auc_ovr": 0.9356, "n": 430}
METRIK_TEST_BARIS_LENGKAP = {"akurasi": 0.9973, "macro_f1": 0.9849, "roc_auc_ovr": 0.9999, "n": 367}
LAPORAN_KLASIFIKASI_SEMUA_BARIS = {   # sel 132
    "BAIK":        {"presisi": 0.9167, "recall": 0.6471, "f1": 0.7586, "n": 17},
    "SEDANG":      {"presisi": 0.9822, "recall": 0.9970, "f1": 0.9896, "n": 333},
    "TIDAK SEHAT": {"presisi": 1.0000, "recall": 1.0000, "f1": 1.0000, "n": 80},
}
MATRIKS_KONFUSI_SEMUA_BARIS = [[11, 6, 0], [1, 332, 0], [0, 0, 80]]    # baris = aktual, kolom = prediksi

# Sel 153: pemilihan beta CVAE (rata-rata 3 seed, validasi); beta terpilih = 0,25
TABEL_BETA = [
    {"beta": 0.01, "mse_rekonstruksi_val": 0.0047, "wasserstein": 0.3955, "pct_sesuai_ispu": 70.97, "min_pct_sesuai_ispu": 67.73},
    {"beta": 0.05, "mse_rekonstruksi_val": 0.0275, "wasserstein": 0.3617, "pct_sesuai_ispu": 85.33, "min_pct_sesuai_ispu": 74.70},
    {"beta": 0.25, "mse_rekonstruksi_val": 0.1380, "wasserstein": 0.3630, "pct_sesuai_ispu": 96.37, "min_pct_sesuai_ispu": 95.70},
    {"beta": 0.50, "mse_rekonstruksi_val": 0.1928, "wasserstein": 0.3811, "pct_sesuai_ispu": 98.48, "min_pct_sesuai_ispu": 98.03},
    {"beta": 1.00, "mse_rekonstruksi_val": 0.4054, "wasserstein": 0.4510, "pct_sesuai_ispu": 99.58, "min_pct_sesuai_ispu": 99.07},
]
SYARAT_PEMILIHAN_BETA = "Syarat: % sampel sesuai batas ISPU ≥ 85 pada seed terburuk; dipilih Wasserstein rata-rata terkecil (sel 153)."

# Sel 168: sanity check plausibility
PLAUSIBILITY_DATA_ASLI_TEST_PCT = 91.0

# Sel 171 dan 176 (varian utama 'A: prior + sparsifikasi', data uji baris lengkap)
EVALUASI_CF = {
    "TIDAK SEHAT → SEDANG": {"n": 74,  "validity_pct": 100.0, "plausibility_pct": 100.0, "sparsity_rata2": 1.28},
    "SEDANG → BAIK":        {"n": 281, "validity_pct": 100.0, "plausibility_pct": 100.0, "sparsity_rata2": 2.12},
    "TIDAK SEHAT → BAIK":   {"n": 74,  "validity_pct": 100.0, "plausibility_pct": 100.0, "sparsity_rata2": 2.45},
}
EVALUASI_GENERATIF = {"pct_sesuai_ispu_rata2": 96.467}     # sel 176

# Sel 178
SHAP_NILAI_DASAR = 0.911
SHAP_N_INSTANS = 367
# Sel 180: kontribusi global rata-rata |SHAP| terhadap skor keparahan (% terhadap total, data test lengkap)
SHAP_KONTRIBUSI_GLOBAL_PCT = {"PM2.5": 76.43, "PM10": 13.01, "SO2": 6.50, "NO2": 3.68, "O3": 0.26, "CO": 0.11}
