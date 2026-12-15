# Air Quality Analysis & Optimization

Status: **backend tervalidasi terhadap notebook (38/38); UI Streamlit lima halaman sudah dibuat, menunggu uji di komputer Anda.**
Sumber kebenaran: `Skripsi_Terintegrasi_Revisi16_final2.ipynb`. Tidak ada training ulang, tidak ada fitting scaler baru.

## Struktur

```
air-quality-streamlit/
├── models/        ft_transformer_tuned.pth, cvae.pth
├── artifacts/     scaler.pkl, pendukung_counterfactual.npz, konfigurasi.json
├── utils/
│   ├── artefak.py        wadah artefak (tanpa torch)
│   ├── model_loader.py   class FTTransformerTuned & CVAE (salinan notebook sel 126, 148) + pemuat + backend PyTorch
│   ├── preprocessing.py  validasi input (sub-indeks ISPU 1–200, bilangan bulat), scaler
│   ├── prediction.py     probabilitas softmax FT-Transformer
│   ├── counterfactual.py CVAE -> validasi FT -> plausibility -> kandidat terdekat -> sparsifikasi
│   ├── explainability.py SHAP Exact untuk S = P(SEDANG) + 2·P(TIDAK SEHAT)
│   ├── hasil_notebook.py angka hasil penelitian (disalin dari keluaran notebook, nomor sel tertera)
│   ├── ui.py             cache model, gaya, helper halaman
│   ├── komponen.py       design system: token warna, CSS, komponen HTML (KPI, bar, skala, perbandingan, SHAP, alur)
│   └── visualization.py  format angka (koma desimal)
├── pages/         1_Dashboard, 2_Prediksi, 3_Counterfactual, 4_SHAP, 5_Informasi_Model
├── app.py         navigasi lima halaman (st.navigation), logo, gaya
├── assets/        logo.svg, ikon.svg
├── .streamlit/config.toml  tema dasar (navy, latar off-white)
├── tests/         validasi_notebook.py, sel_ekspor_referensi.py, uji_ui.py
├── tools/         smoke_backend.py, diagnosa_perbedaan.py, cek_numpy_sandbox.py, uji_ui_stub.py (sandbox)
└── requirements.txt
```

`scaler-2.pkl` pada unggahan sudah diganti namanya menjadi `scaler.pkl`.

## Pemasangan lokal

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   |   source .venv/bin/activate  (macOS/Linux)
pip install -r requirements.txt
```
`scikit-learn` harus 1.6.1 (versi pembuat scaler). Bila di komputer Anda torch CPU terlalu besar/lama dipasang, gunakan
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Langkah validasi (urutan)

1. **Uji asap backend (PyTorch asli):** `python tools/smoke_backend.py`
   Memuat kelima artefak, memprediksi contoh dari notebook (sel 173), mencari counterfactual, dan menghitung SHAP.
   Nilai dasar SHAP yang dicetak harus **≈ 0,911** (nilai notebook sel 178).
2. **Ekspor referensi dari notebook:** tempel isi `tests/sel_ekspor_referensi.py` sebagai sel baru di akhir notebook,
   jalankan, lalu salin `referensi_notebook.npz` ke folder `tests/`.
3. **Bandingkan dengan notebook:** `python tests/validasi_notebook.py`
   Semua baris harus `[LOLOS]`. Jika ada `[GAGAL]`, jangan lanjut ke UI; kirimkan keluarannya.
4. (Opsional) `python tools/cek_numpy_sandbox.py` — pemeriksaan awal NumPy, **bukan** pengganti langkah 1–3.

## Catatan penting

**Seed counterfactual.** Notebook memakai seed `42 + indeks baris uji` per instans. Aplikasi tidak punya indeks baris, jadi
memakai **seed tetap 42** (`SEED_TETAP`, `utils/counterfactual.py`). Konsekuensi: input yang sama selalu memberi hasil sama,
tetapi hasil untuk sebuah baris uji bisa berbeda dari notebook (z berbeda). Validitas tetap dijamin oleh pemeriksaan yang sama
(P ≥ 0,90 dan plausibility). `validasi_notebook.py` memakai seed `42 + idx` agar perbandingan persis, dan mencetak berapa
banyak hasil yang identik pada seed tetap.

**Input.** Enam parameter adalah *sub-indeks ISPU* (poin, bilangan bulat), bukan konsentrasi. Rentang yang diterima: 1–200
(0 dianggap tidak valid pada sel 77; kategori di atas 200 dibuang dari data pada sel 75). Nilai di luar rentang data latih
(`x_min`–`x_max`) diterima dengan peringatan. Tidak ada nilai yang diubah diam-diam.

**Counterfactual** hanya untuk TIDAK SEHAT→SEDANG, SEDANG→BAIK, TIDAK SEHAT→BAIK (kelas asal = kelas prediksi FT).
Hasil `berhasil=True` tetapi `plausibel=False` harus ditampilkan sebagai peringatan, bukan keberhasilan penuh.
Counterfactual adalah alternatif menurut model, bukan jaminan dampak di dunia nyata.

**SHAP** menjelaskan keluaran model, bukan hubungan sebab-akibat. Background (50 baris) direkonstruksi dari
`X_latih_lengkap` dengan `RandomState(42)`; kecocokannya dibuktikan lewat nilai dasar 0,911 (tes E2).

## Menjalankan aplikasi

```bash
conda activate skripsi-aq
python -m pip install -r requirements.txt
streamlit run app.py
```
Aplikasi terbuka di `http://localhost:8501`. Urutan penggunaan: Prediksi -> Counterfactual -> SHAP (halaman 3 dan 4 memakai hasil prediksi dari halaman 2).
Uji halaman dengan Streamlit asli: `python tests/uji_ui.py`.

## Sumber isi UI
- Angka hasil penelitian (ukuran data, metrik uji, tuning, beta, evaluasi counterfactual, kontribusi SHAP global) hanya dari `utils/hasil_notebook.py` (disalin dari keluaran notebook).
- Probabilitas, counterfactual, dan SHAP pada halaman 2-4 dihitung langsung oleh model yang dimuat dari artefak.
- Teks penjelasan umum (cara membaca skor, rentang kategori ISPU, "kategori ditentukan sub-indeks tertinggi") adalah narasi, bukan keluaran notebook; periksa kesesuaiannya dengan proposal Anda.

## Desain UI
- Konsep: *Modern Premium Analytics Dashboard*. Latar off-white, primer navy `#0B2545`, aksen teal `#0E7C86`, kategori BAIK hijau lembut, SEDANG amber, TIDAK SEHAT merah teredam. Font Inter (dengan cadangan font sistem).
- Seluruh token dan CSS ada di `utils/komponen.py`. Setiap komponen visual (KPI, bar probabilitas, skala kategori, perbandingan, SHAP, alur kerja) berupa HTML yang dibuat dari data model; tidak ada angka bawaan di komponen.
- Logo ada di `assets/` dan dipasang dengan `st.logo`. Bila versi Streamlit tidak mendukung, aplikasi tetap berjalan tanpa logo.
- Pratinjau tanpa Streamlit (khusus pengembangan): `python tools/uji_ui_stub.py --foto` membuat tangkapan layar komponen ke `/tmp/pratinjau`. Widget bawaan Streamlit hanya ditiru kasar pada pratinjau ini.

## Sistem spacing dan tata letak
Semua jarak memakai satu skala di `utils/komponen.py`: 4 / 8 / 12 / 16 / 24 / 32 / 40 / 48 px (`--sp-1` … `--sp-8`).

| Fungsi | Nilai |
|---|---|
| Padding card | 24px semua sisi |
| Padding tile (KPI, metode, status, hasil) | 20px 24px |
| Jarak antar-section (blok utama halaman) | 32px; awal seksi berlabel 40px |
| Jarak antar-card dalam grid, kolom, dan seksi | 24px |
| Label seksi ke isi | 16px |
| Heading card ke isi | 24px |
| Antar-elemen dalam card | 24px; antarbaris data 16px |
| Radius | container 14px, elemen bersarang 10px |

- Jarak antar-blok di Streamlit diatur lewat `gap` blok vertikal (bukan spacer atau margin per elemen): 32px di level halaman, 24px di dalam kolom.
- Aksen warna tile berupa elemen overlay (bukan `border`) agar isi semua tile sejajar.
- Responsif memakai *container query* yang mengikuti lebar konten: KPI dan metode 4 → 2 → 1 kolom; panel dua kolom menumpuk di bawah ±860px; alur kerja lima kolom di atas ±920px dan menjadi *stepper* vertikal di bawahnya.
- Acuan lebar utama adalah laptop ±1210–1280px (sidebar terbuka), bukan hanya layar lebar.
- Pemeriksaan otomatis (khusus pengembangan): `python tools/uji_ui_stub.py --foto` lalu `python tools/periksa_layout.py 1100 1210 1280 1440`. Mengukur kesamaan ukuran dan jarak, jarak antar-section, padding, jarak isi ke tepi container, overflow, serta posisi panah/konektor alur kerja.

### Isi tab (Informasi Model)
- Setiap tab dirender sebagai satu blok (`K.tumpukan`): jarak antar-card 24px dikendalikan komponen, tidak bergantung pada jarak bawaan Streamlit di dalam `st.tabs` (yang terukur nol pada tampilan nyata).
- Card beserta kotak keterangannya dibungkus `K.kelompok` (jarak 16px) sehingga terpisah jelas dari kelompok berikutnya.
- Jarak tab ke konten pertama 24px (16px padding bawaan panel tab + 8px dalam tumpukan).
- Tabel mereset gaya bawaan Streamlit (garis vertikal, bingkai luar, latar header); huruf Yunani pada header tidak di-uppercase (`class="nu"`).
