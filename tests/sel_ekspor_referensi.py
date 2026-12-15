# ======================================================================================
# SEL EKSPOR SAMPEL REFERENSI  ->  tempel sebagai sel BARU di akhir notebook
# (Skripsi_Terintegrasi_Revisi16_final2.ipynb), jalankan SETELAH seluruh notebook selesai
# (butuh: sel 169 [hasil_cf, x_test_np, raw_test], sel 178 [shap_test], sel 188 [phi]).
# Hasil: referensi_notebook.npz  ->  salin ke folder tests/ pada project Streamlit.
# Sel ini TIDAK melatih apa pun dan tidak mengubah variabel notebook.
# ======================================================================================
import numpy as np, torch, torch.nn.functional as F

N_PER_SKENARIO = 6      # jumlah instans counterfactual per skenario yang diekspor
N_PER_KELAS = 4         # jumlah instans tambahan per kelas prediksi (untuk cek probabilitas dan SHAP)
NAMA_SK = {f'{nama_kelas[a]} → {nama_kelas[t]}': (a, t) for a, t in SKENARIO}

u_all = hasil_cf[hasil_cf['varian'] == VARIAN_UTAMA]
cf_idx, cf_asal, cf_target, cf_valid, cf_plaus, cf_nubah, cf_pawal, cf_pcf, cf_raw = [], [], [], [], [], [], [], [], []
for sk, (a, t) in NAMA_SK.items():
    for i in np.sort(u_all[u_all['skenario'] == sk]['idx'].unique())[:N_PER_SKENARIO]:
        r = u_all[(u_all['skenario'] == sk) & (u_all['idx'] == i)].iloc[0]
        cf_idx.append(int(i)); cf_asal.append(a); cf_target.append(t); cf_valid.append(bool(r['valid']))
        if r['valid']:
            cf_plaus.append(bool(r['plausible'])); cf_nubah.append(int(r['n_ubah'])); cf_pawal.append(float(r['p_awal'])); cf_pcf.append(float(r['p_cf']))
            cf_raw.append(raw_test[int(i)] + r[dcols].values.astype(float))
        else:
            cf_plaus.append(False); cf_nubah.append(-1); cf_pawal.append(np.nan); cf_pcf.append(np.nan); cf_raw.append(np.full(6, np.nan))

ids = set(cf_idx)
for k in range(3):
    ids |= set(np.where(pred_final == k)[0][:N_PER_KELAS].tolist())
ids = np.array(sorted(ids))

kls_ref, proba_ref = evaluasi_model(x_test_np[ids])

# CVAE: z tetap, tiga kelas
z_ref = torch.randn(16, cvae.latent_dim, generator=torch.Generator().manual_seed(SEED)).to(device)
dec_ref = []
with torch.no_grad():
    for k in range(3):
        c = F.one_hot(torch.full((16,), k), 3).float().to(device)
        dec_ref.append(cvae.decoder(torch.cat([z_ref, c], 1)).cpu().numpy())
dec_ref = np.stack(dec_ref)

np.savez('referensi_notebook.npz',
         ids=ids, raw=raw_test[ids], x_scaled=x_test_np[ids], proba=proba_ref, kelas=kls_ref,
         skor=f_skor(x_test_np[ids]), phi=phi[ids], base_values=np.asarray(shap_test.base_values)[ids],
         z=z_ref.cpu().numpy(), dec=dec_ref, dec_raw=np.stack([scaler.inverse_transform(d) for d in dec_ref]),
         cf_idx=np.array(cf_idx), cf_asal=np.array(cf_asal), cf_target=np.array(cf_target), cf_valid=np.array(cf_valid),
         cf_plausible=np.array(cf_plaus), cf_n_ubah=np.array(cf_nubah), cf_p_awal=np.array(cf_pawal), cf_p_cf=np.array(cf_pcf),
         cf_raw=np.array(cf_raw), seed=SEED, prob_min=PROB_MIN_CF, nilai_dasar_shap=float(np.mean(shap_test.base_values)))
print('Tersimpan: referensi_notebook.npz | instans proba/SHAP:', len(ids), '| instans counterfactual:', len(cf_idx),
      '| nilai dasar SHAP: %.4f' % np.mean(shap_test.base_values))
