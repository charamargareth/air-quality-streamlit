"""PEMERIKSAAN AWAL tanpa PyTorch (NumPy murni). BUKAN pengganti validasi dengan model PyTorch asli.

Yang diperiksa: bobot .pth terbaca benar, forward-pass FT-Transformer dan decoder CVAE (ditulis ulang di NumPy)
menghasilkan probabilitas yang masuk akal terhadap contoh yang tercetak di notebook (sel 173), dan logika modul
utils/counterfactual.py + preprocessing.py berjalan. Generator acak NumPy BERBEDA dari torch.Generator,
jadi kandidat counterfactual di sini tidak identik dengan notebook/aplikasi.

Jalankan dari folder project:  python tools/cek_numpy_sandbox.py
"""
import collections, json, pickle, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.special import erf
from sklearn.neighbors import NearestNeighbors

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from utils.artefak import Artefak
from utils import preprocessing as pp, counterfactual as cf, prediction as pr


class _Stor:
    def __init__(self, key): self.key = key
class _T:
    def __init__(self, stor, off, size, stride): self.stor, self.off, self.size, self.stride = stor, off, tuple(size), tuple(stride)
def _rebuild(stor, off, size, stride, *a, **k): return _T(stor, off, size, stride)

class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == "_rebuild_tensor_v2": return _rebuild
        if name == "OrderedDict": return collections.OrderedDict
        if "Storage" in name: return name
        return super().find_class(mod, name)
    def persistent_load(self, pid): return _Stor(pid[2])

def baca_pth(path):
    z = zipfile.ZipFile(path); nama = [n for n in z.namelist() if n.endswith("data.pkl")][0]; pref = nama[:-len("data.pkl")]
    d = _U(z.open(nama)).load(); out = {}
    for k, t in d.items():
        buf = np.frombuffer(z.read(f"{pref}data/{t.stor.key}"), dtype="<f4")
        n = int(np.prod(t.size)) if t.size else 1
        out[k] = buf[t.off:t.off + n].reshape(t.size).astype(np.float64)
    return out

def ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b
gelu = lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2)))
def softmax(a): e = np.exp(a - a.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

class NumpyBackend:
    def __init__(self, ft, cv, n_layers, n_heads=4):
        self.P, self.C, self.L, self.H, self.latent_dim = ft, cv, n_layers, n_heads, 8
    def _logits(self, x):
        P = self.P; n = x.shape[0]; t = x[:, :, None] * P["weight"][None] + P["bias"][None]
        t = np.concatenate([np.broadcast_to(P["cls_token"], (n, 1, t.shape[-1])), t], axis=1); d = t.shape[-1]; hd = d // self.H
        for l in range(self.L):
            p = f"transformer.layers.{l}."
            qkv = t @ P[p + "self_attn.in_proj_weight"].T + P[p + "self_attn.in_proj_bias"]
            q, k, v = np.split(qkv, 3, axis=-1)
            sp = lambda a: a.reshape(n, -1, self.H, hd).transpose(0, 2, 1, 3)
            q, k, v = sp(q), sp(k), sp(v)
            a = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)) @ v
            a = a.transpose(0, 2, 1, 3).reshape(n, -1, d) @ P[p + "self_attn.out_proj.weight"].T + P[p + "self_attn.out_proj.bias"]
            t = ln(t + a, P[p + "norm1.weight"], P[p + "norm1.bias"])
            f = gelu(t @ P[p + "linear1.weight"].T + P[p + "linear1.bias"]) @ P[p + "linear2.weight"].T + P[p + "linear2.bias"]
            t = ln(t + f, P[p + "norm2.weight"], P[p + "norm2.bias"])
        c = ln(t[:, 0], P["norm.weight"], P["norm.bias"])
        return c @ P["fc.weight"].T + P["fc.bias"]
    def proba(self, x): return softmax(self._logits(np.asarray(x, dtype=np.float64)))
    def decode(self, z, target):
        C = self.C; h = np.concatenate([z, np.tile(np.eye(3)[target], (len(z), 1))], 1)
        h = np.maximum(h @ C["decoder.0.weight"].T + C["decoder.0.bias"], 0)
        h = np.maximum(h @ C["decoder.2.weight"].T + C["decoder.2.bias"], 0)
        return (h @ C["decoder.4.weight"].T + C["decoder.4.bias"]).astype(np.float32)
    def sample_z(self, n, seed): return np.random.RandomState(seed).randn(n, self.latent_dim)


def bangun_artefak():
    cfg = json.load(open(BASE / "artifacts/konfigurasi.json"))
    scaler = pickle.load(open(BASE / "artifacts/scaler.pkl", "rb"))
    npz = np.load(BASE / "artifacts/pendukung_counterfactual.npz")
    be = NumpyBackend(baca_pth(BASE / "models/ft_transformer_tuned.pth"), baca_pth(BASE / "models/cvae.pth"), cfg["ft_transformer"]["n_layers"])
    return Artefak(cfg, cfg["kolom"], cfg["nama_kelas"], scaler, be, npz["X_latih_lengkap"], npz["x_min"], npz["x_max"],
                   NearestNeighbors(n_neighbors=1).fit(npz["X_latih_lengkap"]), float(cfg["ambang_nn_plausibility"]), float(cfg["prob_min_cf"]),
                   int(cfg["n_kandidat"]), {int(k): v for k, v in cfg["batas_target"].items()})

# Contoh yang tercetak di notebook (sel 173): urutan PM10, PM2.5, SO2, CO, O3, NO2
CONTOH = [
    ("TIDAK SEHAT → SEDANG", 2, 1, [79, 132, 32, 19, 27, 59], [79, 99, 32, 19, 27, 59], 0.97),
    ("SEDANG → BAIK",        1, 0, [54, 87, 35, 10, 19, 26], [35, 47, 35, 10, 19, 26], 0.99),
    ("TIDAK SEHAT → BAIK",   2, 0, [79, 132, 32, 19, 27, 59], [30, 40, 32, 19, 27, 33], 1.00),
]

def main():
    art = bangun_artefak(); gagal = 0
    def cek(nama, ok, info=""):
        nonlocal gagal; gagal += (not ok); print(("[LOLOS] " if ok else "[GAGAL] ") + nama, info)

    cek("kolom konfigurasi == scaler.feature_names_in_", list(art.scaler.feature_names_in_) == art.kolom)
    cek("X_latih lengkap 2085 baris x 6", art.X_latih.shape == (2085, 6), str(art.X_latih.shape))
    rec = art.scaler.inverse_transform(art.X_latih)
    cek("inverse_transform(X_latih) berada di [x_min, x_max]", bool(((rec >= art.x_min - 1e-3) & (rec <= art.x_max + 1e-3)).all()))
    cek("data latih: nilai asli bulat (sub-indeks ISPU)", bool(np.allclose(rec, np.round(rec), atol=1e-3)))
    p_lat = art.backend.proba(art.X_latih); k_lat = p_lat.argmax(1)
    aturan = np.where(rec.max(1) <= 50, 0, np.where(rec.max(1) <= 100, 1, 2))
    cek("FT (numpy) vs aturan ISPU pada data latih", (k_lat == aturan).mean() > 0.99, f"akurasi terhadap aturan = {(k_lat == aturan).mean():.4f}")
    cek("jumlah baris latih per kelas (BAIK, SEDANG, TS)", True, str(np.bincount(aturan, minlength=3).tolist()))
    d_nn = art.nn.kneighbors(art.X_latih[:200])[0][:, 0]
    cek("jarak NN ke diri sendiri = 0 (sanity)", bool(np.allclose(d_nn, 0)))

    for nama, a, t, awal, cf_nb, p_nb in CONTOH:
        r = np.array(awal, float); h = pr.prediksi(r, art)
        cek(f"{nama}: kelas awal = {art.nama_kelas[a]}", h.kelas == a, f"proba={np.round(h.proba, 3)}")
        cek(f"{nama}: P(target) awal ≈ 0,00 (notebook)", h.proba[t] < 0.005, f"{h.proba[t]:.4f}")
        hc = pr.prediksi(np.array(cf_nb, float), art)
        cek(f"{nama}: counterfactual notebook -> P(target) ≈ {p_nb:.2f}", abs(hc.proba[t] - p_nb) < 0.0051, f"numpy={hc.proba[t]:.4f}")
        res = cf.cari_counterfactual(r, a, t, art, seed=cf.SEED_TETAP)
        ok = res.berhasil and res.proba_cf[t] >= art.prob_min and res.kelas_cf == t
        cek(f"{nama}: logika CF (RNG numpy) menghasilkan CF valid", ok,
            f"cf={res.raw_cf.astype(int).tolist() if res.berhasil else None} p={res.proba_cf[t]:.3f} plausibel={res.plausibel} n_ubah={res.n_ubah} frac_valid={res.frac_valid:.2f}" if res.berhasil else res.pesan)

    v = pp.validasi_input([79, 132, 32, 19, 27, 59], art); cek("validasi: input normal diterima", v.valid)
    for bad, ket in [([0, 50, 50, 50, 50, 50], "0"), ([-1, 50, 50, 50, 50, 50], "negatif"), ([None, 50, 50, 50, 50, 50], "kosong"),
                     (["a", 50, 50, 50, 50, 50], "teks"), ([50.5, 50, 50, 50, 50, 50], "desimal"), ([201, 50, 50, 50, 50, 50], ">200"),
                     ([float("nan"), 50, 50, 50, 50, 50], "NaN")]:
        cek(f"validasi: input {ket} ditolak", not pp.validasi_input(bad, art).valid)
    v = pp.validasi_input([2, 50, 50, 50, 50, 50], art)
    cek("validasi: nilai di luar rentang data latih -> peringatan (bukan galat)", v.valid and len(v.peringatan) >= 1, str(v.peringatan[:1]))
    try:
        cf.cari_counterfactual(np.array([10, 20, 10, 5, 5, 10.0]), 0, 1, art); cek("skenario tak didukung ditolak", False)
    except ValueError:
        cek("skenario tak didukung (BAIK→SEDANG) ditolak", True)
    print("\nRINGKASAN:", "SEMUA LOLOS" if gagal == 0 else f"{gagal} pemeriksaan GAGAL")
    sys.exit(1 if gagal else 0)

if __name__ == "__main__":
    main()
