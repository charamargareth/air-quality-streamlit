"""Memuat lima artefak penelitian. Tidak ada training dan tidak ada fitting ulang.

Class FTTransformerTuned dan CVAE disalin dari notebook
(Skripsi_Terintegrasi_Revisi16_final2.ipynb, sel 126 dan 148) tanpa perubahan logika.
"""
from __future__ import annotations

import json
import pickle
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

from .artefak import Artefak

BASE_DIR = Path(__file__).resolve().parent.parent
PATH_FT = BASE_DIR / "models" / "ft_transformer_tuned.pth"
PATH_CVAE = BASE_DIR / "models" / "cvae.pth"
PATH_SCALER = BASE_DIR / "artifacts" / "scaler.pkl"
PATH_NPZ = BASE_DIR / "artifacts" / "pendukung_counterfactual.npz"
PATH_CONFIG = BASE_DIR / "artifacts" / "konfigurasi.json"

# Tidak tersimpan di konfigurasi.json; nilai default FTTransformerTuned di notebook (sel 126).
# KONFIGURASI di notebook hanya memvariasikan d_token dan n_layers. d_ff = 4 * d_token.
N_HEADS = 4
DROPOUT = 0.1
VERSI_SKLEARN_SCALER = "1.6.1"   # versi scikit-learn saat scaler di-pickle


class FTTransformerTuned(nn.Module):
    # Sama dengan notebook sel 126
    def __init__(self, n_features=6, n_classes=3, d_token=32, n_heads=4, n_layers=2, d_ff=None, dropout=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        encoder = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_ff or 4 * d_token,
                                             dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.fc = nn.Linear(d_token, n_classes)

    def forward(self, x):
        x = x.unsqueeze(-1) * self.weight + self.bias
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1)
        return self.fc(self.norm(self.transformer(x)[:, 0]))


class CVAE(nn.Module):
    # Sama dengan notebook sel 148
    def __init__(self, input_dim=6, num_classes=3, latent_dim=8, hidden_dim=64):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + num_classes, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + num_classes, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim))

    def forward(self, x, y):
        y = F.one_hot(y, num_classes=self.num_classes).float()
        h = self.encoder(torch.cat([x, y], dim=1))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        recon_x = self.decoder(torch.cat([z, y], dim=1))
        return recon_x, mu, logvar


class TorchBackend:
    """Menjalankan FT-Transformer dan decoder CVAE (CPU atau GPU) hanya untuk inferensi."""

    def __init__(self, ft, cvae, device):
        self.ft, self.cvae, self.device = ft, cvae, device
        self.latent_dim = cvae.latent_dim

    def proba(self, x_scaled):
        # notebook: torch.softmax(model(torch.tensor(x_s, dtype=torch.float32)), dim=1)
        xt = torch.as_tensor(np.asarray(x_scaled), dtype=torch.float32).to(self.device)
        with torch.inference_mode():
            return torch.softmax(self.ft(xt), dim=1).cpu().numpy()

    def decode(self, z, target):
        n = len(z)
        zt = torch.as_tensor(np.asarray(z), dtype=torch.float32).to(self.device)
        c = F.one_hot(torch.full((n,), int(target)), 3).float().to(self.device)
        with torch.inference_mode():
            return self.cvae.decoder(torch.cat([zt, c], dim=1)).cpu().numpy()

    def sample_z(self, n, seed):
        # notebook (buat_kandidat, mode 'prior'): torch.randn(n, latent_dim, generator=Generator().manual_seed(seed)) di CPU
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(n, self.latent_dim, generator=g).numpy()


def _periksa_konsistensi(cfg, scaler, X_latih, x_min, x_max):
    kolom = cfg["kolom"]
    if len(kolom) != 6 or cfg["cvae"]["input_dim"] != 6 or cfg["cvae"]["num_classes"] != 3:
        raise ValueError("konfigurasi.json: jumlah fitur/kelas tidak 6/3.")
    nama_scaler = list(getattr(scaler, "feature_names_in_", kolom))
    if nama_scaler != list(kolom):
        raise ValueError(f"Urutan kolom konfigurasi.json {kolom} berbeda dari scaler {nama_scaler}.")
    if X_latih.ndim != 2 or X_latih.shape[1] != 6 or len(x_min) != 6 or len(x_max) != 6:
        raise ValueError("pendukung_counterfactual.npz: bentuk array tidak sesuai (diharapkan n x 6).")


@lru_cache(maxsize=1)
def muat_artefak(device: str | None = None) -> Artefak:
    """Memuat semua artefak. Hasilnya di-cache; di Streamlit dibungkus lagi dengan st.cache_resource."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    with open(PATH_CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with open(PATH_SCALER, "rb") as f:
            scaler = pickle.load(f)
    peringatan_versi = [str(x.message) for x in w]
    if sklearn.__version__ != VERSI_SKLEARN_SCALER:
        peringatan_versi.append(f"scikit-learn {sklearn.__version__} != {VERSI_SKLEARN_SCALER} (versi saat scaler dibuat); "
                                f"gunakan scikit-learn=={VERSI_SKLEARN_SCALER}.")

    npz = np.load(PATH_NPZ, allow_pickle=False)
    X_latih, x_min, x_max = npz["X_latih_lengkap"], npz["x_min"], npz["x_max"]
    _periksa_konsistensi(cfg, scaler, X_latih, x_min, x_max)

    # strict=True (default): gagal bila nama/bentuk bobot tidak cocok dengan arsitektur
    ft = FTTransformerTuned(n_features=len(cfg["kolom"]), n_classes=3, n_heads=N_HEADS, dropout=DROPOUT,
                            **cfg["ft_transformer"]).to(dev)
    ft.load_state_dict(torch.load(PATH_FT, map_location=dev, weights_only=True))
    ft.eval()
    cvae = CVAE(**cfg["cvae"]).to(dev)
    cvae.load_state_dict(torch.load(PATH_CVAE, map_location=dev, weights_only=True))
    cvae.eval()

    nn1 = NearestNeighbors(n_neighbors=1).fit(X_latih)   # pencarian tetangga terdekat, bukan training model

    return Artefak(
        config=cfg, kolom=list(cfg["kolom"]), nama_kelas=list(cfg["nama_kelas"]), scaler=scaler,
        backend=TorchBackend(ft, cvae, dev), X_latih=X_latih, x_min=x_min, x_max=x_max, nn=nn1,
        ambang_nn=float(cfg["ambang_nn_plausibility"]), prob_min=float(cfg["prob_min_cf"]),
        n_kandidat=int(cfg["n_kandidat"]), batas_target={int(k): v for k, v in cfg["batas_target"].items()},
        device=str(dev), info={"peringatan_versi": peringatan_versi, "sklearn": sklearn.__version__,
                               "torch": torch.__version__, "n_latih": int(len(X_latih))})
