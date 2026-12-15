"""Diagnosa tiga kegagalan validasi (B1, E1, D1). Hanya MEMBACA dan MENCETAK; tidak mengubah apa pun."""
import copy, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from utils import counterfactual as cf, preprocessing as pp


def proba_float64(art, x):
    ft = getattr(art.backend, "ft", None)
    if ft is None:
        return None
    import torch
    m = copy.deepcopy(ft).double().cpu().eval()
    with torch.inference_mode():
        return torch.softmax(m(torch.as_tensor(np.asarray(x), dtype=torch.float64)), 1).numpy()


def proba_tanpa_fastpath(art, x):
    try:
        import torch
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:
        return None
    try:
        return art.backend.proba(x)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)


def bagian1(art, ref):
    print("=" * 78 + "\nBAGIAN 1 - probabilitas: referensi notebook (GPU) vs backend CPU\n" + "=" * 78)
    x, p_ref = ref["x_scaled"], ref["proba"]
    p32 = art.backend.proba(x)
    p64 = proba_float64(art, x)
    p_nf = proba_tanpa_fastpath(art, x)
    mx = lambda a, b: float(np.abs(a - b).max())
    print(f"device backend            : {art.device}")
    print(f"maks |ref(GPU) - CPU32|   : {mx(p_ref, p32):.3e}")
    if p64 is not None:
        print(f"maks |ref(GPU) - CPU64|   : {mx(p_ref, p64):.3e}   <- CPU64 = pembanding paling teliti")
        print(f"maks |CPU32   - CPU64|    : {mx(p32, p64):.3e}   <- galat pembulatan float32 di CPU")
    if p_nf is not None:
        print(f"maks |CPU32 fastpath mati - CPU32| : {mx(p_nf, p32):.3e}")
    i, k = np.unravel_index(np.abs(p_ref - p32).argmax(), p_ref.shape)
    print(f"selisih terbesar: instans ke-{i} (idx uji {int(ref['ids'][i])}), kelas {art.nama_kelas[k]}")
    print("  ref  :", np.round(p_ref[i].astype(float), 6).tolist())
    print("  CPU32:", np.round(p32[i].astype(float), 6).tolist())
    if p64 is not None:
        print("  CPU64:", np.round(p64[i], 6).tolist())
    nilai = np.array([0.0, 1.0, 2.0])
    print(f"maks |skor ref - skor CPU32| : {float(np.abs(ref['skor'] - p32 @ nilai).max()):.3e}  (E1 bergantung langsung pada probabilitas)")


def bagian2(art, ref):
    print("\n" + "=" * 78 + "\nBAGIAN 2 - counterfactual yang berbeda dari notebook (seed 42 + idx)\n" + "=" * 78)
    ids = list(ref["ids"]); ada = False
    for m in range(len(ref["cf_idx"])):
        i, a, t = int(ref["cf_idx"][m]), int(ref["cf_asal"][m]), int(ref["cf_target"][m])
        r0 = ref["raw"][ids.index(i)]
        h = cf.cari_counterfactual(r0, a, t, art, seed=int(ref["seed"]) + i)
        nb_valid = bool(ref["cf_valid"][m]); nb_raw = ref["cf_raw"][m]
        sama = (h.berhasil == nb_valid) and (not h.berhasil or (np.array_equal(h.raw_cf, nb_raw) and h.n_ubah == int(ref["cf_n_ubah"][m])))
        if sama:
            continue
        ada = True
        ns = f"{art.nama_kelas[a]} -> {art.nama_kelas[t]}"
        print(f"\n--- idx {i} | {ns}")
        print("awal         :", r0.astype(int).tolist())
        print("CF notebook  :", np.round(nb_raw).astype(int).tolist(), f"| n_ubah={int(ref['cf_n_ubah'][m])} P={float(ref['cf_p_cf'][m]):.4f} plausibel={bool(ref['cf_plausible'][m])}")
        if h.berhasil:
            print("CF backend   :", h.raw_cf.astype(int).tolist(), f"| n_ubah={h.n_ubah} P={h.proba_cf[t]:.4f} plausibel={h.plausibel}")
        else:
            print("CF backend   : gagal")
        xs_nb = pp.ke_skala(np.asarray(nb_raw, float)[None], art)
        p_nb = art.backend.proba(xs_nb)[0]
        pl_nb = bool(cf._plausible(art, np.asarray(nb_raw, float)[None], xs_nb)[0])
        print(f"CF notebook dinilai backend: P(target)={p_nb[t]:.4f} valid={bool(p_nb.argmax()==t and p_nb[t]>=art.prob_min)} plausibel={pl_nb}")

        raw_c = cf._buat_kandidat(art, t, int(ref["seed"]) + i)
        xs_c = pp.ke_skala(raw_c, art)
        P = art.backend.proba(xs_c); Pt = P[:, t]; kls = P.argmax(1)
        d_nn = art.nn.kneighbors(xs_c)[0][:, 0]
        dalam = ((raw_c >= art.x_min) & (raw_c <= art.x_max)).all(axis=1)
        valid = (kls == t) & (Pt >= art.prob_min); plaus = dalam & (d_nn <= art.ambang_nn)
        x_awal = pp.ke_skala32(r0, art)
        jarak = np.abs(xs_c - x_awal).sum(1)
        print(f"kandidat: valid={valid.sum()} valid&plausibel={(valid & plaus).sum()} dari {len(raw_c)}")
        print(f"kandidat dekat ambang: |P-{art.prob_min}|<1e-3 -> {int(((kls==t) & (np.abs(Pt-art.prob_min)<1e-3)).sum())} | "
              f"|jarak NN-ambang|<1e-3 -> {int((np.abs(d_nn-art.ambang_nn)<1e-3).sum())}")
        pantas = np.where((kls == t) & (Pt > 0.85) & dalam)[0]
        pantas = pantas[np.argsort(jarak[pantas])][:8]
        print("8 kandidat terdekat (P(target)>0,85) | jarak L1 | P(target) | P-ambang | valid | plausibel | dNN-ambang")
        for r in pantas:
            print(f"   #{int(r):4d} | {jarak[r]:.4f} | {Pt[r]:.5f} | {Pt[r]-art.prob_min:+.5f} | {bool(valid[r])!s:5} | {bool(plaus[r])!s:5} | {d_nn[r]-art.ambang_nn:+.5f}")
    if not ada:
        print("Semua counterfactual identik dengan notebook.")


def main():
    from utils.model_loader import muat_artefak
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "tests" / "referensi_notebook.npz"
    ref = dict(np.load(path, allow_pickle=False))
    art = muat_artefak()
    bagian1(art, ref)
    bagian2(art, ref)


if __name__ == "__main__":
    main()
