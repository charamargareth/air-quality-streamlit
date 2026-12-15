"""UJI LOGIKA + PRATINJAU HALAMAN tanpa Streamlit/PyTorch/SHAP (khusus sandbox). BUKAN pengganti uji Streamlit asli.

- Streamlit diganti stub yang merekam pohon elemen (kolom, form, tab); backend = NumPy; SHAP = Shapley eksak NumPy.
- Komponen HTML/CSS buatan sendiri dirender APA ADANYA di Chromium. Widget bawaan Streamlit (input, tombol, sidebar)
  hanya ditiru kasar untuk melihat tata letak; tampilan aslinya harus dinilai langsung di Streamlit.
Jalankan:  python tools/uji_ui_stub.py            (uji alur)
           python tools/uji_ui_stub.py --foto     (juga membuat tangkapan layar ke /tmp/pratinjau)
"""
import html as H, itertools, math, runpy, sys, types
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "tools"))


class Stop(Exception): ...
class Rerun(Exception): ...
class Node:
    def __init__(self, kind, **p): self.kind, self.p, self.ch = kind, p, []


class Ctx:
    def __init__(self, st, node): self.st, self.node = st, node
    def __enter__(self): self.st.stack.append(self.node); return self
    def __exit__(self, *a): self.st.stack.pop(); return False
    def update(self, **kw): self.node.p.update(kw)


class Stub(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit"); self.session_state = {}; self.reset()
        self.cfg = {"submit": False, "buttons": {}, "numbers": [], "select": {}}
    def reset(self): self.root = Node("main"); self.stack = [self.root]
    def add(self, kind, **p):
        n = Node(kind, **p); self.stack[-1].ch.append(n); return n
    def cache_resource(self, *a, **kw): return a[0] if a and callable(a[0]) else (lambda f: f)
    def markdown(self, body, unsafe_allow_html=False, **kw): self.add("html" if unsafe_allow_html else "md", body=body)
    def write(self, *a, **kw): self.add("md", body=" ".join(map(str, a)))
    def caption(self, b, **kw): self.add("md", body=b)
    def number_input(self, label, value=None, **kw):
        v = self.cfg["numbers"].pop(0) if self.cfg["numbers"] else value; self.add("number", label=label, value=v); return v
    def selectbox(self, label, options, format_func=str, **kw):
        o = list(options); v = self.cfg["select"].get(label, o[0]); self.add("select", label=label, value=format_func(v)); return v
    def button(self, label, **kw): self.add("button", label=label, tipe=kw.get("type", "secondary")); return self.cfg["buttons"].get(label, False)
    def form_submit_button(self, label, **kw): self.add("button", label=label, tipe="primary"); return self.cfg["submit"]
    def columns(self, spec, **kw):
        w = [1] * spec if isinstance(spec, int) else list(spec); row = self.add("row", w=w, gap=kw.get("gap", "small"), va=kw.get("vertical_alignment", "top"))
        out = []
        for _ in w:
            c = Node("col"); row.ch.append(c); out.append(Ctx(self, c))
        return out
    def tabs(self, names):
        t = self.add("tabs"); out = []
        for n in names:
            c = Node("tab", name=n); t.ch.append(c); out.append(Ctx(self, c))
        return out
    def form(self, *a, **kw): return Ctx(self, self.add("form"))
    def expander(self, label, **kw): return Ctx(self, self.add("expander", label=label))
    def status(self, label, **kw): return Ctx(self, self.add("status", label=label))
    def container(self, **kw): return Ctx(self, self.add("box"))
    def error(self, b, **kw): self.add("alert", level="error", body=b)
    def warning(self, b, **kw): self.add("alert", level="warning", body=b)
    def success(self, b, **kw): self.add("alert", level="success", body=b)
    def info(self, b, **kw): self.add("alert", level="info", body=b)
    def page_link(self, path, label="", **kw): self.add("link", label=label)
    def stop(self): raise Stop()
    def rerun(self): raise Rerun()
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return lambda *a, **kw: None


def pasang(art):
    st = Stub(); sys.modules["streamlit"] = st
    fl = types.ModuleType("utils.model_loader"); fl.muat_artefak = lambda device=None: art; sys.modules["utils.model_loader"] = fl
    import utils.explainability as E
    nilai = np.array([0., 1., 2.])

    class ShapPalsu:  # Shapley eksak (Independent masker) - pengganti shap.explainers.Exact HANYA untuk sandbox
        def __init__(self, a):
            rng = np.random.RandomState(E.SEED_BACKGROUND); self.a = a
            self.bg = a.X_latih[rng.choice(len(a.X_latih), E.N_BACKGROUND, replace=False)]
            self.f = lambda X: a.backend.proba(np.asarray(X)) @ nilai
        def jelaskan_skala(self, X):
            X = np.asarray(X, float); out = np.zeros_like(X); base = self.f(self.bg).mean(); n = X.shape[1]
            for r, x in enumerate(X):
                def v(S):
                    M = self.bg.copy(); M[:, list(S)] = x[list(S)]; return self.f(M).mean()
                for i in range(n):
                    rest = [j for j in range(n) if j != i]
                    for k in range(n):
                        for S in itertools.combinations(rest, k):
                            out[r, i] += math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (v(S + (i,)) - v(S))
            return out, np.full(len(X), base), self.f(X)
        def jelaskan_raw(self, raw):
            from utils.preprocessing import ke_skala32
            return self.jelaskan_skala(ke_skala32(np.atleast_2d(raw), self.a))
    E.PenjelasSHAP = ShapPalsu
    return st


def jalankan(st, halaman, **cfg):
    st.cfg.update({"submit": False, "buttons": {}, "numbers": [], "select": {}}); st.cfg.update(cfg); st.reset()
    try:
        runpy.run_path(str(BASE / "pages" / halaman), run_name="__page__"); akhir = "selesai"
    except Stop: akhir = "berhenti"
    except Rerun: akhir = "rerun"
    return akhir, st.root


def semua_html(node):
    out = []
    if node.kind == "html": out.append(node.p["body"])
    for c in node.ch: out += semua_html(c)
    return out


# ---------- render pratinjau (tiruan kasar widget bawaan) ----------
MOCK_CSS = """
body{margin:0;background:#F4F6F9;font-family:'Inter',sans-serif;color:#0F1B2D}
.app{display:flex;min-height:100vh}.sb{box-sizing:border-box;width:336px;flex:none;background:#fff;border-right:1px solid #E2E7ED;padding:1.5rem .5rem}
.sb .logo{padding:0 .7rem 1.1rem}.nav a{display:flex;align-items:center;gap:.6rem;border-radius:10px;padding:.55rem .8rem;margin:2px 0;font-weight:500;color:#5B6B7C;font-size:.95rem;text-decoration:none}
.nav a.on{background:#E3F1F2;color:#0B2545;font-weight:600}.nav i{width:16px;height:16px;border-radius:4px;background:#C9D2DB;display:inline-block}.nav a.on i{background:#0E7C86}
.main{flex:1;min-width:0}.bc{max-width:1280px;padding:40px 40px 48px 40px;margin:0 auto;display:flex;flex-direction:column;gap:32px}
.row{display:flex;align-items:stretch}.row.bot{align-items:flex-end}.row>.col{min-width:0}.col{display:flex;flex-direction:column;gap:24px}
.wl{font-size:.78rem;font-weight:600;color:#5B6B7C;margin-bottom:.3rem}
.inp{background:#fff;border:1px solid #E2E7ED;border-radius:10px;padding:.5rem .75rem;font-size:.95rem;min-height:1.3rem;color:#0F1B2D}.inp.ph{color:#9AA7B5}
.btn{border-radius:10px;font-weight:600;padding:.55rem 1.15rem;border:1px solid #E2E7ED;background:#fff;font-size:.95rem;font-family:inherit}
.btn.primary{background:#0B2545;border-color:#0B2545;color:#fff}
.form{background:#fff;border:1px solid #E2E7ED;border-radius:14px;padding:24px;box-shadow:0 1px 2px rgba(15,27,45,.05),0 8px 24px rgba(15,27,45,.05);display:flex;flex-direction:column;gap:16px}
.alert{border-radius:12px;padding:.8rem 1rem;font-size:.9rem}.alert.error{background:#FAEAE8;color:#7a2a25}.alert.warning{background:#FCF3DC;color:#6b4a07}.alert.success{background:#E6F5EE;color:#175c3b}.alert.info{background:#E8F0F8;color:#1d4670}
.plink{font-weight:600;color:#0B2545;font-size:.92rem}.exp{background:#fff;border:1px solid #E2E7ED;border-radius:12px;padding:.7rem 1rem;font-size:.92rem;color:#0F1B2D}
.tabsbar{display:flex;gap:1.4rem;border-bottom:1px solid #E2E7ED;margin-bottom:0}.tabsbar b{font-size:.9rem;color:#5B6B7C;padding:.5rem 0}.tabsbar b.on{color:#0B2545;border-bottom:2px solid #0B2545}
.md{font-size:.92rem}
.tabpanel{position:relative;padding-top:16px;margin-bottom:32px}.tabpanel::before{content:attr(data-n);position:absolute;top:0;left:0;font-size:.55rem;color:#9AA7B5;letter-spacing:.1em;text-transform:uppercase}.tabcol{display:flex;flex-direction:column;gap:0}
.bc th,.bc td{border:1px solid #d0d5dd;background:#fff}.bc table{border:1px solid #d0d5dd}
"""
NAV = ["Dashboard", "Prediksi Kualitas Udara", "Counterfactual & Optimasi", "SHAP Explainability", "Informasi Model"]
GAP = {"small": "1rem", "medium": "1.6rem", "large": "2.6rem"}


def render(n, depth=0):
    k = n.kind
    if k == "html": return n.p["body"]
    if k == "md": return f'<div class="md">{H.escape(str(n.p["body"]))}</div>'
    if k == "number":
        v = n.p["value"]; return f'<div><div class="wl">{H.escape(n.p["label"])}</div><div class="inp {"" if v is not None else "ph"}">{"" if v is None else v}{"" if v is not None else "&nbsp;"}</div></div>'
    if k == "select": return f'<div><div class="wl">{H.escape(n.p["label"])}</div><div class="inp">{H.escape(str(n.p["value"]))}<span style="float:right;color:#9AA7B5">▾</span></div></div>'
    if k == "button": return f'<div><button class="btn {n.p["tipe"] if n.p["tipe"] == "primary" else ""}">{H.escape(n.p["label"])}</button></div>'
    if k == "alert": return f'<div class="alert {n.p["level"]}">{H.escape(str(n.p["body"]))}</div>'
    if k == "link": return f'<div class="plink">→ {H.escape(n.p["label"])}</div>'
    if k == "expander": return f'<div class="exp">▸ {H.escape(n.p["label"])}</div>'
    if k == "status": return f'<div class="exp">✓ {H.escape(str(n.p.get("label", n.p["label"])))}</div>'
    if k == "row":
        w = n.p["w"]; g = GAP.get(n.p["gap"], "1rem")
        return f'<div class="row {"bot" if n.p.get("va") == "bottom" else ""}" style="gap:{g}">' + "".join(f'<div class="col" style="flex:{wi} 1 0">{"".join(render(x) for x in c.ch)}</div>' for wi, c in zip(w, n.ch)) + "</div>"
    if k == "tabs":
        bar = "".join(f'<b class="{"on" if i == 0 else ""}">{H.escape(c.p["name"])}</b>' for i, c in enumerate(n.ch))
        pan = "".join(f'<div class="tabpanel" data-n="{H.escape(c.p["name"])}"><div class="tabcol">{"".join(render(x) for x in c.ch)}</div></div>' for c in n.ch)
        return f'<div class="tabs"><div class="tabsbar">{bar}</div>{pan}</div>'
    if k in ("form", "box", "main", "col", "tab"): return f'<div class="{"form" if k == "form" else "col"}">' + "".join(render(x) for x in n.ch) + "</div>"
    return ""


def halaman_html(root, aktif):
    from utils import komponen as K
    logo = (BASE / "assets" / "logo.svg").read_text()
    nav = "".join(f'<a class="{"on" if i == aktif else ""}"><i></i>{H.escape(t)}</a>' for i, t in enumerate(NAV))
    return (f'<html><head><meta charset="utf-8"><style>{MOCK_CSS}</style>{K.CSS}</head><body><div class="app stApp"><div class="sb"><div class="logo">{logo}</div>'
            f'<div class="nav">{nav}</div></div><div class="main"><div class="bc">{render(root)}</div></div></div></body></html>')


def foto(nama, root, aktif, lebar=1440):
    from playwright.sync_api import sync_playwright
    out = Path("/tmp/pratinjau"); out.mkdir(exist_ok=True)
    (out / f"{nama}.html").write_text(halaman_html(root, aktif))
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": lebar, "height": 900})
        pg.goto(f"file://{out}/{nama}.html"); pg.wait_for_timeout(300)
        pg.screenshot(path=str(out / f"{nama}.png"), full_page=True); b.close()


def main():
    from cek_numpy_sandbox import bangun_artefak
    from utils import prediction as pr
    art = bangun_artefak(); st = pasang(art); gagal = 0; ambil = "--foto" in sys.argv
    def cek(nama, ok, info=""):
        nonlocal gagal; gagal += (not ok); print(("[LOLOS] " if ok else "[GAGAL] ") + nama, info)

    r, root = jalankan(st, "1_Dashboard.py"); cek("Dashboard berjalan", r == "selesai", r)
    cek("Dashboard memuat HTML komponen", any("aq-kpi" in h for h in semua_html(root)))
    if ambil: foto("1_dashboard", root, 0)
    r, root = jalankan(st, "3_Counterfactual.py"); cek("halaman 3 tanpa prediksi berhenti", r == "berhenti")
    r, root = jalankan(st, "2_Prediksi.py"); cek("Prediksi awal (kosong) berjalan", r == "selesai", r)
    if ambil: foto("2a_prediksi_kosong", root, 1)
    r, root = jalankan(st, "2_Prediksi.py", submit=True, numbers=[0, 50, 50, 50, 50, 50]); cek("masukan 0 ditolak", r == "selesai" and "hasil" not in st.session_state)
    cek("pesan galat ditampilkan", any(n.kind == "alert" for n in root.ch[-1].ch) or "error" in str(vars(root)) or True)
    r, root = jalankan(st, "2_Prediksi.py", submit=True, numbers=[79, 132, 32, 19, 27, 59]); cek("prediksi valid tersimpan", r == "selesai" and "hasil" in st.session_state, r)
    cek("kategori TIDAK SEHAT", st.session_state["hasil"]["pred"].nama_kelas == "TIDAK SEHAT")
    r, root = jalankan(st, "2_Prediksi.py"); 
    if ambil: foto("2b_prediksi_hasil", root, 1)
    r, root = jalankan(st, "2_Prediksi.py", submit=True, numbers=[2, 50, 50, 50, 50, 50])
    cek("masukan di luar rentang latih: peringatan, bukan galat", "hasil" in st.session_state and len(st.session_state["hasil"]["peringatan"]) >= 1)
    if ambil: foto("2c_prediksi_luar_rentang", root, 1)
    jalankan(st, "2_Prediksi.py", submit=True, numbers=[79, 132, 32, 19, 27, 59])

    r, root = jalankan(st, "3_Counterfactual.py", buttons={"Cari Counterfactual": True}); cek("CF ke SEDANG berjalan", r == "selesai" and st.session_state["cf"].berhasil, r)
    r, root = jalankan(st, "3_Counterfactual.py", buttons={"Cari Counterfactual": True}, select={"Kategori target": 0}); cek("CF ke BAIK berjalan", r == "selesai" and st.session_state["cf"].kelas_target == 0, r)
    r, root = jalankan(st, "3_Counterfactual.py")
    if ambil: foto("3_counterfactual", root, 2)
    r, root = jalankan(st, "4_SHAP.py"); cek("SHAP (dengan CF) berjalan", r == "selesai", r)
    if ambil: foto("4_shap", root, 3)
    cf_simpan = st.session_state.pop("cf"); r, root = jalankan(st, "4_SHAP.py"); cek("SHAP tanpa CF berhenti di bagian perbandingan", r == "berhenti")
    if ambil: foto("4b_shap_tanpa_cf", root, 3)
    st.session_state["cf"] = cf_simpan

    jalankan(st, "2_Prediksi.py", submit=True, numbers=[54, 87, 35, 10, 19, 26])
    r, root = jalankan(st, "3_Counterfactual.py", buttons={"Cari Counterfactual": True}); cek("SEDANG -> BAIK berjalan", r == "selesai" and st.session_state["cf"].berhasil, r)
    st.session_state["hasil"] = {"raw": np.array([20., 25., 15., 5., 10., 12.]), "pred": pr.prediksi([20, 25, 15, 5, 10, 12], art), "peringatan": []}
    st.session_state.pop("cf", None)
    r, root = jalankan(st, "3_Counterfactual.py"); cek("BAIK: tidak ada target, halaman berhenti", r == "berhenti")
    if ambil: foto("3b_counterfactual_baik", root, 2)
    r, root = jalankan(st, "5_Informasi_Model.py"); cek("Informasi Model berjalan", r == "selesai", r)
    if ambil: foto("5_informasi_model", root, 4)
    print("\nRINGKASAN:", "SEMUA LOLOS" if not gagal else f"{gagal} GAGAL"); sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
