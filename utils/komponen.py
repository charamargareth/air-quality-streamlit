"""Design system UI: token, CSS, dan komponen HTML. Tanpa Streamlit dan tanpa perhitungan model.

Semua fungsi mengembalikan string HTML satu baris (aman untuk st.markdown(unsafe_allow_html=True)).
Angka yang ditampilkan selalu berasal dari argumen (hasil model/notebook); tidak ada angka bawaan di sini.
"""
from __future__ import annotations

import html as _html
import re

esc = lambda s: _html.escape(str(s), quote=True)
KEY = {"BAIK": "baik", "SEDANG": "sedang", "TIDAK SEHAT": "tsehat"}


def mini(s: str) -> str:
    """Satu baris tanpa indentasi/baris kosong, agar markdown tidak memecah blok HTML."""
    return "".join(line.strip() for line in s.strip().splitlines())


_CSS_MENTAH = mini("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--bg:#F4F6F9;--surface:#FFFFFF;--ink:#0F1B2D;--muted:#5B6B7C;--faint:#8D99A8;--line:#E2E7ED;--line2:#EEF1F5;
--navy:#0B2545;--accent:#0E7C86;--accent-soft:#E3F1F2;
--baik:#2E9E6B;--baik-ink:#1E7A50;--baik-soft:#E6F5EE;
--sedang:#D4961A;--sedang-ink:#98680A;--sedang-soft:#FCF3DC;
--tsehat:#C2524B;--tsehat-ink:#A23A34;--tsehat-soft:#FAEAE8;
--sp-1:4px;--sp-2:8px;--sp-3:12px;--sp-4:16px;--sp-5:24px;--sp-6:32px;--sp-7:40px;--sp-8:48px;
--pad-card:24px;--pad-tile:20px 24px;--r:14px;--r-sm:10px;
--shadow:0 1px 2px rgba(15,27,45,.05),0 8px 24px rgba(15,27,45,.05)}
.stApp,.stApp div,.stApp p,.stApp label,.stApp button,.stApp input,.stApp li,.stApp a,.stApp td,.stApp th,.stApp textarea{font-family:'Inter',-apple-system,'Segoe UI',system-ui,sans-serif}
.stApp{background:var(--bg);color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stDecoration"],[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important;visibility:hidden}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1280px;padding:var(--sp-7) 40px var(--sp-8) 40px}
.block-container>[data-testid="stVerticalBlock"],[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]{gap:var(--sp-6)}
[data-testid="stColumn"] [data-testid="stVerticalBlock"],[data-testid="column"] [data-testid="stVerticalBlock"]{gap:var(--sp-5)}
[data-testid="stForm"] [data-testid="stVerticalBlock"]{gap:var(--sp-4)}
[data-testid="stHorizontalBlock"]{align-items:stretch}
/* sidebar */
[data-testid="stSidebar"]{background:#FFFFFF;border-right:1px solid var(--line)}
[data-testid="stSidebarHeader"]{padding:var(--sp-5) var(--sp-4) var(--sp-3) var(--sp-4)}
[data-testid="stSidebarNav"]{padding:0 var(--sp-2)}
[data-testid="stSidebarNavLink"]{border-radius:var(--r-sm);padding:var(--sp-2) var(--sp-3);margin:2px 0;font-weight:500;color:var(--muted)}
[data-testid="stSidebarNavLink"]:hover{background:#F1F4F8;color:var(--ink)}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:var(--accent-soft);color:var(--navy);font-weight:600}
/* widget native */
[data-testid="stWidgetLabel"] p{font-size:.78rem;font-weight:600;color:var(--muted);letter-spacing:.01em}
[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:var(--r-sm)!important;border:1px solid var(--line)!important;background:#FFFFFF!important}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:var(--accent)!important;box-shadow:0 0 0 3px rgba(14,124,134,.13)}
.stButton>button,[data-testid="stFormSubmitButton"]>button,[data-testid="stPageLink"] a{border-radius:var(--r-sm);font-weight:600;padding:var(--sp-2) var(--sp-4);border:1px solid var(--line);box-shadow:none;background:#FFFFFF;color:var(--ink)}
button[kind^="primary"],button[data-testid^="stBaseButton-primary"]{background:var(--navy)!important;border-color:var(--navy)!important;color:#FFFFFF!important}
button[kind^="primary"]:hover,button[data-testid^="stBaseButton-primary"]:hover{background:#15386A!important}
[data-testid="stForm"]{background:#FFFFFF;border:1px solid var(--line);border-radius:var(--r);padding:var(--pad-card);box-shadow:var(--shadow)}
[data-testid="stExpander"] details{border:1px solid var(--line);border-radius:var(--r-sm);background:#FFFFFF}
[data-testid="stAlert"]{border-radius:var(--r-sm)}
button[data-baseweb="tab"]{font-weight:600;color:var(--muted)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--navy)}
/* grid & wadah (wadah .aq-cq menjadi acuan container query agar responsif terhadap lebar konten, bukan layar) */
.aq-cq{container-type:inline-size;width:100%}
.aq-grid{display:grid;gap:var(--sp-5)}
.aq-grid.g4{grid-template-columns:repeat(4,minmax(0,1fr))}
.aq-grid.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
.aq-grid.g2{grid-template-columns:repeat(2,minmax(0,1fr))}
.aq-grid.g75{grid-template-columns:minmax(0,7fr) minmax(0,5fr)}
.aq-grid.g57{grid-template-columns:minmax(0,5fr) minmax(0,7fr)}
@container (max-width:860px){.aq-grid.g75,.aq-grid.g57,.aq-grid.g2:not(.s){grid-template-columns:minmax(0,1fr)}}
@container (max-width:639px){.aq-grid.g2.s{grid-template-columns:minmax(0,1fr)}}
@container (max-width:959px){.aq-grid.g4.w{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (max-width:719px){.aq-grid.g4{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (max-width:639px){.aq-grid.g3{grid-template-columns:minmax(0,1fr)}}
@container (max-width:479px){.aq-grid.g4{grid-template-columns:minmax(0,1fr)}}
.aq-stack{display:flex;flex-direction:column;gap:var(--sp-5);padding-top:var(--sp-2)}
.aq-grp{display:flex;flex-direction:column;gap:var(--sp-4)}
.aq-seksi{display:flex;flex-direction:column;gap:var(--sp-4);margin-top:var(--sp-2)}
.aq-seksi-b{display:flex;flex-direction:column;gap:var(--sp-5)}
.aq-sec{font-size:.72rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);line-height:1.2}
/* header halaman */
.aq-head{display:flex;align-items:flex-end;justify-content:space-between;gap:var(--sp-4);flex-wrap:wrap;padding-bottom:var(--sp-2)}
.aq-eyebrow{font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin-bottom:var(--sp-1)}
.aq-h1{font-size:1.65rem;font-weight:700;letter-spacing:-.02em;color:var(--navy);line-height:1.2;margin-bottom:var(--sp-2)}
.aq-sub{font-size:.92rem;color:var(--muted);max-width:62ch;line-height:1.5}
.aq-chips{display:flex;gap:var(--sp-2);flex-wrap:wrap}
.aq-chip{font-size:.72rem;font-weight:600;color:var(--muted);background:#FFFFFF;border:1px solid var(--line);border-radius:999px;padding:var(--sp-1) var(--sp-3);white-space:nowrap}
.aq-chip.ok{color:var(--baik-ink);background:var(--baik-soft);border-color:transparent}
.aq-chip.dot::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--baik);margin-right:6px;vertical-align:1px}
/* container (card besar) dan tile (kartu kecil/bersarang): padding baku */
.aq-card{display:flex;flex-direction:column;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:var(--pad-card);box-shadow:var(--shadow);min-width:0;container-type:inline-size}
.aq-card-h{display:flex;justify-content:space-between;align-items:center;gap:var(--sp-3);margin-bottom:var(--sp-5);min-height:24px}
.aq-card-t{font-size:.95rem;font-weight:650;color:var(--navy);line-height:1.3}
.aq-card-tag{font-size:.7rem;font-weight:600;color:var(--faint);text-align:right}
.aq-card-b{flex:1;display:flex;flex-direction:column;justify-content:space-between;gap:var(--sp-5);min-width:0}
.aq-kpi,.aq-meth,.aq-ba-c,.aq-hero,.aq-step,.aq-ck{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:var(--pad-tile);box-shadow:var(--shadow);min-width:0}
.aq-kpi,.aq-meth,.aq-ba-c,.aq-hero{overflow:hidden}
.aq-kpi.acc::before,.aq-meth::before,.aq-ba-c::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:var(--c,var(--accent))}
.aq-hero::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--c)}
.aq-lab{font-size:.7rem;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--faint);line-height:1.2}
/* KPI */
.aq-kpi{display:flex;flex-direction:column;gap:var(--sp-2)}
.aq-kpi-v{font-size:1.75rem;font-weight:700;letter-spacing:-.02em;color:var(--navy);margin-top:var(--sp-1);font-variant-numeric:tabular-nums;line-height:1.15}
.aq-kpi-k{font-size:.76rem;color:var(--muted);line-height:1.4}
.aq-baik{--c:var(--baik);--ci:var(--baik-ink);--s:var(--baik-soft)}
.aq-sedang{--c:var(--sedang);--ci:var(--sedang-ink);--s:var(--sedang-soft)}
.aq-tsehat{--c:var(--tsehat);--ci:var(--tsehat-ink);--s:var(--tsehat-soft)}
.aq-pill{display:inline-flex;align-items:center;gap:6px;font-size:.74rem;font-weight:700;letter-spacing:.04em;color:var(--ci);background:var(--s);border-radius:999px;padding:var(--sp-1) var(--sp-3);line-height:1.3}
.aq-pill::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--c)}
/* skala kategori */
.aq-scale{position:relative;padding-top:0}
.aq-scale.mk{padding-top:28px}
.aq-scale-bar{display:flex;height:40px;border-radius:var(--r-sm);overflow:hidden;gap:3px}
.aq-seg{display:flex;align-items:center;justify-content:center;font-size:.7rem;font-weight:700;letter-spacing:.05em;color:#FFFFFF;background:var(--c)}
.aq-ticks{position:relative;height:16px;margin-top:var(--sp-3)}
.aq-ticks span{position:absolute;transform:translateX(-50%);font-size:.7rem;color:var(--faint);font-variant-numeric:tabular-nums;line-height:1}
.aq-ticks span:first-child{transform:none}
.aq-ticks span:last-child{transform:translateX(-100%)}
.aq-marker{position:absolute;top:0;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;gap:2px;font-size:.72rem;font-weight:700;color:var(--navy);line-height:1.2}
.aq-marker.r{transform:translateX(calc(-100% + 6px));align-items:flex-end}.aq-marker.l{transform:translateX(-6px);align-items:flex-start}
.aq-marker::after{content:"";border-left:6px solid transparent;border-right:6px solid transparent;border-top:7px solid var(--navy)}
.aq-legend{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:var(--sp-4)}
.aq-leg{display:flex;flex-direction:column;gap:var(--sp-2);border:1px solid var(--line);border-radius:var(--r-sm);padding:var(--sp-4)}
.aq-leg b{display:flex;align-items:center;gap:6px;font-size:.76rem;color:var(--ci);letter-spacing:.03em;line-height:1.2}
.aq-leg b::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--c);flex:none}
.aq-leg span{font-size:.84rem;font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.2}
/* bar */
.aq-rows{display:flex;flex-direction:column;gap:var(--sp-4)}
.aq-row{display:grid;grid-template-columns:120px minmax(0,1fr) 56px;gap:var(--sp-3);align-items:center}
.aq-row .l{font-size:.82rem;font-weight:600;color:var(--ink);display:flex;align-items:center;gap:var(--sp-2);line-height:1.2;white-space:nowrap}
.aq-row .l i{width:8px;height:8px;border-radius:50%;background:var(--c,var(--accent));flex:none}
.aq-track{height:10px;background:#EEF1F5;border-radius:999px;overflow:hidden;position:relative}
.aq-fill{height:100%;border-radius:999px;background:var(--c,var(--accent))}
.aq-row .v{font-size:.82rem;font-weight:600;text-align:right;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.2}
.aq-row.dim .l,.aq-row.dim .v{color:var(--faint);font-weight:500}
.aq-row.dim .aq-fill{opacity:.45}
/* hasil prediksi */
.aq-hero-top{display:flex;justify-content:space-between;align-items:flex-end;gap:var(--sp-4);margin-bottom:var(--sp-5);flex-wrap:wrap}
.aq-hero-name{font-size:1.9rem;font-weight:700;letter-spacing:-.02em;color:var(--ci);line-height:1.1;margin-top:var(--sp-1)}
.aq-hero-p{text-align:right}
.aq-hero-pv{font-size:1.9rem;font-weight:700;letter-spacing:-.02em;color:var(--navy);line-height:1.1;font-variant-numeric:tabular-nums;margin-bottom:var(--sp-1)}
/* tabel */
.aq-table{width:100%;border-collapse:collapse;border:0;margin:0;font-size:.84rem}
.aq-table th,.aq-table td{border-top:0;border-left:0;border-right:0;background:transparent}
.aq-tw{overflow-x:auto;width:100%}
.aq-table th{text-align:left;font-size:.68rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--faint);padding:var(--sp-3) var(--sp-2);border-bottom:1px solid var(--line);line-height:1.3}
.aq-table td{padding:var(--sp-4) var(--sp-2);border-bottom:1px solid var(--line2);color:var(--ink);font-variant-numeric:tabular-nums;vertical-align:middle;line-height:1.3}
.aq-table th.nu{text-transform:none;letter-spacing:.02em}
.aq-table th:first-child,.aq-table td:first-child{padding-left:0}
.aq-table th:last-child,.aq-table td:last-child{padding-right:0}
.aq-table tr:last-child td{border-bottom:none}
.aq-table .r{text-align:right}.aq-table .c{text-align:center}
.aq-table td.m{color:var(--muted)}.aq-table td.nw{white-space:nowrap}
.aq-gauge{position:relative;height:6px;background:#E9EDF2;border-radius:999px;min-width:72px}
@container (max-width:560px){.aq-table .hs{display:none}}
.aq-gauge i{position:absolute;top:50%;width:12px;height:12px;border-radius:50%;background:var(--accent);border:2px solid #FFFFFF;box-shadow:0 0 0 1px var(--accent);transform:translate(-50%,-50%)}
.aq-gauge.out i{background:var(--tsehat);box-shadow:0 0 0 1px var(--tsehat)}
.aq-st{display:inline-block;font-size:.72rem;font-weight:600;border-radius:999px;padding:2px var(--sp-3);color:var(--baik-ink);background:var(--baik-soft);white-space:nowrap;line-height:1.5}
.aq-st.out{color:var(--tsehat-ink);background:var(--tsehat-soft)}
/* alur kerja */
.aq-flow{display:grid;gap:var(--sp-5)}
.aq-step{display:flex;flex-direction:column;gap:var(--sp-3);box-shadow:none;background:#FAFBFC;padding:var(--sp-5) 20px}
.aq-step .t{display:flex;flex-direction:column;gap:var(--sp-2)}
.aq-step .n{width:24px;height:24px;border-radius:50%;background:var(--navy);color:#FFFFFF;font-size:.72rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex:none}
.aq-step b{font-size:.86rem;color:var(--navy);line-height:1.3}
.aq-step span{font-size:.78rem;color:var(--muted);line-height:1.45}
.aq-step:not(:last-child)::after{content:"";position:absolute;right:-22px;top:50%;width:20px;height:20px;transform:translateY(-50%);background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%239AA7B5' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M9 6l6 6-6 6'/%3E%3C/svg%3E") center/contain no-repeat}
@container (max-width:919px){.aq-flow{grid-template-columns:minmax(0,1fr)!important;gap:var(--sp-4)}.aq-step{flex-direction:row;align-items:center;gap:var(--sp-4);padding:var(--sp-4) 20px}.aq-step .t{flex-direction:row;align-items:baseline;flex-wrap:wrap;gap:var(--sp-1) var(--sp-3)}.aq-step:not(:last-child)::after{right:auto;left:31px;top:100%;width:2px;height:var(--sp-4);transform:none;background:#CBD4DE}}
/* metode */
.aq-meth{display:flex;flex-direction:column;gap:var(--sp-2)}
.aq-meth b{font-size:.92rem;color:var(--navy);line-height:1.3}
.aq-meth .r{font-size:.7rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--accent);line-height:1.2}
.aq-meth span{font-size:.78rem;color:var(--muted);line-height:1.45}
/* sebelum-sesudah */
.aq-ba{display:grid;grid-template-columns:minmax(0,1fr) 32px minmax(0,1fr);gap:var(--sp-4);align-items:stretch}
.aq-ba-c{display:flex;flex-direction:column;gap:var(--sp-3)}
.aq-ba-c .pl{align-self:flex-start}
.aq-ba-v{font-size:1.7rem;font-weight:700;letter-spacing:-.02em;color:var(--navy);font-variant-numeric:tabular-nums;line-height:1.15}
.aq-ba-k{font-size:.76rem;color:var(--muted);line-height:1.4}
.aq-ba-a{display:flex;align-items:center;justify-content:center;color:var(--faint)}
@container (max-width:559px){.aq-ba{grid-template-columns:minmax(0,1fr)}.aq-ba-a{transform:rotate(90deg);height:24px}}
/* perbandingan */
.aq-cmp{display:grid;grid-template-columns:72px 52px minmax(0,1fr) 78px 78px;gap:var(--sp-3);align-items:center;padding:var(--sp-3) var(--sp-4);border-radius:var(--r-sm)}
.aq-cmp.hd{font-size:.68rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--faint);padding-top:0}
.aq-cmp.ch{background:var(--accent-soft)}
.aq-cmp .p{font-size:.84rem;font-weight:600}
.aq-cmp .a,.aq-cmp .b{font-size:.84rem;font-variant-numeric:tabular-nums;text-align:right}
.aq-cmp .a{color:var(--muted)}
.aq-bars{display:flex;flex-direction:column;gap:4px}
.aq-bars .t{height:7px;border-radius:999px;background:#EEF1F5;overflow:hidden}
.aq-bars .t i{display:block;height:100%;border-radius:999px}
.aq-bars .t.o i{background:#9AA7B5}.aq-bars .t.n i{background:var(--accent)}
.aq-dl{display:inline-block;font-size:.76rem;font-weight:700;text-align:center;border-radius:999px;padding:2px var(--sp-3);font-variant-numeric:tabular-nums;line-height:1.5}
.aq-dl.dn{color:var(--baik-ink);background:var(--baik-soft)}.aq-dl.up{color:var(--tsehat-ink);background:var(--tsehat-soft)}.aq-dl.z{color:var(--faint)}
.aq-cmpw{display:flex;flex-direction:column;gap:var(--sp-2)}
.aq-scw{display:flex;flex-direction:column;gap:var(--sp-3)}
.aq-key{display:flex;gap:var(--sp-4);font-size:.74rem;color:var(--muted);line-height:1.2}
.aq-key i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
/* status */
.aq-ck{display:flex;gap:var(--sp-4);align-items:flex-start;box-shadow:none}
.aq-ck .ic{flex:none;width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:var(--baik-soft);color:var(--baik-ink)}
.aq-ck.warn .ic{background:var(--sedang-soft);color:var(--sedang-ink)}.aq-ck.fail .ic{background:var(--tsehat-soft);color:var(--tsehat-ink)}
.aq-ck b{display:block;font-size:.82rem;color:var(--navy);line-height:1.3;margin-bottom:2px}.aq-ck span{font-size:.76rem;color:var(--muted);line-height:1.4}
/* shap */
.aq-dvs{display:flex;flex-direction:column;gap:var(--sp-4)}
.aq-dv{display:grid;grid-template-columns:56px minmax(0,1fr) 72px;gap:var(--sp-3);align-items:center}
.aq-dv .l{font-size:.82rem;font-weight:600;line-height:1.2}.aq-dv .v{font-size:.8rem;text-align:right;font-variant-numeric:tabular-nums;font-weight:600;line-height:1.2}
.aq-dt{position:relative;height:16px}
.aq-dt .zl{position:absolute;top:-3px;bottom:-3px;width:1px;background:#C7D0DA}
.aq-dt i{position:absolute;top:2px;height:12px;border-radius:4px}
.aq-dt i.p{background:var(--tsehat);opacity:.88}.aq-dt i.n{background:var(--accent);opacity:.9}
.aq-ax{display:flex;justify-content:space-between;white-space:nowrap;font-size:.68rem;color:var(--faint);padding:0 72px 0 56px;line-height:1.2}
.aq-sc{position:relative;height:10px;border-radius:999px;background:linear-gradient(90deg,var(--baik) 0%,var(--sedang) 50%,var(--tsehat) 100%);opacity:.85;margin-top:32px}
.aq-sc .mk{position:absolute;top:-20px;transform:translateX(-50%);white-space:nowrap;font-size:.72rem;font-weight:700;color:var(--navy);display:flex;flex-direction:column;align-items:center;gap:1px;line-height:1.2}
.aq-sc .mk.r{transform:translateX(calc(-100% + 5px));align-items:flex-end}.aq-sc .mk.l{transform:translateX(-5px);align-items:flex-start}
.aq-sc .mk::after{content:"";border-left:5px solid transparent;border-right:5px solid transparent;border-top:6px solid var(--navy)}
.aq-sct{display:flex;justify-content:space-between;font-size:.7rem;color:var(--faint);line-height:1.2}
/* catatan, kosong, kv */
.aq-note{background:#FFFFFF;border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:var(--r-sm);padding:var(--sp-4) var(--sp-5);font-size:.8rem;color:var(--muted);line-height:1.5}
.aq-note.warn{border-left-color:var(--sedang)}.aq-note.fail{border-left-color:var(--tsehat)}
.aq-empty{display:flex;flex-direction:column;align-items:center;gap:var(--sp-3);border:1.5px dashed #CBD4DE;border-radius:var(--r);padding:var(--sp-8) var(--sp-5);text-align:center;background:rgba(255,255,255,.6)}
.aq-empty b{color:var(--navy);font-size:.98rem;line-height:1.3}.aq-empty span{font-size:.84rem;color:var(--muted);line-height:1.45}
.aq-kv{display:grid;gap:var(--sp-4) var(--sp-5)}
.aq-kv.n3{grid-template-columns:repeat(3,minmax(0,1fr))}.aq-kv.n4{grid-template-columns:repeat(4,minmax(0,1fr))}.aq-kv.n5{grid-template-columns:repeat(5,minmax(0,1fr))}.aq-kv.n6{grid-template-columns:repeat(6,minmax(0,1fr))}
@container (max-width:900px){.aq-kv.n5,.aq-kv.n6{grid-template-columns:repeat(3,minmax(0,1fr))}}
@container (max-width:560px){.aq-kv.n3,.aq-kv.n4,.aq-kv.n5,.aq-kv.n6{grid-template-columns:repeat(2,minmax(0,1fr))}}
.aq-kv div{border-left:2px solid var(--line);padding-left:var(--sp-3);display:flex;flex-direction:column;gap:2px}
.aq-kv b{font-size:1.02rem;color:var(--navy);font-variant-numeric:tabular-nums;line-height:1.25}.aq-kv span{font-size:.74rem;color:var(--muted);line-height:1.35}
.aq-feat{display:flex;gap:var(--sp-2);flex-wrap:wrap}
.aq-feat span{font-size:.74rem;font-weight:600;color:var(--navy);background:var(--accent-soft);border-radius:8px;padding:var(--sp-1) var(--sp-2);font-variant-numeric:tabular-nums}
.aq-feat span em{font-style:normal;color:var(--accent);margin-left:6px}
</style>
""")


def _prefiks(css: str) -> str:
    """Menaikkan specificity: setiap selektor diawali `.stApp ` agar tidak ditimpa gaya bawaan Streamlit (mis. untuk table)."""
    isi = css[css.index("<style>") + 7:css.rindex("</style>")]
    impor = ""
    while True:
        m = re.match(r"\s*@import\s+url\([^)]*\)\s*;", isi)
        if not m:
            break
        impor += m.group(0); isi = isi[m.end():]
    lewati = (":root", ".stApp", "@", "html", "body", "#MainMenu", "footer")
    out, buf, i = [], "", 0
    while i < len(isi):
        ch = isi[i]
        if ch == "{":
            sel = buf.strip()
            if sel.startswith("@"):
                out.append(sel + "{"); buf = ""
            else:
                j = isi.index("}", i)
                daftar = [x.strip() for x in sel.split(",")]
                daftar = [x if x.startswith(lewati) else ".stApp " + x for x in daftar]
                out.append(",".join(daftar) + isi[i:j + 1]); buf = ""; i = j
        elif ch == "}":
            out.append("}"); buf = ""
        else:
            buf += ch
        i += 1
    return "<style>" + impor + "".join(out) + "</style>"


CSS = _prefiks(_CSS_MENTAH)

IKON_CEK = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>'
IKON_AWAS = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M12 7v6M12 17.2v.1"/></svg>'
IKON_PANAH = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>'
IKON_KOSONG = '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#9AA7B5" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 18V9M10 18V5M16 18v-7M21 18H3"/></svg>'


def _id(x, d=0):
    return f"{float(x):.{d}f}".replace(".", ",")


def _sisi(frac):
    """Penanda di dekat ujung skala dijepit agar labelnya tidak keluar dari card."""
    return "r" if frac > 0.88 else ("l" if frac < 0.12 else "")


def pct(p, d=1):
    return f"{100 * float(p):.{d}f}%".replace(".", ",")


# ---------- header & bagian ----------
def header(eyebrow, judul, sub="", chips=()):
    ch = "".join(chips)
    return mini(f'<div class="aq-head"><div><div class="aq-eyebrow">{esc(eyebrow)}</div><div class="aq-h1">{esc(judul)}</div>'
                f'<div class="aq-sub">{esc(sub)}</div></div><div class="aq-chips">{ch}</div></div>')


def chip(teks, tone=""):
    return f'<span class="aq-chip {tone}">{esc(teks)}</span>'


def bagian(teks):
    """Label seksi mandiri (dipakai di dalam kolom)."""
    return f'<div class="aq-sec">{esc(teks)}</div>'


def seksi(judul, *isi):
    """Label seksi + isinya dalam satu blok: jarak label-ke-isi dan antar-isi sama (16px)."""
    return mini(f'<div class="aq-seksi"><div class="aq-sec">{esc(judul)}</div><div class="aq-seksi-b">{"".join(isi)}</div></div>')


def tumpukan(*isi):
    """Isi satu tab/seksi sebagai satu blok: jarak antar-card 24px dikendalikan di sini, bukan oleh Streamlit."""
    return mini(f'<div class="aq-stack">{"".join(isi)}</div>')


def kelompok(*isi):
    """Card beserta kotak keterangannya: jarak 16px, terpisah jelas dari kelompok lain."""
    return mini(f'<div class="aq-grp">{"".join(isi)}</div>')


def kartu(judul, isi, tag=""):
    t = f'<span class="aq-card-tag">{esc(tag)}</span>' if tag else ""
    return mini(f'<div class="aq-card"><div class="aq-card-h"><span class="aq-card-t">{esc(judul)}</span>{t}</div><div class="aq-card-b">{isi}</div></div>')


def grid(*items, cls="g4"):
    return f'<div class="aq-cq"><div class="aq-grid {cls}">{"".join(items)}</div></div>'


def kpi(label, nilai, ket="", aksen=False):
    return mini(f'<div class="aq-kpi {"acc" if aksen else ""}"><div class="aq-lab">{esc(label)}</div><div class="aq-kpi-v">{esc(nilai)}</div><div class="aq-kpi-k">{esc(ket)}</div></div>')


def lencana(nama):
    return f'<span class="aq-pill aq-{KEY[nama]}">{esc(nama)}</span>'


def catatan(teks, tone=""):
    return f'<div class="aq-note {tone}"><div>{teks}</div></div>'


def kosong(judul, ket):
    return mini(f'<div class="aq-empty">{IKON_KOSONG}<b>{esc(judul)}</b><span>{esc(ket)}</span></div>')


def tabel(header_, baris, rata=None):
    rata = rata or ["" for _ in header_]
    th = "".join(f'<th class="{a}">{esc(h)}</th>' for h, a in zip(header_, rata))
    tr = "".join("<tr>" + "".join(f'<td class="{a}">{c if str(c).startswith("<") else esc(c)}</td>' for c, a in zip(r, rata)) + "</tr>" for r in baris)
    return f'<div class="aq-tw"><table class="aq-table"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def kv(pasangan):
    n = min(max(len(pasangan), 3), 6)
    return f'<div class="aq-kv n{n}">' + "".join(f'<div><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in pasangan) + "</div>"


# ---------- kategori ----------
def skala_kategori(b1, b2, maks=200, marker=None):
    w = [b1 / maks * 100, (b2 - b1) / maks * 100, (maks - b2) / maks * 100]
    segs = "".join(f'<div class="aq-seg aq-{k}" style="width:{x:.2f}%">{n}</div>' for k, n, x in zip(("baik", "sedang", "tsehat"), ("BAIK", "SEDANG", "TIDAK SEHAT"), w))
    ticks = "".join(f'<span style="left:{v / maks * 100:.2f}%">{v}</span>' for v in (0, b1, b2, maks))
    mk = f'<div class="aq-marker {_sisi(marker / maks)}" style="left:{min(max(marker, 0), maks) / maks * 100:.2f}%">{esc(int(marker))}</div>' if marker is not None else ""
    return mini(f'<div class="aq-scale {"mk" if marker is not None else ""}">{mk}<div class="aq-scale-bar">{segs}</div><div class="aq-ticks">{ticks}</div></div>')


def legenda_kategori(b1, b2, maks=200):
    it = [("baik", "BAIK", f"≤ {b1}"), ("sedang", "SEDANG", f"{b1 + 1}–{b2}"), ("tsehat", "TIDAK SEHAT", f"{b2 + 1}–{maks}")]
    return '<div class="aq-legend">' + "".join(f'<div class="aq-leg aq-{k}"><b>{n}</b><span>{t}</span></div>' for k, n, t in it) + "</div>"


def bar_probabilitas(proba, nama_kelas, utama):
    r = ""
    for j, n in enumerate(nama_kelas):
        r += (f'<div class="aq-row aq-{KEY[n]} {"" if j == utama else "dim"}"><div class="l"><i></i>{esc(n)}</div>'
              f'<div class="aq-track"><div class="aq-fill" style="width:{max(float(proba[j]) * 100, 0.4):.2f}%"></div></div><div class="v">{pct(proba[j])}</div></div>')
    return f'<div class="aq-rows">{r}</div>'


def hasil_utama(nama, proba, nama_kelas, kelas):
    return mini(f'<div class="aq-hero aq-{KEY[nama]}"><div class="aq-hero-top"><div><div class="aq-lab">Kategori hasil prediksi</div>'
                f'<div class="aq-hero-name">{esc(nama)}</div></div><div class="aq-hero-p"><div class="aq-hero-pv">{pct(proba[kelas])}</div>'
                f'<div class="aq-lab">probabilitas</div></div></div>{bar_probabilitas(proba, nama_kelas, kelas)}</div>')


def rentang_input(nama, raw, xmin, xmax):
    baris = []
    for j, n in enumerate(nama):
        lo, hi, v = float(xmin[j]), float(xmax[j]), float(raw[j])
        out = v < lo or v > hi
        pos = 0 if hi == lo else min(max((v - lo) / (hi - lo), 0), 1) * 100
        baris.append([f"<b>{esc(n)}</b>", f"<b>{int(v)}</b>", f'<div class="aq-gauge {"out" if out else ""}"><i style="left:{pos:.1f}%"></i></div>',
                      f"{lo:.0f}–{hi:.0f}", f'<span class="aq-st {"out" if out else ""}">{"Di luar rentang" if out else "Dalam rentang"}</span>'])
    return tabel(["Parameter", "Nilai", "Posisi pada rentang data latih", "Rentang", "Status"], baris, ["", "r", "", "m hs", ""])


# ---------- dashboard ----------
def alur(langkah):
    st_ = "".join(f'<div class="aq-step"><div class="n">{i}</div><div class="t"><b>{esc(j)}</b><span>{esc(k)}</span></div></div>' for i, (j, k) in enumerate(langkah, 1))
    return f'<div class="aq-flow" style="grid-template-columns:repeat({len(langkah)},minmax(0,1fr))">{st_}</div>'


def metode(item):
    return grid(*[f'<div class="aq-meth"><b>{esc(n)}</b><div class="r">{esc(p)}</div><span>{esc(d)}</span></div>' for n, p, d in item], cls="g4")


def bar_horizontal(item, fmt=lambda v: _id(v, 1) + "%", maks=None):
    maks = maks or max(v for _, v in item) or 1
    return '<div class="aq-rows">' + "".join(f'<div class="aq-row"><div class="l">{esc(n)}</div><div class="aq-track"><div class="aq-fill" style="width:{max(v / maks * 100, 0.6):.2f}%"></div></div><div class="v">{fmt(v)}</div></div>' for n, v in item) + "</div>"


# ---------- counterfactual ----------
def sebelum_sesudah(nama_a, p_a, ket_a, nama_b, p_b, ket_b):
    def k(lbl, nm, p, ket):
        return (f'<div class="aq-ba-c aq-{KEY[nm]}"><div class="aq-lab">{esc(lbl)}</div><div class="pl">{lencana(nm)}</div>'
                f'<div class="aq-ba-v">{esc(p)}</div><div class="aq-ba-k">{esc(ket)}</div></div>')
    return mini(f'<div class="aq-cq"><div class="aq-ba">{k("Kondisi awal", nama_a, p_a, ket_a)}<div class="aq-ba-a">{IKON_PANAH}</div>{k("Alternatif counterfactual", nama_b, p_b, ket_b)}</div></div>')


def perbandingan(nama, awal, cf, maks=None):
    maks = maks or max(max(awal), max(cf), 1)
    out = ['<div class="aq-key"><span><i style="background:#9AA7B5"></i>Kondisi awal</span><span><i style="background:var(--accent)"></i>Counterfactual</span></div>',
           '<div class="aq-cmpw"><div class="aq-cmp hd"><div>Parameter</div><div style="text-align:right">Awal</div><div></div><div style="text-align:right">Alternatif</div><div style="text-align:center">Perubahan</div></div>']
    for n, a, b in zip(nama, awal, cf):
        d = float(b) - float(a); ubah = abs(d) >= 1
        dl = f'<span class="aq-dl {"dn" if d < 0 else "up"}">{f"{d:+.0f}".replace("-", "−")}</span>' if ubah else '<span class="aq-dl z">—</span>'
        out.append(f'<div class="aq-cmp {"ch" if ubah else ""}"><div class="p">{esc(n)}</div><div class="a">{int(a)}</div>'
                   f'<div class="aq-bars"><div class="t o"><i style="width:{float(a) / maks * 100:.1f}%"></i></div><div class="t n"><i style="width:{float(b) / maks * 100:.1f}%"></i></div></div>'
                   f'<div class="b"><b>{int(b)}</b></div><div style="text-align:center">{dl}</div></div>')
    return "".join(out) + "</div>"


def cek_status(item):
    """item: [(judul, ket, nada)] nada: ok|warn|fail"""
    return grid(*[f'<div class="aq-ck {n}"><div class="ic">{IKON_CEK if n == "ok" else IKON_AWAS}</div><div><b>{esc(j)}</b><span>{esc(k)}</span></div></div>' for j, k, n in item], cls="g4 w")


# ---------- shap ----------
def shap_diverging(item, rentang=None):
    """item: [(nama, nilai)]. rentang=(lo, hi) agar beberapa panel memakai skala yang sama; sumbu nol diletakkan proporsional."""
    lo, hi = rentang or (min(0.0, min(v for _, v in item)), max(0.0, max(v for _, v in item)))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    span = hi - lo; z = -lo / span * 100
    out = []
    for n, v in item:
        w = abs(v) / span * 100
        pos = f"left:{z:.2f}%" if v >= 0 else f"left:{z - w:.2f}%"
        out.append(f'<div class="aq-dv"><div class="l">{esc(n)}</div><div class="aq-dt"><b class="zl" style="left:{z:.2f}%"></b><i class="{"p" if v >= 0 else "n"}" style="{pos};width:{w:.2f}%"></i></div>'
                   f'<div class="v">{f"{v:+.4f}".replace(".", ",").replace("-", "−")}</div></div>')
    return '<div class="aq-dvs">' + "".join(out) + '<div class="aq-ax"><span>← menurunkan</span><span>menaikkan →</span></div></div>'


def skala_skor(s, maks=2.0):
    return mini(f'<div class="aq-scw"><div class="aq-sc"><div class="mk {_sisi(s / maks)}" style="left:{min(max(s, 0), maks) / maks * 100:.1f}%">S = {_id(s, 3)}</div></div>'
                f'<div class="aq-sct"><span>0 · BAIK</span><span>1 · SEDANG</span><span>2 · TIDAK SEHAT</span></div></div>')
