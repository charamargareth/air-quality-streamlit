"""Pemeriksa tata letak otomatis (khusus sandbox): mengukur elemen di Chromium pada beberapa lebar layar.
Memeriksa: kesamaan ukuran dan jarak kartu dalam grid, jarak vertikal antar-blok, padding/radius baku, overflow dan teks terpotong,
titik tengah vertikal panah alur kerja. Membutuhkan halaman HTML hasil `python tools/uji_ui_stub.py --foto`.
Jalankan:  python tools/periksa_layout.py [lebar1 lebar2 ...]     (bawaan: 1440 1280 1024)
"""
import glob, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

JS = r"""
() => {
  const issues = [], R = e => e.getBoundingClientRect(), nm = e => (e.className ? '.' + String(e.className).split(' ')[0] : e.tagName.toLowerCase()) + '[' + (e.textContent || '').trim().slice(0, 22).replace(/\s+/g, ' ') + ']';
  const rng = a => Math.max(...a) - Math.min(...a);
  document.querySelectorAll('.aq-grid, .aq-flow').forEach(g => {
    const kids = [...g.children]; if (kids.length < 2) return;
    const rows = {}; kids.forEach(c => { const r = R(c); (rows[Math.round(r.top)] ||= []).push(r); });
    const uniform = /\b(g4|g3|g2)\b/.test(g.className) || g.classList.contains('aq-flow');
    Object.values(rows).forEach(rs => {
      rs.sort((a, b) => a.left - b.left);
      if (rng(rs.map(r => r.height)) > 1.01) issues.push(['tinggi kartu tidak sama', nm(g), rs.map(r => r.height.toFixed(1)).join('/')]);
      if (uniform && rng(rs.map(r => r.width)) > 1.01) issues.push(['lebar kartu tidak sama', nm(g), rs.map(r => r.width.toFixed(1)).join('/')]);
      const gaps = []; for (let i = 1; i < rs.length; i++) gaps.push(rs[i].left - rs[i - 1].right);
      if (gaps.length > 1 && rng(gaps) > 1.01) issues.push(['jarak horizontal tidak sama', nm(g), gaps.map(x => x.toFixed(1)).join('/')]);
    });
    const tops = Object.keys(rows).map(Number).sort((a, b) => a - b);
    if (tops.length > 1) { const vg = []; for (let i = 1; i < tops.length; i++) vg.push(tops[i] - Math.max(...rows[tops[i - 1]].map(r => r.bottom))); if (rng(vg) > 1.01) issues.push(['jarak vertikal antar-baris grid tidak sama', nm(g), vg.map(x => x.toFixed(1)).join('/')]); }
  });
  // jarak vertikal: antar-section >= 32, antar-card dalam kolom/seksi 24, label->isi 16, dalam-card >= 24
  const gapset = {};
  const aturan = {'bc': g => g >= 31.9, 'col': g => g >= 23.9, 'aq-seksi': g => Math.abs(g - 16) < 1.01, 'aq-seksi-b': g => Math.abs(g - 24) < 1.01, 'aq-card-b': g => g >= 23.9, 'aq-stack': g => Math.abs(g - 24) < 1.01, 'aq-grp': g => g >= 15.9 && g <= 20.1};
  document.querySelectorAll('.bc, .bc .col, .aq-seksi, .aq-seksi-b, .aq-card-b, .aq-stack, .aq-grp').forEach(box => {
    const k = [...box.children].filter(c => R(c).height > 0); if (k.length < 2) return;
    const cs = getComputedStyle(box); if (cs.display !== 'flex' || cs.flexDirection !== 'column') return;
    const key = ['aq-card-b', 'aq-seksi-b', 'aq-seksi', 'aq-stack', 'aq-grp', 'col'].find(c => box.classList.contains(c)) || 'bc';
    for (let i = 1; i < k.length; i++) { const g = Math.round((R(k[i]).top - R(k[i - 1]).bottom) * 10) / 10; (gapset[key] ||= new Set()).add(g);
      if (!aturan[key](g)) issues.push(['jarak vertikal terlalu sempit/tidak baku (' + key + ')', nm(k[i - 1]) + ' -> ' + nm(k[i]), g + 'px']); }
  });
  // tab -> konten pertama = 24px; tidak ada komponen yang menempel; tabel tanpa garis vertikal/bingkai luar; huruf Yunani tidak di-uppercase
  document.querySelectorAll('.tabs').forEach(t => { const bar = t.querySelector('.tabsbar'), st = t.querySelector('.aq-stack'); if (bar && st) { const d = R(st.firstElementChild).top - R(bar).bottom; if (Math.abs(d - 24) > 1.01) issues.push(['jarak tab ke konten pertama bukan 24px', '.tabs', d.toFixed(1) + 'px']); } });
  const komp = [...document.querySelectorAll('.bc .aq-card, .bc .aq-note, .bc .aq-empty, .bc .aq-hero, .bc .aq-kpi, .bc .aq-ba-c, .bc .aq-meth')].filter(e => !e.parentElement.closest('.aq-card, .aq-note, .aq-hero, .aq-kpi, .aq-ba-c, .aq-meth, .aq-empty'));
  for (let a = 0; a < komp.length; a++) for (let b = a + 1; b < komp.length; b++) { const ra = R(komp[a]), rb = R(komp[b]);
    const ox = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left), oy = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
    if (ox > 0.3 * Math.min(ra.width, rb.width)) { const dv = Math.max(rb.top - ra.bottom, ra.top - rb.bottom); if (dv > -0.5 && dv < 12) issues.push(['komponen menempel secara vertikal (< 12px)', nm(komp[a]) + ' / ' + nm(komp[b]), dv.toFixed(1) + 'px']); }
    if (oy > 0.3 * Math.min(ra.height, rb.height)) { const dh = Math.max(rb.left - ra.right, ra.left - rb.right); if (dh > -0.5 && dh < 12) issues.push(['komponen menempel secara horizontal (< 12px)', nm(komp[a]) + ' / ' + nm(komp[b]), dh.toFixed(1) + 'px']); } }
  document.querySelectorAll('.aq-table').forEach(t => { const c = getComputedStyle(t); if (parseFloat(c.borderTopWidth) || parseFloat(c.borderLeftWidth)) issues.push(['tabel punya bingkai luar', '.aq-table', c.borderTopWidth]);
    t.querySelectorAll('td,th').forEach(d => { const dc = getComputedStyle(d); if (parseFloat(dc.borderLeftWidth) || parseFloat(dc.borderRightWidth)) issues.push(['sel tabel punya garis vertikal', '.aq-table ' + d.tagName.toLowerCase(), dc.borderLeftWidth]); if (/β/i.test(d.textContent) && dc.textTransform === 'uppercase') issues.push(['huruf Yunani β di-uppercase menjadi Β', '.aq-table th', d.textContent]); }); });
  // padding baku + ruang isi terhadap tepi container
  const pads = {}, rad = {};
  document.querySelectorAll('.aq-card, .aq-kpi, .aq-step, .aq-meth, .aq-ck, .aq-ba-c, .aq-hero').forEach(e => {
    const c = getComputedStyle(e), k = nm(e).split('[')[0];
    const pt = parseFloat(c.paddingTop), pl = parseFloat(c.paddingLeft), pb = parseFloat(c.paddingBottom), pr = parseFloat(c.paddingRight);
    (pads[k] ||= new Set()).add(pt + '/' + pl + '/' + pb + '/' + pr); (rad[k] ||= new Set()).add(c.borderTopLeftRadius);
    if (pt < 16 || pl < 20 || pb < 16 || pr < 20) issues.push(['padding terlalu kecil', nm(e), pt + '/' + pl + '/' + pb + '/' + pr]);
    if (e.classList.contains('aq-card') && !(pt === 24 && pl === 24 && pb === 24 && pr === 24)) issues.push(['padding card bukan 24px', nm(e), pt + '/' + pl + '/' + pb + '/' + pr]);
    const er = R(e); let mn = 1e9, who = '';
    e.querySelectorAll('*').forEach(d => { const dc = getComputedStyle(d); if (dc.position === 'absolute' || dc.display === 'inline' || d.closest('.aq-tw') && d.tagName !== 'TABLE' && d.tagName !== 'DIV') return; const r = R(d); if (r.width === 0 || r.height === 0) return;
      const m = Math.min(r.left - er.left, er.right - r.right, r.top - er.top, er.bottom - r.bottom); if (m < mn) { mn = m; who = nm(d); } });
    if (mn < 15.9) issues.push(['isi terlalu dekat dengan tepi', nm(e), who + ' = ' + mn.toFixed(1) + 'px']);
  });
  // overflow / teks terpotong
  const dok = document.documentElement; if (dok.scrollWidth > innerWidth + 1) issues.push(['halaman meluap horizontal', 'html', dok.scrollWidth + ' > ' + innerWidth]);
  const wad = '.aq-card, .aq-kpi, .aq-step, .aq-meth, .aq-ck, .aq-ba-c, .aq-hero, .aq-note, .aq-leg';
  document.querySelectorAll(wad).forEach(w => { const wr = R(w); w.querySelectorAll('*').forEach(c => { const r = R(c); if (r.width === 0 || c.closest('.aq-tw')) return; if (r.right > wr.right + 1.01 || r.left < wr.left - 1.01) issues.push(['elemen keluar dari wadah', nm(w) + ' > ' + nm(c), (r.right - wr.right).toFixed(1) + 'px']); }); });
  document.querySelectorAll('.bc *').forEach(e => { const c = getComputedStyle(e); if (c.display === 'inline' || !e.textContent.trim() || c.overflowX === 'visible' || e.closest('.aq-tw')) return; if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0 && !/(table|tbody|thead|tr)/i.test(e.tagName)) issues.push(['teks/isi terpotong', nm(e), e.scrollWidth + ' > ' + e.clientWidth]); });
  // alur kerja: panah (susunan horizontal) harus di tengah vertikal; konektor (stepper vertikal) harus tepat di tengah nomor
  document.querySelectorAll('.aq-step:not(:last-child)').forEach(st => {
    const a = getComputedStyle(st, '::after'); if (a.display === 'none') return; const nx = st.nextElementSibling, r0 = R(st), r1 = R(nx);
    if (r1.top > r0.bottom - 1) { // vertikal
      const n = R(st.querySelector('.n')), cx = n.left + n.width / 2 - r0.left - parseFloat(getComputedStyle(st).borderLeftWidth);
      const lx = parseFloat(a.left) + parseFloat(a.width) / 2, gap = r1.top - r0.bottom;
      if (Math.abs(cx - lx) > 1) issues.push(['konektor stepper tidak di tengah nomor', '.aq-step', lx.toFixed(1) + ' vs ' + cx.toFixed(1)]);
      if (Math.abs(parseFloat(a.height) - gap) > 1) issues.push(['konektor stepper tidak menyambung ke langkah berikutnya', '.aq-step', parseFloat(a.height) + ' vs ' + gap.toFixed(1)]);
    } else { // horizontal
      const h = r0.height, ty = (new DOMMatrix(a.transform)).m42; const c = parseFloat(getComputedStyle(st).borderTopWidth) + parseFloat(a.top) + parseFloat(a.height) / 2 + ty;
      if (Math.abs(c - h / 2) > 1) issues.push(['panah tidak di tengah vertikal', '.aq-step', c.toFixed(1) + ' vs ' + (h / 2).toFixed(1)]);
      const gap = r1.left - r0.right, ax = parseFloat(a.right), aw = parseFloat(a.width); // pusat panah harus di tengah celah
      const pusat = -ax - aw / 2; if (Math.abs(pusat - gap / 2) > 1.5) issues.push(['panah tidak di tengah celah horizontal', '.aq-step', pusat.toFixed(1) + ' vs ' + (gap / 2).toFixed(1)]);
    }
  });
  const flow = document.querySelector('.aq-flow'); let arrow = null;
  if (flow) { const s = flow.querySelector('.aq-step'); const n = s.nextElementSibling; arrow = n ? (R(n).top > R(s).bottom - 1 ? 'stepper vertikal' : '5 kolom') : null; }
  return {issues, gapset: Object.fromEntries(Object.entries(gapset).map(([k, v]) => [k, [...v].sort((a, b) => a - b)])), pads: Object.fromEntries(Object.entries(pads).map(([k, v]) => [k, [...v]])), rad: Object.fromEntries(Object.entries(rad).map(([k, v]) => [k, [...v]])), arrow};
}
"""


def main():
    lebar = [int(x) for x in sys.argv[1:]] or [1440, 1280, 1210]
    berkas = sorted(glob.glob("/tmp/pratinjau/*.html")); total = 0
    out = Path("/tmp/pratinjau"); 
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w in lebar:
            pg = b.new_page(viewport={"width": w, "height": 800})
            print(f"\n===== lebar layar {w}px =====")
            for f in berkas:
                nama = Path(f).stem; pg.goto("file://" + f); pg.wait_for_timeout(150)
                r = pg.evaluate(JS); uniq = {tuple(i) for i in r["issues"]}; total += len(uniq)
                print(f"{'OK  ' if not uniq else 'MASALAH'} {nama:26s} {len(uniq)} temuan | jarak: {r['gapset']}" + (f" | alur: {r['arrow']}" if r['arrow'] else ""))
                for i in sorted(uniq): print("      -", " | ".join(i))
                if w in (1210, 1280) or nama in ("1_dashboard",):
                    pg.screenshot(path=str(out / f"{nama}@{w}.png"), full_page=True)
            pg.close()
        b.close()
    print(f"\nTOTAL TEMUAN: {total}"); sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
