"""Format angka (koma desimal Indonesia) dan warna kategori. Grafik kini dibuat sebagai komponen HTML di utils/komponen.py."""

WARNA_KELAS = {"BAIK": "#2E9E6B", "SEDANG": "#D4961A", "TIDAK SEHAT": "#C2524B"}
AKSEN = "#0E7C86"


def fmt_persen(p, desimal=1):
    """0.9731 -> '97,3%'"""
    return f"{100 * float(p):.{desimal}f}%".replace(".", ",")


def fmt_angka(x, desimal=3):
    return f"{float(x):.{desimal}f}".replace(".", ",")
