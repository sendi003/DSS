"""
Preprocessing data mentah -> dataset akhir (format sama dengan Data_Kunjungan_Finish).

Dataset akhir memiliki kolom:
    Pasien | Tanggal_Waktu (datetime) | Hari | Kluster | Poli

Tahapan untuk data mentah:
    1. Filter hanya layanan Rawat Jalan
    2. Ubah teks waktu menjadi datetime
    3. Remapping kluster mentah -> kluster baku -> Poli
    4. Tambah kolom Hari (Bahasa Indonesia)
"""
import re

import pandas as pd

from .config import DAFTAR_POLI, PETA_HARI

KOLOM_AKHIR = ["Pasien", "Tanggal_Waktu", "Hari", "Kluster", "Poli"]

KLUSTER_BAKU = {
    "usia produktif": ("Usia Produktif", "Umum"),
    "lansia": ("Lansia", "Umum"),
    "layanan gigi & mulut": ("Layanan Gigi & Mulut", "Gigi"),
    "ibu hamil & nifas": ("Ibu Hamil & Nifas", "KIA"),
    "balita & anak pra-sekolah": ("Balita & Anak Pra-Sekolah", "Anak"),
    "anak usia sekolah & remaja": ("Anak usia Sekolah & Remaja", "Anak"),
}

_BULAN_ID = {
    "januari": "January", "februari": "February", "maret": "March", "mei": "May",
    "juni": "June", "juli": "July", "agustus": "August", "oktober": "October",
    "desember": "December", "agu": "Aug", "agt": "Aug", "okt": "Oct", "des": "Dec",
    "peb": "Feb", "mar": "Mar",
}


def _bersih(x) -> str:
    """Nilai kosong (None/NaN/'') -> string kosong."""
    t = "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()
    return "" if t.lower() in ("nan", "none", "<na>") else t


def norm(teks) -> str:
    return re.sub(r"\s+", " ", str(teks).strip().lower())


# --------------------------------------------------------------------------
# Membaca file
# --------------------------------------------------------------------------
def daftar_sheet(file) -> list:
    nama = getattr(file, "name", str(file)).lower()
    if nama.endswith(".csv"):
        return ["(csv)"]
    file.seek(0)
    return pd.ExcelFile(file).sheet_names


_KATA_HEADER = ("tanggal", "tgl", "waktu", "date", "poli", "ruang", "kluster", "cluster",
                "pasien", "layanan", "jenis")


def deteksi_header(mentah: pd.DataFrame) -> pd.DataFrame:
    """
    Laporan puskesmas sering punya baris kosong/judul di atas tabel.
    Fungsi ini mencari baris header otomatis, membuang baris di atasnya,
    baris/kolom kosong, dan baris header yang berulang.
    """
    mentah = mentah.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if mentah.empty:
        return mentah
    baris_header = None
    for i in range(min(len(mentah), 30)):
        sel = [norm(v) for v in mentah.iloc[i] if pd.notna(v)]
        if sum(any(k in c for k in _KATA_HEADER) for c in sel) >= 2:
            baris_header = i
            break
    if baris_header is None:
        baris_header = next((i for i in range(min(len(mentah), 30))
                             if mentah.iloc[i].notna().sum() >= 2), 0)
    nama, dipakai = [], set()
    for j, v in enumerate(mentah.iloc[baris_header]):
        n = str(v).strip() if pd.notna(v) else f"Kolom_{j + 1}"
        while n in dipakai:
            n += "_2"
        dipakai.add(n)
        nama.append(n)
    data = mentah.iloc[baris_header + 1:].copy()
    data.columns = nama
    ulang = data.astype(str).apply(lambda c: c.str.strip()).eq(pd.Series(nama, index=nama)).all(axis=1)
    data = data[~ulang].dropna(how="all").reset_index(drop=True)
    return data.infer_objects()


def deteksi_baris_judul(mentah: pd.DataFrame) -> int:
    """Cari baris judul kolom (laporan puskesmas sering diawali baris kosong/judul laporan)."""
    isi = mentah.notna().sum(axis=1)
    if isi.max() < 2:
        return 0
    ambang = max(2, int(round(0.6 * isi.max())))
    for i in range(min(len(mentah), 60)):
        if isi.iloc[i] >= ambang:
            nilai = mentah.iloc[i].dropna()
            teks = sum(isinstance(v, str) and not v.replace(".", "").isdigit() for v in nilai)
            if teks >= max(2, int(0.6 * len(nilai))):
                return i
    return 0


def baca_file(file, sheet=None) -> pd.DataFrame:
    """Baca file, otomatis menemukan baris judul & membuang baris/kolom kosong."""
    nama = getattr(file, "name", str(file)).lower()
    file.seek(0)
    if nama.endswith(".csv"):
        mentah = pd.read_csv(file, sep=None, engine="python", header=None, skip_blank_lines=True)
    else:
        mentah = pd.read_excel(file, sheet_name=sheet if sheet not in (None, "(csv)") else 0, header=None)
    mentah = mentah.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if mentah.empty:
        return mentah
    h = deteksi_baris_judul(mentah)
    df = mentah.iloc[h + 1:].copy()
    df.columns = [str(c).strip() if pd.notna(c) else f"Kolom_{i}" for i, c in enumerate(mentah.iloc[h])]
    return df.dropna(how="all").reset_index(drop=True).infer_objects()


def adalah_dataset_akhir(df: pd.DataFrame) -> bool:
    return {"Tanggal_Waktu", "Kluster"}.issubset(df.columns)


# --------------------------------------------------------------------------
# Parsing waktu
# --------------------------------------------------------------------------
def _ganti_bulan_indonesia(s: pd.Series) -> pd.Series:
    out = s.astype(str)
    for indo, eng in _BULAN_ID.items():
        out = out.str.replace(rf"(?i)\b{indo}\b", eng, regex=True)
    return out


def _to_datetime_aman(teks: pd.Series, dayfirst: bool) -> pd.Series:
    try:
        return pd.to_datetime(teks, errors="coerce", dayfirst=dayfirst, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(teks, errors="coerce", dayfirst=dayfirst)


def parse_waktu(seri: pd.Series, dayfirst: bool = True) -> pd.Series:
    """
    Ubah kolom waktu (teks/angka serial Excel/datetime) menjadi datetime.

    Teks berformat ISO (YYYY-MM-DD ...) SELALU dibaca tahun-bulan-hari, tidak
    terpengaruh opsi dayfirst, supaya 2025-03-01 tidak terbaca 3 Januari.
    """
    if pd.api.types.is_datetime64_any_dtype(seri):
        return pd.to_datetime(seri, errors="coerce")
    if pd.api.types.is_numeric_dtype(seri):
        return pd.to_datetime(seri, unit="D", origin="1899-12-30", errors="coerce")
    teks = _ganti_bulan_indonesia(seri.astype("string").str.strip())
    teks = teks.replace({"": pd.NA, "nan": pd.NA, "NaT": pd.NA, "None": pd.NA})
    iso = teks.str.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}").fillna(False).astype(bool)
    hasil = pd.Series(pd.NaT, index=seri.index, dtype="datetime64[ns]")
    if iso.any():
        hasil.loc[iso] = _to_datetime_aman(teks[iso], dayfirst=False).astype("datetime64[ns]")
    if (~iso).any():
        hasil.loc[~iso] = _to_datetime_aman(teks[~iso], dayfirst=dayfirst).astype("datetime64[ns]")
    return hasil


def _parse_jam(seri: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(seri):
        return (pd.to_timedelta(seri, unit="D", errors="coerce")
                .dt.components.apply(lambda r: f"{r.hours:02d}:{r.minutes:02d}:{r.seconds:02d}", axis=1))
    ekstrak = seri.astype(str).str.extract(r"(\d{1,2}[:.]\d{2}(?::\d{2})?)")[0]
    return ekstrak.str.replace(".", ":", regex=False)


def gabung_tanggal_jam(df, kol_tanggal, kol_jam, dayfirst=True) -> pd.Series:
    tgl = parse_waktu(df[kol_tanggal], dayfirst).dt.normalize()
    jam = _parse_jam(df[kol_jam])
    return pd.to_datetime(tgl.dt.strftime("%Y-%m-%d") + " " + jam, errors="coerce")


# --------------------------------------------------------------------------
# Deteksi kolom otomatis (hanya saran awal; pengguna bisa mengubah di UI)
# --------------------------------------------------------------------------
def deteksi_kolom(df: pd.DataFrame) -> dict:
    kolom = list(df.columns)
    low = {c: norm(c) for c in kolom}

    def cari(kata_kunci, hindari=(), kecuali=()):
        for c in kolom:
            if c in kecuali:
                continue
            if any(k in low[c] for k in kata_kunci) and not any(h in low[c] for h in hindari):
                return c
        return None

    waktu = next((c for c in kolom if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    waktu = waktu or cari(["tanggal_waktu", "tanggal waktu", "datetime", "waktu", "tgl", "tanggal", "date"])
    kluster = cari(["kluster", "cluster", "klaster", "poli", "ruangan", "kelompok"])

    layanan = None
    for c in kolom:
        if c in (kluster, waktu) or pd.api.types.is_numeric_dtype(df[c]) \
                or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if df[c].nunique(dropna=True) > 30:
            continue
        nilai = " ".join(norm(v) for v in df[c].dropna().unique())
        if "jalan" in nilai or "inap" in nilai:
            layanan = c
            break
    layanan = layanan or cari(["jenis", "layanan", "rawat"], kecuali=(kluster, waktu))

    return {
        "waktu": waktu, "kluster": kluster, "layanan": layanan,
        "pasien": cari(["pasien", "norm", "no rm", "no_rm"], hindari=["kluster", "poli"]),
    }


def tebak_rawat_jalan(nilai_unik) -> list:
    hasil = []
    for v in nilai_unik:
        n = norm(v)
        if "inap" in n or "igd" in n:
            continue
        if "jalan" in n or n in ("rj", "rajal", "ralan", "rwt jalan", "r. jalan"):
            hasil.append(v)
    return hasil


# --------------------------------------------------------------------------
# Remapping kluster
# --------------------------------------------------------------------------
def tebak_kluster(nama):
    n = norm(nama)
    if n in KLUSTER_BAKU:
        return KLUSTER_BAKU[n]
    if "gigi" in n or "mulut" in n:
        return KLUSTER_BAKU["layanan gigi & mulut"]
    if "hamil" in n or "nifas" in n or n == "kia":
        return KLUSTER_BAKU["ibu hamil & nifas"]
    if "lansia" in n:
        return KLUSTER_BAKU["lansia"]
    if "produktif" in n:
        return KLUSTER_BAKU["usia produktif"]
    if "balita" in n or "pra" in n:
        return KLUSTER_BAKU["balita & anak pra-sekolah"]
    if "sekolah" in n or "remaja" in n:
        return KLUSTER_BAKU["anak usia sekolah & remaja"]
    return (None, None)


KATA_NON_RJ = ("inap", "gawat", "igd", "persalinan", "bersalin", "ranap", "darurat")
PEMISAH_DEFAULT = "|"


def pisah_nilai(x, pemisah=PEMISAH_DEFAULT) -> list:
    """'Usia Produktif | RAWAT INAP UMUM' -> ['Usia Produktif', 'RAWAT INAP UMUM']."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    return [p.strip() for p in str(x).split(pemisah) if p.strip()]


def nilai_atomik_unik(seri: pd.Series, pemisah=PEMISAH_DEFAULT) -> list:
    return sorted({p for x in seri.dropna().unique() for p in pisah_nilai(x, pemisah)})


def tebak_non_rawat_jalan(nilai_atomik) -> list:
    return [v for v in nilai_atomik if any(k in norm(v) for k in KATA_NON_RJ)]


JENIS_RJ, JENIS_NON_RJ = "Rawat Jalan", "Bukan Rawat Jalan"
KATA_NON_RJ = ("inap", "gawat", "igd", "ugd", "persalinan", "bersalin", "rawat inap", "vk")


def pecah_label(nilai) -> list:
    """Satu sel bisa berisi beberapa label dipisah '|' -> daftar label."""
    return [t.strip() for t in str(nilai).split("|") if t.strip()]


def tebak_jenis(label) -> str:
    n = norm(label)
    if tebak_kluster(label)[0]:
        return JENIS_RJ
    if any(k in n for k in KATA_NON_RJ):
        return JENIS_NON_RJ
    return JENIS_RJ


def buat_tabel_pemetaan(nilai_sel) -> pd.DataFrame:
    """Tabel pemetaan per LABEL (sel gabungan 'A | B' dipecah menjadi label A dan B)."""
    label = sorted({t for v in nilai_sel if pd.notna(v) for t in pecah_label(v)})
    baris = []
    for v in label:
        jenis = tebak_jenis(v)
        kluster, poli = tebak_kluster(v) if jenis == JENIS_RJ else (None, None)
        baris.append({"Label_Mentah": v, "Jenis": jenis,
                      "Kluster_Final": kluster or "", "Poli": poli or ""})
    return pd.DataFrame(baris, columns=["Label_Mentah", "Jenis", "Kluster_Final", "Poli"])


# --------------------------------------------------------------------------
# Pipeline utama
# --------------------------------------------------------------------------
def _tambah_hari(waktu: pd.Series) -> pd.Series:
    return waktu.dt.day_name().map(PETA_HARI)


def proses_data_mentah(df_raw, kol_waktu, kol_tanggal, kol_jam, kol_kluster,
                       kol_layanan, nilai_rawat_jalan, tabel_peta, kol_pasien=None,
                       dayfirst=True, aturan_multi="terakhir", buang_luar_jam=True,
                       jam_mulai=7, jam_selesai=14):
    """
    Mengembalikan (df_final, laporan_langkah, label_tidak_terpetakan, df_luar_jam).

    aturan_multi: bila satu sel berisi beberapa label rawat jalan (mis. 'Lansia | Layanan Gigi & Mulut')
                  ambil label 'terakhir' atau 'pertama'.
    """
    df = df_raw.copy()
    laporan = [{"Tahap": "Data mentah", "Jumlah_Baris": len(df), "Keterangan": "Seluruh baris data (setelah baris judul)"}]

    # 1) Filter kolom jenis layanan (jika ada kolom terpisah)
    if kol_layanan and nilai_rawat_jalan:
        pilih = df[kol_layanan].astype(str).str.strip().isin([str(v).strip() for v in nilai_rawat_jalan])
        df = df[pilih].copy()
        laporan.append({"Tahap": "Filter kolom jenis layanan", "Jumlah_Baris": len(df),
                        "Keterangan": f"Kolom '{kol_layanan}' = {', '.join(map(str, nilai_rawat_jalan))}"})

    # 2) Waktu -> datetime
    if kol_jam:
        df["Tanggal_Waktu"] = gabung_tanggal_jam(df, kol_tanggal, kol_jam, dayfirst)
        ket = f"Gabung kolom '{kol_tanggal}' + '{kol_jam}'"
    else:
        df["Tanggal_Waktu"] = parse_waktu(df[kol_waktu], dayfirst)
        ket = f"Kolom '{kol_waktu}' diubah menjadi datetime"
    sebelum = len(df)
    df = df.dropna(subset=["Tanggal_Waktu"]).copy()
    laporan.append({"Tahap": "Format waktu -> datetime", "Jumlah_Baris": len(df),
                    "Keterangan": f"{ket}; {sebelum - len(df)} baris waktu tidak terbaca dibuang"})

    # 3) Klasifikasi label: rawat jalan vs bukan; lalu remapping Kluster -> Poli
    jenis, peta = {}, {}
    for _, r in tabel_peta.iterrows():
        lab = str(r["Label_Mentah"]).strip()
        jenis[lab] = _bersih(r["Jenis"]) or JENIS_RJ
        kf, po = _bersih(r["Kluster_Final"]), _bersih(r["Poli"])
        if kf and po:
            peta[lab] = (kf, po)

    hasil_sel, tak_terpetakan = {}, set()
    for sel in df[kol_kluster].dropna().astype(str).unique():
        labels = pecah_label(sel)
        if any(jenis.get(t) == JENIS_NON_RJ for t in labels):
            hasil_sel[sel] = ("non_rj", None, None, len(labels) > 1)
            continue
        kandidat = [t for t in labels if t in peta]
        tak_terpetakan.update(t for t in labels if t not in peta)
        if not kandidat:
            hasil_sel[sel] = ("tak_terpetakan", None, None, len(labels) > 1)
            continue
        pilih_label = kandidat[-1] if aturan_multi == "terakhir" else kandidat[0]
        hasil_sel[sel] = ("ok", peta[pilih_label][0], peta[pilih_label][1], len(kandidat) > 1)

    kunci = df[kol_kluster].astype(str)
    status = kunci.map(lambda x: hasil_sel[x][0])
    n_non = int((status == "non_rj").sum())
    n_tak = int((status == "tak_terpetakan").sum())
    n_multi = int(((status == "ok") & kunci.map(lambda x: hasil_sel[x][3])).sum())
    df["Kluster"] = kunci.map(lambda x: hasil_sel[x][1])
    df["Poli"] = kunci.map(lambda x: hasil_sel[x][2])
    df = df[status == "ok"].copy()
    laporan.append({"Tahap": "Buang layanan bukan Rawat Jalan", "Jumlah_Baris": len(df) + n_tak,
                    "Keterangan": f"{n_non} baris dibuang (Rawat Inap / Gawat Darurat / Persalinan, termasuk sel gabungan)"})
    laporan.append({"Tahap": "Remapping Kluster -> Poli", "Jumlah_Baris": len(df),
                    "Keterangan": f"{n_tak} baris dibuang karena label belum dipetakan; "
                                  f"{n_multi} baris bersisa >1 label rawat jalan, diambil label {aturan_multi}"})

    # 4) Jam operasional
    df_luar = df[~df["Tanggal_Waktu"].dt.hour.between(jam_mulai, jam_selesai)].copy()
    if buang_luar_jam and not df_luar.empty:
        df = df.drop(df_luar.index)
        sebaran = df_luar["Tanggal_Waktu"].dt.hour.value_counts().sort_index()
        rinci = ", ".join(f"jam {int(j):02d}: {n}" for j, n in sebaran.items())
        laporan.append({"Tahap": f"Buang di luar jam {jam_mulai:02d}.00-{jam_selesai:02d}.59",
                        "Jumlah_Baris": len(df), "Keterangan": f"{len(df_luar)} baris dibuang ({rinci})"})
    elif buang_luar_jam:
        laporan.append({"Tahap": "Buang di luar jam operasional", "Jumlah_Baris": len(df),
                        "Keterangan": "Tidak ada baris di luar jam operasional"})

    # 5) Hari + rapikan
    df["Hari"] = _tambah_hari(df["Tanggal_Waktu"])
    df = df.sort_values("Tanggal_Waktu", kind="stable").reset_index(drop=True)
    if kol_pasien and kol_pasien in df.columns:
        df["Pasien"] = df[kol_pasien].astype(str)
    else:
        df["Pasien"] = ["P" + str(i + 1) for i in range(len(df))]
    laporan.append({"Tahap": "Tambah kolom Hari", "Jumlah_Baris": len(df),
                    "Keterangan": "Nama hari Bahasa Indonesia dari Tanggal_Waktu"})

    return df[KOLOM_AKHIR], pd.DataFrame(laporan), sorted(tak_terpetakan), df_luar


def siapkan_dataset_akhir(df_in: pd.DataFrame, dayfirst=True):
    """Untuk file yang sudah berformat dataset akhir: validasi + rapikan."""
    df = df_in.copy()
    laporan = [{"Tahap": "Dataset akhir terdeteksi", "Jumlah_Baris": len(df),
                "Keterangan": "Kolom Tanggal_Waktu & Kluster ditemukan, tidak perlu remapping manual"}]
    df["Tanggal_Waktu"] = parse_waktu(df["Tanggal_Waktu"], dayfirst)
    df = df.dropna(subset=["Tanggal_Waktu", "Kluster"]).copy()
    df["Kluster"] = df["Kluster"].astype(str).str.strip()

    if "Poli" not in df.columns:
        df["Poli"] = df["Kluster"].map(lambda x: tebak_kluster(x)[1])
        df = df.dropna(subset=["Poli"]).copy()
    df["Poli"] = df["Poli"].astype(str).str.strip()
    df["Hari"] = _tambah_hari(df["Tanggal_Waktu"])
    if "Pasien" not in df.columns:
        df["Pasien"] = ["P" + str(i + 1) for i in range(len(df))]
    df = df.sort_values("Tanggal_Waktu", kind="stable").reset_index(drop=True)
    laporan.append({"Tahap": "Validasi & rapikan", "Jumlah_Baris": len(df),
                    "Keterangan": "Waktu dipastikan datetime, kolom Hari dihitung ulang"})
    return df[KOLOM_AKHIR], pd.DataFrame(laporan)


# --------------------------------------------------------------------------
# Penggabungan beberapa sumber (data historis + data baru)
# --------------------------------------------------------------------------
def gabungkan_sumber(daftar):
    """
    daftar: list of (nama_sumber, df_final) -- masing-masing sudah berformat dataset akhir.

    Aturan kontinuitas:
      * sumber diurutkan dari periode paling awal
      * bila periode sumber yang lebih baru TUMPANG TINDIH dengan sumber sebelumnya,
        baris sumber lama pada tanggal-tanggal tumpang tindih diganti oleh sumber baru
        (data baru dianggap lebih mutakhir). Duplikat tidak dibuang per baris, karena
        kunjungan dengan menit & kluster yang sama bisa sah.
    Mengembalikan (df_gabungan, daftar_catatan[str]).
    """
    catatan = []
    urut = sorted(daftar, key=lambda x: x[1]["Tanggal_Waktu"].min())
    hasil = []  # list of [nama, df]
    for nama, d in urut:
        t0, t1 = d["Tanggal_Waktu"].dt.normalize().min(), d["Tanggal_Waktu"].dt.normalize().max()
        for item in hasil:
            tgl = item[1]["Tanggal_Waktu"].dt.normalize()
            tumpang = tgl.between(t0, t1)
            if tumpang.any():
                catatan.append(f"Periode '{nama}' ({t0.date()} s.d. {t1.date()}) tumpang tindih dengan "
                               f"'{item[0]}': {int(tumpang.sum())} baris lama diganti data baru.")
                item[1] = item[1][~tumpang]
        hasil.append([nama, d])
    gabung = pd.concat([x[1] for x in hasil], ignore_index=True)
    gabung = gabung.sort_values("Tanggal_Waktu", kind="stable").reset_index(drop=True)
    if len(daftar) > 1:
        gabung["Pasien"] = ["P" + str(i + 1) for i in range(len(gabung))]
    return gabung[KOLOM_AKHIR], catatan
