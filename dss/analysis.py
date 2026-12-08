"""Analisis deskriptif data historis (tanpa Prophet) - identik dengan logika skrip skripsi."""
import numpy as np
import pandas as pd

from .config import KOMBINASI_LAYANAN, NAMA_BULAN_ID, PETA_HARI, URUTAN_HARI


def daftar_kombinasi(df: pd.DataFrame) -> list:
    """Kombinasi (kluster, poli) yang ada di data; urutan master dulu, sisanya menyusul."""
    ada = set(map(tuple, df[["Kluster", "Poli"]].drop_duplicates().values))
    hasil = [(k["kluster"], k["poli"]) for k in KOMBINASI_LAYANAN if (k["kluster"], k["poli"]) in ada]
    hasil += sorted(ada - set(hasil))
    return hasil


def deret_kluster(df: pd.DataFrame, kluster, poli, jam_mulai, jam_selesai) -> pd.DataFrame:
    """df_prophet: jumlah kunjungan per jam (hanya jam dengan >= 1 kunjungan, seperti skrip asli)."""
    sub = df[(df["Kluster"] == kluster) & (df["Poli"] == poli)]
    s = sub.groupby(sub["Tanggal_Waktu"].dt.floor("h")).size().reset_index(name="y")
    s.columns = ["ds", "y"]
    return s[s["ds"].dt.hour.between(jam_mulai, jam_selesai)].copy()


def buat_granular_aktual(df: pd.DataFrame, jam_mulai, jam_selesai) -> pd.DataFrame:
    """Setara sheet 'Aktual_per_Jam': 1 baris = Tanggal + Jam + Kluster + Poli."""
    bagian = []
    for kluster, poli in daftar_kombinasi(df):
        s = deret_kluster(df, kluster, poli, jam_mulai, jam_selesai)
        if len(s) < 2:
            continue
        bagian.append(pd.DataFrame({
            "Tanggal": s["ds"].dt.date.astype(str),
            "Jam": s["ds"].dt.hour,
            "Nama_Hari": s["ds"].dt.day_name().map(PETA_HARI),
            "Kluster": kluster, "Poli": poli,
            "Jumlah_Pasien_Aktual": s["y"].astype(float),
        }))
    if not bagian:
        return pd.DataFrame(columns=["Tanggal", "Jam", "Nama_Hari", "Kluster", "Poli", "Jumlah_Pasien_Aktual"])
    return pd.concat(bagian, ignore_index=True)


def rata_rata_per_jam_benar(df_gran: pd.DataFrame, kolom_nilai: str, level=None) -> pd.DataFrame:
    """SUM per (Tanggal, Jam, level) dulu, baru rata-rata per (Jam, level)."""
    level = level or []
    langkah1 = df_gran.groupby(["Tanggal", "Jam"] + level)[kolom_nilai].sum().reset_index()
    hasil = (langkah1.groupby(["Jam"] + level)[kolom_nilai].mean().reset_index()
             .rename(columns={kolom_nilai: "Rata_Rata_Pasien"}))
    hasil["Rata_Rata_Pasien"] = hasil["Rata_Rata_Pasien"].round(2)
    return hasil.sort_values(["Jam"] + level).reset_index(drop=True)


def pivot_hari_jam(df_gran: pd.DataFrame, kolom_nilai: str) -> pd.DataFrame:
    harian = df_gran.groupby(["Tanggal", "Nama_Hari", "Jam"])[kolom_nilai].sum().reset_index()
    pv = harian.pivot_table(index="Nama_Hari", columns="Jam", values=kolom_nilai, aggfunc="mean")
    return pv.reindex([h for h in URUTAN_HARI if h in pv.index]).round(2)


# --------------------------------------------------------------------------
# Kualitas data
# --------------------------------------------------------------------------
def kategori_luar_jam(jam):
    if jam == 0:
        return "Diduga anomali - jam tidak tercatat (default 00:00:00)"
    if 1 <= jam <= 4:
        return "Diduga anomali - pola tidak wajar (dini hari)"
    if jam in (5, 6):
        return "Wajar - pasien antre sebelum loket buka"
    return "Lainnya"


def ringkasan_luar_jam(df, jam_mulai, jam_selesai) -> pd.DataFrame:
    luar = df[~df["Tanggal_Waktu"].dt.hour.between(jam_mulai, jam_selesai)]
    if luar.empty:
        return pd.DataFrame(columns=["Jam", "Jumlah_Baris", "Persentase", "Keterangan"])
    r = luar["Tanggal_Waktu"].dt.hour.value_counts().sort_index().reset_index()
    r.columns = ["Jam_Angka", "Jumlah_Baris"]
    r["Jam"] = r["Jam_Angka"].apply(lambda j: f"{j:02d}.00")
    r["Persentase"] = (r["Jumlah_Baris"] / len(luar) * 100).round(2)
    r["Keterangan"] = r["Jam_Angka"].apply(kategori_luar_jam)
    return r[["Jam", "Jumlah_Baris", "Persentase", "Keterangan"]]


def ringkasan_bulanan(df, jam_mulai, jam_selesai, keterangan_map=None) -> pd.DataFrame:
    keterangan_map = keterangan_map or {}
    v = df[df["Tanggal_Waktu"].dt.hour.between(jam_mulai, jam_selesai)].copy()
    if v.empty:
        return pd.DataFrame(columns=["Bulan", "Tahun", "Hari_Operasional_Tercatat", "Total_Kunjungan",
                                     "Rata_Rata_Kunjungan_per_Hari", "Keterangan"])
    v["Tanggal_Saja"] = v["Tanggal_Waktu"].dt.normalize()
    v["Periode"] = v["Tanggal_Waktu"].dt.to_period("M")
    r = (v.groupby("Periode")
         .agg(Hari_Operasional_Tercatat=("Tanggal_Saja", "nunique"),
              Total_Kunjungan=("Tanggal_Waktu", "count")).reset_index())
    r["Tahun"] = r["Periode"].dt.year
    r["Bulan"] = r["Periode"].dt.month.map(NAMA_BULAN_ID)
    r["Rata_Rata_Kunjungan_per_Hari"] = (r["Total_Kunjungan"] / r["Hari_Operasional_Tercatat"]).round(2)
    r["Keterangan"] = r["Periode"].astype(str).map(keterangan_map).fillna("Normal")
    r = r.sort_values("Periode").reset_index(drop=True)
    r["Periode"] = r["Periode"].astype(str)
    return r[["Periode", "Bulan", "Tahun", "Hari_Operasional_Tercatat", "Total_Kunjungan",
              "Rata_Rata_Kunjungan_per_Hari", "Keterangan"]]


def bulan_anomali(rb: pd.DataFrame):
    if rb.empty:
        return rb, 0.0, 0.0
    rata = rb["Hari_Operasional_Tercatat"].mean()
    ambang = rata * 0.7
    return rb[rb["Hari_Operasional_Tercatat"] < ambang], rata, ambang
