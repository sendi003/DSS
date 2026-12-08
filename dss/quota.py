"""
Rekomendasi kuota kunjungan per Poli, Hari, dan Jam.

Logika IDENTIK dengan skrip rekomendasi kuota skripsi:
 1. Kluster dalam Poli yang sama dijumlahkan dulu per Tanggal+Hari+Poli+Jam
 2. Rata-rata & maksimum antar tanggal per Poli+Hari+Jam
 3. Kuota ideal per jam = total rata-rata harian / jumlah jam operasional
 4. Kategori beban: rasio > 1.2 Padat, < 0.8 Sepi, selain itu Sedang
 5. Rekomendasi kuota:
      Padat  -> ceil(rata-rata)
      Sepi   -> ceil(max(kuota ideal, rata-rata))
      Sedang -> ceil(rata-rata + 1)
"""
import math

import pandas as pd

from .config import BATAS_PADAT, BATAS_SEPI, TAMBAHAN_KUOTA_SEDANG, URUTAN_HARI


def hitung_rekomendasi_kuota(df_gran: pd.DataFrame, kolom_nilai="Jumlah_Pasien_Aktual",
                             batas_padat=BATAS_PADAT, batas_sepi=BATAS_SEPI,
                             tambahan_sedang=TAMBAHAN_KUOTA_SEDANG) -> dict:
    df_harian = (df_gran.groupby(["Tanggal", "Nama_Hari", "Poli", "Jam"])[kolom_nilai]
                 .sum().reset_index())

    agg = (df_harian.groupby(["Poli", "Nama_Hari", "Jam"])[kolom_nilai]
           .agg(Rata2_Kunjungan="mean", Maks_Kunjungan="max", Jumlah_Observasi="count")
           .reset_index())
    agg["Nama_Hari"] = pd.Categorical(agg["Nama_Hari"], categories=URUTAN_HARI, ordered=True)
    agg = agg.sort_values(["Poli", "Nama_Hari", "Jam"]).reset_index(drop=True)

    total = (agg.groupby(["Poli", "Nama_Hari"], observed=True)
             .agg(Total_Rata2_Harian=("Rata2_Kunjungan", "sum"),
                  Jumlah_Jam_Operasional=("Jam", "nunique")).reset_index())
    total["Kuota_Ideal_per_Jam"] = total["Total_Rata2_Harian"] / total["Jumlah_Jam_Operasional"]
    agg = agg.merge(total[["Poli", "Nama_Hari", "Kuota_Ideal_per_Jam", "Total_Rata2_Harian"]],
                    on=["Poli", "Nama_Hari"], how="left")

    def kategori(row):
        if row["Kuota_Ideal_per_Jam"] <= 0:
            return "Sedang"
        rasio = row["Rata2_Kunjungan"] / row["Kuota_Ideal_per_Jam"]
        if rasio > batas_padat:
            return "Padat"
        if rasio < batas_sepi:
            return "Sepi"
        return "Sedang"

    def kuota(row):
        if row["Kategori_Beban"] == "Padat":
            return math.ceil(row["Rata2_Kunjungan"])
        if row["Kategori_Beban"] == "Sepi":
            return math.ceil(max(row["Kuota_Ideal_per_Jam"], row["Rata2_Kunjungan"]))
        return math.ceil(row["Rata2_Kunjungan"] + tambahan_sedang)

    def saran(row):
        jam = f"{int(row['Jam']):02d}.00"
        q, hari = row["Rekomendasi_Kuota_Maksimal"], row["Nama_Hari"]
        if row["Kategori_Beban"] == "Padat":
            return (f"Jam {jam} tergolong PADAT. Disarankan membatasi kuota maksimal {q} pasien "
                    f"dan mengarahkan pasien tambahan ke jam yang lebih sepi pada hari {hari}.")
        if row["Kategori_Beban"] == "Sepi":
            return (f"Jam {jam} tergolong SEPI. Kuota dapat ditingkatkan hingga {q} pasien "
                    f"untuk menampung pengalihan pasien dari jam sibuk pada hari {hari}.")
        return f"Jam {jam} tergolong SEDANG. Kuota dipertahankan pada {q} pasien sebagai kondisi normal."

    agg["Kategori_Beban"] = agg.apply(kategori, axis=1)
    agg["Rekomendasi_Kuota_Maksimal"] = agg.apply(kuota, axis=1)
    agg["Saran_Operasional"] = agg.apply(saran, axis=1)

    kolom = ["Poli", "Nama_Hari", "Jam", "Jumlah_Observasi", "Rata2_Kunjungan", "Maks_Kunjungan",
             "Kuota_Ideal_per_Jam", "Kategori_Beban", "Rekomendasi_Kuota_Maksimal", "Saran_Operasional"]
    tabel = agg[kolom].copy()
    tabel["Rata2_Kunjungan"] = tabel["Rata2_Kunjungan"].round(2)
    tabel["Maks_Kunjungan"] = tabel["Maks_Kunjungan"].round(2)
    tabel["Kuota_Ideal_per_Jam"] = tabel["Kuota_Ideal_per_Jam"].round(2)
    tabel["Nama_Hari"] = tabel["Nama_Hari"].astype(str)

    per_poli = (df_harian.groupby(["Poli", "Tanggal"])[kolom_nilai].sum().reset_index()
                .groupby("Poli")[kolom_nilai].agg(Total_Kunjungan="sum", Rata2_per_Hari="mean")
                .reset_index().sort_values("Total_Kunjungan", ascending=False).round(2))

    per_hari = (df_harian.groupby(["Nama_Hari", "Tanggal"])[kolom_nilai].sum().reset_index()
                .groupby("Nama_Hari")[kolom_nilai].agg(Total_Kunjungan="sum", Rata2_per_Hari="mean")
                .reset_index())
    per_hari["Nama_Hari"] = pd.Categorical(per_hari["Nama_Hari"], categories=URUTAN_HARI, ordered=True)
    per_hari = per_hari.sort_values("Nama_Hari").round(2)
    per_hari["Nama_Hari"] = per_hari["Nama_Hari"].astype(str)

    per_jam = (df_harian.groupby(["Jam", "Tanggal"])[kolom_nilai].sum().reset_index()
               .groupby("Jam")[kolom_nilai].agg(Rata2_Kunjungan="mean").reset_index()
               .sort_values("Rata2_Kunjungan", ascending=False).round(2))

    return {"tabel": tabel, "per_poli": per_poli, "per_hari": per_hari, "per_jam": per_jam}
