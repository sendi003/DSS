"""
Konfigurasi terpusat DSS.

Seluruh nilai default di file ini SAMA dengan skrip skripsi
(skrip analisis-prediksi Prophet dan skrip rekomendasi kuota).
"""

# --------------------------------------------------------------------------
# Jam operasional & horizon prediksi (skrip Prophet)
# --------------------------------------------------------------------------
JAM_MULAI = 7
JAM_SELESAI = 14          # 14 berarti jam 14.00-14.59 ikut dihitung
HORIZON_BULAN = 3
MIN_DATA_UNTUK_CV = 30    # minimal jumlah baris data-jam agar cross-validation dijalankan
TANGGAL_LIBUR_MINIMAL_SAMPAI = "2026-12-31"

# --------------------------------------------------------------------------
# Parameter Prophet (identik dengan fungsi buat_model di skrip skripsi)
# --------------------------------------------------------------------------
PROPHET_PARAMS = dict(
    daily_seasonality=False,
    weekly_seasonality=True,
    yearly_seasonality=False,
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0,
    interval_width=0.90,
)
DAILY_CUSTOM = dict(name="daily_custom", period=1, fourier_order=3)

CV_PARAMS = dict(initial="30 days", period="7 days", horizon="7 days")

# --------------------------------------------------------------------------
# Parameter rekomendasi kuota (skrip rekomendasi kuota)
# --------------------------------------------------------------------------
BATAS_PADAT = 1.2         # rasio > 1.2  -> Padat
BATAS_SEPI = 0.8          # rasio < 0.8  -> Sepi
TAMBAHAN_KUOTA_SEDANG = 1  # kategori Sedang: ceil(rata-rata + 1)

# --------------------------------------------------------------------------
# Master layanan: Kluster -> Poli
# --------------------------------------------------------------------------
KOMBINASI_LAYANAN = [
    {"kluster": "Usia Produktif", "poli": "Umum"},
    {"kluster": "Lansia", "poli": "Umum"},
    {"kluster": "Layanan Gigi & Mulut", "poli": "Gigi"},
    {"kluster": "Ibu Hamil & Nifas", "poli": "KIA"},
    {"kluster": "Balita & Anak Pra-Sekolah", "poli": "Anak"},
    {"kluster": "Anak usia Sekolah & Remaja", "poli": "Anak"},
]
DAFTAR_POLI = ["Umum", "Gigi", "KIA", "Anak"]
DAFTAR_KLUSTER = [k["kluster"] for k in KOMBINASI_LAYANAN]

# --------------------------------------------------------------------------
# Hari & bulan (Bahasa Indonesia)
# --------------------------------------------------------------------------
PETA_HARI = {
    "Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu",
    "Thursday": "Kamis", "Friday": "Jumat", "Saturday": "Sabtu", "Sunday": "Minggu",
}
URUTAN_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

NAMA_BULAN_ID = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
    7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

# Bulan dengan gangguan pencatatan (untuk keterangan pada ringkasan bulanan)
KETERANGAN_BULAN_BERMASALAH = {
    "2025-11": "Gangguan pemadaman listrik & eror sistem pencatatan",
    "2026-01": "Gangguan pemadaman listrik & eror sistem pencatatan",
}

# --------------------------------------------------------------------------
# Terjemahan nama hari libur nasional
# --------------------------------------------------------------------------
TERJEMAHAN_LIBUR = {
    "new year's day": "Tahun Baru Masehi",
    "chinese new year": "Tahun Baru Imlek",
    "isra": "Isra Mikraj Nabi Muhammad",
    "nyepi": "Hari Raya Nyepi",
    "eid al-fitr": "Hari Raya Idul Fitri",
    "eid al-adha": "Hari Raya Idul Adha",
    "islamic new year": "Tahun Baru Islam (1 Muharram)",
    "prophet's birthday": "Maulid Nabi Muhammad",
    "good friday": "Wafat Isa Al Masih",
    "ascension day": "Kenaikan Isa Al Masih",
    "vesak": "Hari Raya Waisak",
    "international labor day": "Hari Buruh Internasional",
    "labour day": "Hari Buruh Internasional",
    "pancasila day": "Hari Lahir Pancasila",
    "independence day": "Hari Kemerdekaan RI",
    "christmas day": "Hari Raya Natal",
}
