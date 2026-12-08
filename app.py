"""
DSS Kunjungan Pasien - UPT Puskesmas Leuwigoong
Jalankan:  streamlit run app.py
"""
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dss import config as C
from dss.analysis import (bulan_anomali, buat_granular_aktual, daftar_kombinasi, pivot_hari_jam,
                          rata_rata_per_jam_benar, ringkasan_bulanan, ringkasan_luar_jam)
from dss.forecasting import bangun_libur, gabungkan_hasil, granular_prediksi, proses_kluster
from dss.preprocessing import (adalah_dataset_akhir, baca_file, buat_tabel_pemetaan, daftar_sheet,
                               deteksi_kolom, gabungkan_sumber, proses_data_mentah,
                               siapkan_dataset_akhir,
                               tebak_rawat_jalan)
from dss.quota import hitung_rekomendasi_kuota

st.set_page_config(page_title="DSS Kunjungan Pasien - Puskesmas Leuwigoong",
                   page_icon="🏥", layout="wide")

WARNA_AKTUAL, WARNA_PREDIKSI = "#F5821F", "#1F77B4"
FILE_CONTOH = Path(__file__).parent / "data" / "Data_Kunjungan_Finish.xlsx"
MODE_LABEL = {
    "Lengkap: pilih otomatis via cross-validation (sama dengan skripsi)": "auto",
    "Cepat: additive (tanpa cross-validation)": "additive",
    "Cepat: multiplicative (tanpa cross-validation)": "multiplicative",
}


# ============================================================================
# Fungsi bantu
# ============================================================================
def jam_label(j):
    return f"{int(j):02d}.00"


def ke_excel(sheets: dict) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        for nama, d in sheets.items():
            if d is not None and len(d) > 0:
                d.to_excel(w, sheet_name=nama[:31], index=False)
    return bio.getvalue()


def sig_data(df):
    return (len(df), str(df["Tanggal_Waktu"].min()), str(df["Tanggal_Waktu"].max()))


def style_kategori(df):
    warna = {"Padat": "background-color:#f8d7da", "Sepi": "background-color:#d1ecf1",
             "Sedang": "background-color:#fff3cd"}
    fn = lambda v: warna.get(v, "")  # noqa: E731
    return df.style.map(fn, subset=["Kategori_Beban"]) if hasattr(df.style, "map") \
        else df.style.applymap(fn, subset=["Kategori_Beban"])


@st.cache_data(show_spinner="Membaca file...")
def baca_cached(isi: bytes, nama: str, sheet):
    bio = io.BytesIO(isi)
    bio.name = nama
    return baca_file(bio, sheet)


@st.cache_data(show_spinner=False)
def sheets_cached(isi: bytes, nama: str):
    bio = io.BytesIO(isi)
    bio.name = nama
    return daftar_sheet(bio)


@st.cache_data(show_spinner=False)
def final_cached(df_in, dayfirst):
    return siapkan_dataset_akhir(df_in, dayfirst)


@st.cache_data(show_spinner=False)
def granular_cached(df, jm, js):
    return buat_granular_aktual(df, jm, js)


@st.cache_data(show_spinner=False, max_entries=30)
def kluster_cached(df_sub, kluster, poli, tanggal_mulai, mode, horizon, jm, js):
    return proses_kluster(df_sub, kluster, poli, tanggal_mulai, mode, horizon, jm, js)


# ============================================================================
# Sidebar - parameter sistem
# ============================================================================
with st.sidebar:
    st.title("🏥 DSS Kunjungan Pasien")
    st.caption("UPT Puskesmas Leuwigoong")
    st.markdown("### 1. Sumber data")
    upload = st.file_uploader(
        "Unggah satu atau lebih file (.xlsx / .csv)", type=["xlsx", "csv"], accept_multiple_files=True,
        help="Boleh data mentah, dataset akhir yang sudah bersih, atau KEDUANYA sekaligus "
             "(mis. dataset penelitian + ekspor bulan baru) agar data berkesinambungan.")
    gunakan_contoh = False
    if not upload and FILE_CONTOH.exists():
        gunakan_contoh = st.checkbox("Pakai data contoh bawaan repo", value=True)

    st.markdown("### 2. Parameter sistem")
    st.caption("Nilai awal = konfigurasi skripsi.")
    jam_mulai, jam_selesai = st.slider("Jam operasional", 0, 23, (C.JAM_MULAI, C.JAM_SELESAI),
                                       help="Jam selesai ikut dihitung (14 = 14.00-14.59).")
    horizon = st.slider("Horizon prediksi (bulan)", 1, 6, C.HORIZON_BULAN)
    mode_label = st.radio("Mode Prophet", list(MODE_LABEL), index=0)
    mode_seasonality = MODE_LABEL[mode_label]
    with st.expander("Parameter rekomendasi kuota"):
        batas_padat = st.number_input("Batas PADAT (rasio >)", 1.0, 3.0, C.BATAS_PADAT, 0.05)
        batas_sepi = st.number_input("Batas SEPI (rasio <)", 0.1, 1.0, C.BATAS_SEPI, 0.05)
        tambahan_sedang = st.number_input("Tambahan kuota kategori SEDANG", 0, 5, C.TAMBAHAN_KUOTA_SEDANG)
    st.divider()
    st.caption("Prediksi memakai Facebook Prophet. Hasil disimpan di cache selama sesi berjalan.")

if jam_mulai > jam_selesai:
    st.error("Jam mulai tidak boleh lebih besar dari jam selesai.")
    st.stop()

st.title("Decision Support System Kunjungan Pasien")
st.caption("Analisis historis → Prediksi Prophet → Rekomendasi kuota per Poli, Hari, dan Jam")

(tab_ringkas, tab_data, tab_analisis, tab_prediksi, tab_kuota, tab_tentang) = st.tabs(
    ["📌 Ringkasan Keputusan", "📥 Data & Preprocessing", "📊 Analisis Historis",
     "🔮 Prediksi (Prophet)", "✅ Rekomendasi Kuota", "ℹ️ Tentang Sistem"])


# ============================================================================
# TAB DATA & PREPROCESSING  (dijalankan paling awal karena menyediakan df_final)
# ============================================================================
with tab_data:
    sumber = [(f.name, f.getvalue()) for f in upload] if upload else []
    if not sumber and gunakan_contoh:
        sumber = [(FILE_CONTOH.name, FILE_CONTOH.read_bytes())]

    if not sumber:
        st.info("Unggah file data kunjungan di sidebar untuk memulai.")
        st.session_state.pop("df_final", None)
    else:
        sig_files = tuple((n, len(b)) for n, b in sumber)
        if st.session_state.get("sig_file") != sig_files:
            st.session_state["sig_file"] = sig_files
            for k in ("df_final", "laporan", "tak_terpetakan", "hasil_prediksi", "df_luar"):
                st.session_state.pop(k, None)

        daftar = []
        for n, b in sumber:
            sheets = sheets_cached(b, n)
            dfi = baca_cached(b, n, sheets[0])
            daftar.append({"nama": n, "df": dfi, "akhir": adalah_dataset_akhir(dfi), "n_sheet": len(sheets)})

        st.subheader("1. Data masuk")
        st.dataframe(pd.DataFrame([{
            "File": d["nama"], "Jenis (terdeteksi)": "Dataset akhir" if d["akhir"] else "Data mentah",
            "Baris": len(d["df"]), "Kolom": d["df"].shape[1]} for d in daftar]),
            hide_index=True, width="stretch")
        if any(d["n_sheet"] > 1 for d in daftar):
            st.caption("Catatan: untuk file dengan banyak sheet, hanya sheet pertama yang dibaca.")
        dayfirst = st.checkbox("Format tanggal teks = hari/bulan/tahun (umum di Indonesia)", value=True)

        file_akhir = [d for d in daftar if d["akhir"]]
        file_mentah = [d for d in daftar if not d["akhir"]]
        if len(daftar) > 1:
            st.info("Beberapa file akan digabung. Jika periodenya tumpang tindih, data dari file yang lebih baru "
                    "menggantikan data lama pada tanggal yang sama.")

        def selesaikan(sumber_hasil, lap_list, tak, luar):
            gab, catatan = gabungkan_sumber(sumber_hasil)
            lap = pd.concat(lap_list, ignore_index=True)
            lap = pd.concat([lap, pd.DataFrame([{
                "Sumber": "(semua file)", "Tahap": "Gabungkan sumber", "Jumlah_Baris": len(gab),
                "Keterangan": " | ".join(catatan) if catatan else
                ("Satu sumber" if len(sumber_hasil) == 1 else "Digabung berurutan menurut tanggal, tanpa tumpang tindih")}])],
                ignore_index=True)
            st.session_state.update(df_final=gab, laporan=lap, tak_terpetakan=tak, df_luar=luar)
            st.session_state.pop("hasil_prediksi", None)

        hasil_akhir, lap_akhir = [], []
        for d in file_akhir:
            f, lp = final_cached(d["df"], dayfirst)
            hasil_akhir.append((d["nama"], f))
            lap_akhir.append(lp.assign(Sumber=d["nama"])[["Sumber", "Tahap", "Jumlah_Baris", "Keterangan"]])

        if not file_mentah:
            st.success("Semua file berformat **dataset akhir** (sudah ada Tanggal_Waktu & Kluster). "
                       "Remapping manual tidak diperlukan.")
            selesaikan(hasil_akhir, lap_akhir, [], None)
        else:
            ref = file_mentah[0]["df"]
            st.warning(f"Terdeteksi **{len(file_mentah)} file data mentah**. Sistem sudah menebak pengaturan di bawah "
                       f"(berdasarkan file '{file_mentah[0]['nama']}'); cukup periksa, lalu tekan *Proses Data*. "
                       "Pengaturan yang sama dipakai untuk semua file mentah.")
            saran = deteksi_kolom(ref)
            kolom = list(ref.columns)
            pilih_kosong = ["(tidak ada)"] + kolom

            def idx(lst, nilai):
                return lst.index(nilai) if nilai in lst else 0

            c1, c2 = st.columns(2)
            with c1:
                fmt = st.radio("Format waktu kunjungan",
                               ["Satu kolom tanggal-waktu", "Tanggal & jam di kolom terpisah"], horizontal=True)
                kol_waktu = kol_tanggal = kol_jam = None
                if fmt.startswith("Satu"):
                    kol_waktu = st.selectbox("Kolom tanggal-waktu", kolom, index=idx(kolom, saran["waktu"]))
                else:
                    kol_tanggal = st.selectbox("Kolom tanggal", kolom, index=idx(kolom, saran["waktu"]))
                    kol_jam = st.selectbox("Kolom jam", kolom)
                kol_kluster = st.selectbox("Kolom poli/ruangan/kluster", kolom, index=idx(kolom, saran["kluster"]),
                                           help="Sel boleh berisi beberapa label dipisah tanda '|'.")
            with c2:
                kol_layanan = st.selectbox("Kolom jenis layanan terpisah (opsional)", pilih_kosong,
                                           index=idx(pilih_kosong, saran["layanan"]),
                                           help="Kosongkan bila Rawat Inap/IGD tercampur di kolom poli/ruangan.")
                nilai_rj = []
                if kol_layanan != "(tidak ada)":
                    unik = sorted(ref[kol_layanan].dropna().astype(str).str.strip().unique())
                    nilai_rj = st.multiselect("Nilai yang dianggap Rawat Jalan", unik,
                                              default=tebak_rawat_jalan(unik))
                kol_pasien = st.selectbox("Kolom ID pasien (opsional)", pilih_kosong,
                                          index=idx(pilih_kosong, saran["pasien"]))
                aturan = st.radio("Jika satu sel berisi >1 label rawat jalan",
                                  ["Ambil label terakhir", "Ambil label pertama"], horizontal=True,
                                  help="Contoh 'Lansia | Layanan Gigi & Mulut'. Pola data skripsi paling cocok dengan 'terakhir'.")
                buang_luar = st.checkbox(f"Buang baris di luar jam operasional ({jam_mulai:02d}.00-{jam_selesai:02d}.59)",
                                         value=True)

            st.markdown("**Pemetaan label → Jenis layanan, Kluster, Poli** "
                        "(saran otomatis; koreksi bila perlu. Label 'Bukan Rawat Jalan' membuat baris dibuang, "
                        "label rawat jalan yang kosong isiannya juga dibuang)")
            nilai_sel = pd.concat([d["df"][kol_kluster] for d in file_mentah if kol_kluster in d["df"].columns],
                                  ignore_index=True).unique()
            peta_awal = buat_tabel_pemetaan(nilai_sel)
            peta = st.data_editor(
                peta_awal, hide_index=True, width="stretch", num_rows="fixed",
                key=f"peta_{sig_files}_{kol_kluster}",
                column_config={
                    "Label_Mentah": st.column_config.TextColumn("Label di data mentah", disabled=True),
                    "Jenis": st.column_config.SelectboxColumn("Jenis", options=["Rawat Jalan", "Bukan Rawat Jalan"]),
                    "Kluster_Final": st.column_config.TextColumn("Kluster baku"),
                    "Poli": st.column_config.SelectboxColumn("Poli", options=C.DAFTAR_POLI),
                })

            if st.button("⚙️ Proses Data", type="primary"):
                try:
                    sumber_hasil, lap_list, tak_all, luar_all = list(hasil_akhir), list(lap_akhir), set(), []
                    for d in file_mentah:
                        wajib = [x for x in (kol_waktu, kol_tanggal, kol_jam, kol_kluster,
                                             None if kol_layanan == "(tidak ada)" else kol_layanan) if x]
                        hilang = [x for x in wajib if x not in d["df"].columns]
                        if hilang:
                            st.error(f"File '{d['nama']}' dilewati: kolom {hilang} tidak ditemukan "
                                     "(format berbeda dari file acuan).")
                            continue
                        f, lp, tak, luar = proses_data_mentah(
                            d["df"], kol_waktu, kol_tanggal, kol_jam, kol_kluster,
                            None if kol_layanan == "(tidak ada)" else kol_layanan,
                            nilai_rj, peta, None if kol_pasien == "(tidak ada)" else kol_pasien, dayfirst,
                            "terakhir" if aturan.endswith("terakhir") else "pertama",
                            buang_luar, jam_mulai, jam_selesai)
                        if f.empty:
                            st.error(f"File '{d['nama']}' tidak menghasilkan data setelah preprocessing.")
                            continue
                        sumber_hasil.append((d["nama"], f))
                        lap_list.append(lp.assign(Sumber=d["nama"])[["Sumber", "Tahap", "Jumlah_Baris", "Keterangan"]])
                        tak_all.update(tak)
                        luar_all.append(luar)
                    if sumber_hasil:
                        selesaikan(sumber_hasil, lap_list, sorted(tak_all),
                                   pd.concat(luar_all, ignore_index=True) if luar_all else None)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Preprocessing gagal: {e}")

        # ---------------- hasil preprocessing ----------------
        if "df_final" in st.session_state:
            df = st.session_state["df_final"]
            st.subheader("2. Hasil preprocessing")
            if st.session_state.get("tak_terpetakan"):
                st.warning("Label belum terpetakan (baris dibuang bila tidak ada label lain): "
                           + ", ".join(st.session_state["tak_terpetakan"]))
            st.dataframe(st.session_state["laporan"], hide_index=True, width="stretch")
            if df.empty:
                st.error("Tidak ada data tersisa setelah preprocessing. Periksa pengaturan kolom/pemetaan.")
                st.stop()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Baris dataset akhir", f"{len(df):,}")
            m2.metric("Tanggal awal", str(df["Tanggal_Waktu"].min().date()))
            m3.metric("Tanggal akhir", str(df["Tanggal_Waktu"].max().date()))
            m4.metric("Jumlah Poli / Kluster", f"{df['Poli'].nunique()} / {df['Kluster'].nunique()}")
            st.dataframe(df.head(200), hide_index=True, width="stretch")
            st.download_button("⬇️ Unduh dataset akhir (.xlsx)", ke_excel({"Sheet1": df}),
                               "Data_Kunjungan_Finish.xlsx")

            st.subheader("3. Pemeriksaan kualitas data")
            with st.expander("Baris di luar jam operasional", expanded=False):
                df_luar_simpan = st.session_state.get("df_luar")
                luar = (ringkasan_luar_jam(df_luar_simpan, jam_mulai, jam_selesai)
                        if df_luar_simpan is not None and len(df_luar_simpan)
                        else ringkasan_luar_jam(df, jam_mulai, jam_selesai))
                if luar.empty:
                    st.success("Semua baris berada dalam jam operasional.")
                else:
                    st.caption(f"Jam operasional {jam_mulai:02d}.00–{jam_selesai:02d}.00. "
                               f"Baris di luar rentang ini tidak dianalisis.")
                    st.dataframe(luar, hide_index=True, width="stretch")
            with st.expander("Ringkasan hari operasional & kunjungan per bulan", expanded=False):
                rb = ringkasan_bulanan(df, jam_mulai, jam_selesai, C.KETERANGAN_BULAN_BERMASALAH)
                st.dataframe(rb.drop(columns="Periode"), hide_index=True, width="stretch")
                anom, rata, ambang = bulan_anomali(rb)
                if not anom.empty:
                    st.info(f"Rata-rata hari tercatat per bulan {rata:.1f} hari. Bulan di bawah {ambang:.1f} hari: "
                            + "; ".join(f"{r.Bulan} {r.Tahun} ({r.Hari_Operasional_Tercatat} hari, {r.Keterangan})"
                                        for r in anom.itertuples()))
            with st.expander("Kunjungan pada hari Minggu & hari libur nasional", expanded=False):
                valid = df[df["Tanggal_Waktu"].dt.hour.between(jam_mulai, jam_selesai)]
                minggu = valid[valid["Tanggal_Waktu"].dt.day_name() == "Sunday"]
                _, libur_set, daftar_libur = bangun_libur(df["Tanggal_Waktu"].min().normalize(),
                                                          pd.Timestamp(C.TANGGAL_LIBUR_MINIMAL_SAMPAI))
                libur_df = valid[valid["Tanggal_Waktu"].dt.normalize().isin(libur_set)]
                a, b = st.columns(2)
                a.metric("Kunjungan hari Minggu", len(minggu))
                b.metric("Kunjungan pada tanggal libur nasional", len(libur_df))
                if len(libur_df):
                    st.dataframe(libur_df.groupby(libur_df["Tanggal_Waktu"].dt.date).size()
                                 .rename("Jumlah_Kunjungan").reset_index(), hide_index=True, width="stretch")
                st.caption("Jika tidak ada kunjungan historis pada Minggu/libur, tanggal tersebut "
                           "dikecualikan dari prediksi (aturan sama dengan skrip skripsi).")

# ----------------------------------------------------------------------------
# Data siap pakai untuk tab lain
# ----------------------------------------------------------------------------
df_final = st.session_state.get("df_final")
ada_data = df_final is not None and not df_final.empty
gran_aktual = granular_cached(df_final, jam_mulai, jam_selesai) if ada_data else None
if ada_data and gran_aktual.empty:
    ada_data = False


def butuh_data():
    st.info("Belum ada data yang siap. Unggah/proses data terlebih dahulu di tab **Data & Preprocessing**.")


# ============================================================================
# TAB ANALISIS HISTORIS
# ============================================================================
with tab_analisis:
    if not ada_data:
        butuh_data()
    else:
        g = gran_aktual.copy()
        g["Tanggal_dt"] = pd.to_datetime(g["Tanggal"])
        f1, f2, f3, f4 = st.columns([1, 1.3, 1, 1.3])
        poli_pilih = f1.multiselect("Poli", sorted(g["Poli"].unique()), default=sorted(g["Poli"].unique()))
        opsi_klus = sorted(g[g["Poli"].isin(poli_pilih)]["Kluster"].unique())
        klus_pilih = f2.multiselect("Kluster", opsi_klus, default=opsi_klus)
        hari_ada = [h for h in C.URUTAN_HARI if h in set(g["Nama_Hari"])]
        hari_pilih = f3.multiselect("Hari", hari_ada, default=hari_ada)
        rentang = f4.date_input("Rentang tanggal", (g["Tanggal_dt"].min().date(), g["Tanggal_dt"].max().date()))
        gf = g[g["Poli"].isin(poli_pilih) & g["Kluster"].isin(klus_pilih) & g["Nama_Hari"].isin(hari_pilih)]
        if isinstance(rentang, (tuple, list)) and len(rentang) == 2:
            gf = gf[(gf["Tanggal_dt"] >= pd.Timestamp(rentang[0])) & (gf["Tanggal_dt"] <= pd.Timestamp(rentang[1]))]

        if gf.empty:
            st.warning("Tidak ada data untuk kombinasi filter ini.")
        else:
            harian = gf.groupby("Tanggal")["Jumlah_Pasien_Aktual"].sum()
            k1, k2, k3 = st.columns(3)
            k1.metric("Total kunjungan", f"{int(gf['Jumlah_Pasien_Aktual'].sum()):,}")
            k2.metric("Hari tercatat", f"{gf['Tanggal'].nunique():,}")
            k3.metric("Rata-rata kunjungan / hari", f"{harian.mean():.1f}")

            rj = rata_rata_per_jam_benar(gf, "Jumlah_Pasien_Aktual")
            fig = px.bar(rj.assign(Jam=rj["Jam"].map(jam_label)), x="Jam", y="Rata_Rata_Pasien",
                         text="Rata_Rata_Pasien", color_discrete_sequence=[WARNA_AKTUAL],
                         title="Rata-rata kunjungan per jam (jumlah kluster dijumlahkan dulu per tanggal & jam)")
            fig.update_layout(template="plotly_white", yaxis_title="Rata-rata pasien", xaxis_title="Jam operasional")
            st.plotly_chart(fig, width="stretch")

            ca, cb = st.columns(2)
            with ca:
                pv = pivot_hari_jam(gf, "Jumlah_Pasien_Aktual")
                pv.columns = [jam_label(c) for c in pv.columns]
                fh = px.imshow(pv, text_auto=".1f", aspect="auto", color_continuous_scale="Oranges",
                               labels=dict(x="Jam", y="Hari", color="Rata-rata"), title="Heatmap Hari × Jam")
                st.plotly_chart(fh, width="stretch")
            with cb:
                per_hari = (gf.groupby(["Tanggal", "Nama_Hari"])["Jumlah_Pasien_Aktual"].sum().reset_index()
                            .groupby("Nama_Hari")["Jumlah_Pasien_Aktual"].mean()
                            .reindex(hari_ada).dropna().reset_index())
                fb = px.bar(per_hari, x="Nama_Hari", y="Jumlah_Pasien_Aktual", text_auto=".1f",
                            color_discrete_sequence=[WARNA_AKTUAL], title="Rata-rata kunjungan per hari")
                fb.update_layout(template="plotly_white", xaxis_title="", yaxis_title="Rata-rata pasien / hari")
                st.plotly_chart(fb, width="stretch")

            rp = rata_rata_per_jam_benar(gf, "Jumlah_Pasien_Aktual", ["Poli"])
            fp = px.bar(rp.assign(Jam=rp["Jam"].map(jam_label)), x="Jam", y="Rata_Rata_Pasien", color="Poli",
                        barmode="group", title="Rata-rata kunjungan per jam menurut Poli")
            fp.update_layout(template="plotly_white", yaxis_title="Rata-rata pasien")
            st.plotly_chart(fp, width="stretch")

            tren = harian.reset_index()
            tren["Tanggal"] = pd.to_datetime(tren["Tanggal"])
            tren["Rata-rata 7 hari"] = tren["Jumlah_Pasien_Aktual"].rolling(7, min_periods=1).mean()
            ft = go.Figure()
            ft.add_trace(go.Scatter(x=tren["Tanggal"], y=tren["Jumlah_Pasien_Aktual"], mode="markers",
                                    name="Harian", marker=dict(color=WARNA_AKTUAL, size=5, opacity=.6)))
            ft.add_trace(go.Scatter(x=tren["Tanggal"], y=tren["Rata-rata 7 hari"], name="Rata-rata 7 hari",
                                    line=dict(color="#333")))
            ft.update_layout(template="plotly_white", title="Tren total kunjungan harian",
                             yaxis_title="Pasien / hari")
            st.plotly_chart(ft, width="stretch")


# ============================================================================
# TAB PREDIKSI
# ============================================================================
with tab_prediksi:
    if not ada_data:
        butuh_data()
    else:
        sig_cfg = (sig_data(df_final), jam_mulai, jam_selesai, horizon, mode_seasonality)
        st.write(f"Model: **Facebook Prophet** | Mode: **{mode_label}** | Horizon: **{horizon} bulan** | "
                 f"Jam {jam_mulai:02d}.00–{jam_selesai:02d}.00")
        if mode_seasonality == "auto":
            st.caption("Mode lengkap menjalankan cross-validation (2 mode × tiap kluster). "
                       "Pada server gratis bisa memakan beberapa menit; hasil di-cache. "
                       "Pilih mode cepat di sidebar bila hanya ingin mencoba.")

        if st.button("🚀 Jalankan analisis & prediksi", type="primary"):
            kombinasi = daftar_kombinasi(df_final)
            tm = df_final["Tanggal_Waktu"].min().normalize()
            bar = st.progress(0.0)
            hasil = []
            for i, (k, p) in enumerate(kombinasi):
                bar.progress(i / len(kombinasi), text=f"Memproses {k} ({p}) — {i + 1}/{len(kombinasi)}")
                sub = df_final[(df_final["Kluster"] == k) & (df_final["Poli"] == p)][
                    ["Tanggal_Waktu", "Kluster", "Poli"]]
                hasil.append(kluster_cached(sub, k, p, tm, mode_seasonality, horizon, jam_mulai, jam_selesai))
            bar.empty()
            gab = gabungkan_hasil(hasil)
            st.session_state["hasil_prediksi"] = {"sig": sig_cfg, "hasil": hasil, "gab": gab}

        hp = st.session_state.get("hasil_prediksi")
        if hp is None:
            st.info("Tekan tombol di atas untuk menjalankan model.")
        else:
            if hp["sig"] != sig_cfg:
                st.warning("Parameter/data berubah sejak prediksi terakhir. Jalankan ulang agar hasil sesuai.")
            hasil, gab = hp["hasil"], hp["gab"]
            if gab["looker"].empty:
                st.error("Tidak ada kluster yang berhasil diproses.")
                for h in hasil:
                    st.write(h["kluster"], h["status"], h["log"])
            else:
                st.subheader("Evaluasi model")
                st.dataframe(gab["metrik"].round(3), hide_index=True, width="stretch")
                st.caption("MAE/RMSE Training dihitung pada data historis; CrossValidation tersedia pada mode lengkap.")

                st.subheader("Prediksi per kluster")
                opsi = [f"{h['kluster']} ({h['poli']})" for h in hasil if h["status"] == "ok"]
                oke = [h for h in hasil if h["status"] == "ok"]
                pilih = st.selectbox("Kluster", opsi)
                h = oke[opsi.index(pilih)]
                tampil = st.radio("Tampilan", ["Total harian (mudah dibaca)", "Per jam (asli)"], horizontal=True)
                hist, pred = h["hist"], h["pred"]
                fig = go.Figure()
                if tampil.startswith("Total"):
                    def harian_(d, kol):
                        return d.groupby(d["ds"].dt.normalize())[kol].sum()
                    ha = harian_(hist, "y")
                    hf = harian_(hist, "yhat")
                    fig.add_trace(go.Scatter(x=ha.index, y=ha.values, mode="markers", name="Aktual",
                                             marker=dict(color=WARNA_AKTUAL, size=5)))
                    fig.add_trace(go.Scatter(x=hf.index, y=hf.values, name="Fitted (model)", line=dict(color="#555")))
                    if len(pred):
                        hp_ = harian_(pred, "yhat")
                        fig.add_trace(go.Scatter(x=hp_.index, y=hp_.values, name="Prediksi",
                                                 line=dict(color=WARNA_PREDIKSI)))
                    yt = "Kunjungan per hari"
                else:
                    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["y"], mode="markers", name="Aktual",
                                             marker=dict(color=WARNA_AKTUAL, size=3, opacity=.6)))
                    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["yhat"], name="Fitted", line=dict(color="#555", width=1)))
                    if len(pred):
                        fig.add_trace(go.Scatter(x=pred["ds"], y=pred["yhat_upper"], line=dict(width=0),
                                                 showlegend=False, hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=pred["ds"], y=pred["yhat_lower"], fill="tonexty",
                                                 fillcolor="rgba(31,119,180,.2)", line=dict(width=0),
                                                 name="Interval 90%"))
                        fig.add_trace(go.Scatter(x=pred["ds"], y=pred["yhat"], name="Prediksi",
                                                 line=dict(color=WARNA_PREDIKSI, width=1)))
                    yt = "Kunjungan per jam"
                fig.add_shape(type="line", x0=h["tanggal_terakhir_historis"], x1=h["tanggal_terakhir_historis"],
                              y0=0, y1=1, yref="paper", line=dict(color="red", dash="dash"))
                fig.update_layout(template="plotly_white", yaxis_title=yt, xaxis_title="Tanggal",
                                  title=f"{pilih} — mode: {h['mode']} (garis merah = akhir data historis)")
                st.plotly_chart(fig, width="stretch")

                st.markdown("**Komponen model**")
                cc1, cc2, cc3 = st.columns(3)
                tr = hist.sort_values("ds")
                f_tr = px.line(tr, x="ds", y="trend", title="Tren", color_discrete_sequence=[WARNA_PREDIKSI])
                f_tr.update_layout(template="plotly_white", xaxis_title="", yaxis_title="")
                cc1.plotly_chart(f_tr, width="stretch")
                wk = hist.groupby("Nama_Hari")["weekly"].mean().reindex(C.URUTAN_HARI).dropna().reset_index()
                f_wk = px.bar(wk, x="Nama_Hari", y="weekly", title="Pola mingguan",
                              color_discrete_sequence=[WARNA_AKTUAL])
                f_wk.update_layout(template="plotly_white", xaxis_title="", yaxis_title="")
                cc2.plotly_chart(f_wk, width="stretch")
                pj = h["pola_jam"].assign(Jam=lambda d: d["Jam"].map(jam_label))
                f_pj = px.line(pj, x="Jam", y="Efek_Pola_Jam", markers=True, title="Pola jam operasional",
                               color_discrete_sequence=[WARNA_PREDIKSI])
                f_pj.update_layout(template="plotly_white", xaxis_title="", yaxis_title="")
                cc3.plotly_chart(f_pj, width="stretch")

                st.subheader("Rata-rata prediksi per jam")
                gp = granular_prediksi(gab["looker"])
                if gp.empty:
                    st.info("Tidak ada baris prediksi masa depan.")
                else:
                    rpj = rata_rata_per_jam_benar(gp, "Jumlah_Pasien_Prediksi", ["Poli"])
                    fpp = px.bar(rpj.assign(Jam=rpj["Jam"].map(jam_label)), x="Jam", y="Rata_Rata_Pasien",
                                 color="Poli", barmode="group",
                                 title=f"Rata-rata prediksi kunjungan per jam ({gp['Tanggal'].min()} s.d. {gp['Tanggal'].max()})")
                    fpp.update_layout(template="plotly_white", yaxis_title="Rata-rata pasien (prediksi)")
                    st.plotly_chart(fpp, width="stretch")

                with st.expander("Detail evaluasi & log proses"):
                    if len(gab["mode"]):
                        st.markdown("Perbandingan mode seasonality")
                        st.dataframe(gab["mode"].round(3), hide_index=True, width="stretch")
                    if len(gab["metrik_per_jam"]):
                        st.markdown("Metrik cross-validation per jam")
                        st.dataframe(gab["metrik_per_jam"].round(3), hide_index=True, width="stretch")
                    for x in hasil:
                        st.markdown(f"**{x['kluster']} ({x['poli']})** — {x['status']}")
                        st.write("\n".join(f"- {t}" for t in x["log"]))

                out = gab["looker"].copy()
                out["ds"] = out["ds"].dt.strftime("%Y-%m-%d %H:%M:%S")
                st.download_button("⬇️ Unduh hasil prediksi & evaluasi (.xlsx)", ke_excel({
                    "Data_Analisis_Looker": out, "Metrik_Kumulatif": gab["metrik"],
                    "Metrik_Per_Jam": gab["metrik_per_jam"], "Perbandingan_Mode": gab["mode"],
                    "Prediksi_per_Jam": gp}), "hasil_prediksi_prophet.xlsx")


# ============================================================================
# TAB REKOMENDASI KUOTA
# ============================================================================
def hitung_kuota(basis_prediksi: bool):
    if basis_prediksi:
        hp_ = st.session_state["hasil_prediksi"]
        return hitung_rekomendasi_kuota(granular_prediksi(hp_["gab"]["looker"]), "Jumlah_Pasien_Prediksi",
                                        batas_padat, batas_sepi, tambahan_sedang)
    return hitung_rekomendasi_kuota(gran_aktual, "Jumlah_Pasien_Aktual", batas_padat, batas_sepi, tambahan_sedang)


with tab_kuota:
    if not ada_data:
        butuh_data()
    else:
        ada_prediksi = "hasil_prediksi" in st.session_state and not st.session_state["hasil_prediksi"]["gab"]["looker"].empty
        opsi_basis = ["Data aktual historis (sesuai skripsi)"]
        if ada_prediksi:
            opsi_basis.append("Hasil prediksi Prophet (opsional)")
        basis = st.radio("Basis perhitungan kuota", opsi_basis, horizontal=True)
        if not ada_prediksi:
            st.caption("Jalankan prediksi di tab Prophet untuk membuka basis kuota berbasis prediksi.")
        kuota = hitung_kuota(basis.startswith("Hasil"))
        tabel = kuota["tabel"]

        c1, c2 = st.columns(2)
        poli_k = c1.selectbox("Poli", sorted(tabel["Poli"].unique()))
        hari_opsi = [h for h in C.URUTAN_HARI if h in set(tabel[tabel["Poli"] == poli_k]["Nama_Hari"])]
        hari_k = c2.selectbox("Hari", hari_opsi)
        t = tabel[(tabel["Poli"] == poli_k) & (tabel["Nama_Hari"] == hari_k)].copy()

        fig = go.Figure()
        fig.add_bar(x=t["Jam"].map(jam_label), y=t["Rata2_Kunjungan"], name="Rata-rata kunjungan",
                    marker_color=WARNA_AKTUAL)
        fig.add_bar(x=t["Jam"].map(jam_label), y=t["Rekomendasi_Kuota_Maksimal"], name="Rekomendasi kuota maks.",
                    marker_color=WARNA_PREDIKSI)
        fig.add_scatter(x=t["Jam"].map(jam_label), y=t["Kuota_Ideal_per_Jam"], name="Kuota ideal / jam",
                        mode="lines", line=dict(color="#555", dash="dash"))
        fig.update_layout(template="plotly_white", barmode="group", yaxis_title="Pasien",
                          title=f"Poli {poli_k} — {hari_k}")
        st.plotly_chart(fig, width="stretch")

        st.dataframe(style_kategori(t.drop(columns=["Saran_Operasional"])), hide_index=True, width="stretch")
        st.markdown("**Saran operasional**")
        for _, r in t.iterrows():
            ikon = {"Padat": "🔴", "Sepi": "🔵", "Sedang": "🟡"}[r["Kategori_Beban"]]
            st.markdown(f"{ikon} {r['Saran_Operasional']}")

        st.subheader(f"Matriks kuota maksimal — Poli {poli_k}")
        mat = (tabel[tabel["Poli"] == poli_k]
               .pivot(index="Nama_Hari", columns="Jam", values="Rekomendasi_Kuota_Maksimal")
               .reindex([h for h in C.URUTAN_HARI if h in set(tabel[tabel["Poli"] == poli_k]["Nama_Hari"])]))
        mat.columns = [jam_label(c) for c in mat.columns]
        st.dataframe(mat, width="stretch")

        with st.expander("Ringkasan per Poli, Hari, dan Jam"):
            st.markdown("Per Poli"); st.dataframe(kuota["per_poli"], hide_index=True, width="stretch")
            st.markdown("Per Hari"); st.dataframe(kuota["per_hari"], hide_index=True, width="stretch")
            st.markdown("Per Jam"); st.dataframe(kuota["per_jam"], hide_index=True, width="stretch")

        st.download_button("⬇️ Unduh rekomendasi kuota (.xlsx)", ke_excel({
            "Rekomendasi_Kuota": tabel, "Ringkasan_per_Poli": kuota["per_poli"],
            "Ringkasan_per_Hari": kuota["per_hari"], "Ringkasan_per_Jam": kuota["per_jam"]}),
            "Rekomendasi_Kuota_Kunjungan_Pasien.xlsx")


# ============================================================================
# TAB RINGKASAN KEPUTUSAN
# ============================================================================
with tab_ringkas:
    if not ada_data:
        butuh_data()
    else:
        harian_total = gran_aktual.groupby("Tanggal")["Jumlah_Pasien_Aktual"].sum()
        kuota_akt = hitung_rekomendasi_kuota(gran_aktual, "Jumlah_Pasien_Aktual",
                                             batas_padat, batas_sepi, tambahan_sedang)
        rj_all = rata_rata_per_jam_benar(gran_aktual, "Jumlah_Pasien_Aktual")
        jam_puncak = int(rj_all.sort_values("Rata_Rata_Pasien", ascending=False).iloc[0]["Jam"])
        hari_puncak = kuota_akt["per_hari"].sort_values("Rata2_per_Hari", ascending=False).iloc[0]
        poli_puncak = kuota_akt["per_poli"].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total kunjungan (jam operasional)", f"{int(gran_aktual['Jumlah_Pasien_Aktual'].sum()):,}")
        k2.metric("Rata-rata kunjungan / hari", f"{harian_total.mean():.1f}")
        k3.metric("Jam tersibuk", jam_label(jam_puncak))
        k4.metric("Hari tersibuk", f"{hari_puncak['Nama_Hari']}")

        hp = st.session_state.get("hasil_prediksi")
        if hp is not None and not hp["gab"]["looker"].empty:
            gp = granular_prediksi(hp["gab"]["looker"])
            if not gp.empty:
                rata_pred = gp.groupby("Tanggal")["Jumlah_Pasien_Prediksi"].sum().mean()
                selisih = (rata_pred - harian_total.mean()) / harian_total.mean() * 100
                st.success(f"**Prediksi {gp['Tanggal'].min()} s.d. {gp['Tanggal'].max()}**: rata-rata "
                           f"{rata_pred:.1f} kunjungan/hari ({selisih:+.1f}% dibanding rata-rata historis).")
        else:
            st.info("Prediksi belum dijalankan. Buka tab **Prediksi (Prophet)** untuk melengkapi ringkasan ini.")

        st.subheader("Rekomendasi utama per Poli (basis data aktual)")
        tabel = kuota_akt["tabel"]
        baris = []
        for poli, d in tabel.groupby("Poli"):
            padat = d[d["Kategori_Beban"] == "Padat"]
            sepi = d[d["Kategori_Beban"] == "Sepi"]
            jam_padat = ", ".join(jam_label(j) for j in padat["Jam"].value_counts().head(3).index) or "-"
            jam_sepi = ", ".join(jam_label(j) for j in sepi["Jam"].value_counts().head(3).index) or "-"
            puncak = d.sort_values("Rekomendasi_Kuota_Maksimal", ascending=False).iloc[0]
            baris.append({"Poli": poli, "Jam paling sering PADAT": jam_padat,
                          "Jam paling sering SEPI (kandidat pengalihan)": jam_sepi,
                          "Kuota maks. tertinggi": f"{puncak['Rekomendasi_Kuota_Maksimal']} pasien "
                                                   f"({puncak['Nama_Hari']} {jam_label(puncak['Jam'])})"})
        st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
        st.caption(f"Poli dengan beban tertinggi: **{poli_puncak['Poli']}** "
                   f"(rata-rata {poli_puncak['Rata2_per_Hari']:.1f} kunjungan/hari). "
                   "Detail per hari & jam ada di tab Rekomendasi Kuota.")


# ============================================================================
# TAB TENTANG
# ============================================================================
with tab_tentang:
    st.markdown("""
### Arsitektur DSS

| Komponen DSS | Implementasi pada sistem ini |
|---|---|
| **Manajemen data** | Unggah data mentah/dataset akhir → filter Rawat Jalan → konversi datetime → remapping Kluster→Poli → penambahan kolom Hari (`dss/preprocessing.py`) |
| **Manajemen model** | Analisis deskriptif (`dss/analysis.py`) dan peramalan time series Facebook Prophet dengan pemilihan mode additive/multiplicative via cross-validation (`dss/forecasting.py`) |
| **Basis aturan/pengetahuan** | Aturan kategori beban jam (Padat > 1,2; Sepi < 0,8) dan rumus kuota maksimal (`dss/quota.py`) |
| **Antarmuka pengguna** | Dashboard interaktif Streamlit: filter, grafik, tabel, saran operasional, unduh Excel (`app.py`) |

### Alur keputusan
`Data kunjungan` → `Preprocessing` → `Analisis historis` → `Prediksi Prophet (3 bulan)` → `Kategori beban jam` → `Rekomendasi kuota per Poli/Hari/Jam` → `Saran operasional`

### Catatan metodologi
- Jumlah kunjungan per jam dihitung hanya pada jam yang memiliki minimal satu kunjungan (jam tanpa kunjungan tidak dihitung nol), sama dengan skrip skripsi.
- Kluster dalam satu Poli dijumlahkan dulu per tanggal & jam sebelum dirata-ratakan.
- Jam, hari Minggu, dan tanggal libur nasional yang tidak pernah ada kunjungan historis dikecualikan dari prediksi.
- Rekomendasi kuota default memakai data aktual historis; basis prediksi tersedia sebagai opsi tambahan.
""")
