"""
Analisis & prediksi kunjungan dengan Facebook Prophet.
Konfigurasi identik dengan skrip skripsi (lihat dss/config.py).
"""
import logging

import holidays as pyholidays
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .analysis import deret_kluster
from .config import (CV_PARAMS, DAILY_CUSTOM, MIN_DATA_UNTUK_CV, PETA_HARI, PROPHET_PARAMS,
                     TANGGAL_LIBUR_MINIMAL_SAMPAI, TERJEMAHAN_LIBUR)

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def ke_bahasa_indonesia(nama):
    if nama is None:
        return nama
    low = str(nama).lower()
    for kunci, terjemahan in TERJEMAHAN_LIBUR.items():
        if kunci in low:
            return terjemahan
    return nama


def bangun_libur(tanggal_mulai, tanggal_selesai):
    """Return (holidays_df, tanggal_libur_set, daftar_libur[(tgl, nama)])."""
    tahun = range(tanggal_mulai.year, tanggal_selesai.year + 1)
    try:
        libur = pyholidays.Indonesia(years=tahun, language="id")
    except (TypeError, NotImplementedError):
        libur = pyholidays.Indonesia(years=tahun)
    tgl_list, nama_list = [], []
    for tgl, nama in libur.items():
        ts = pd.Timestamp(tgl)
        if tanggal_mulai <= ts <= tanggal_selesai:
            tgl_list.append(ts)
            nama_list.append(ke_bahasa_indonesia(nama))
    holidays_df = pd.DataFrame({"holiday": "libur_nasional", "ds": tgl_list,
                                "lower_window": 0, "upper_window": 0})
    return holidays_df, pd.to_datetime(tgl_list).normalize(), sorted(zip(tgl_list, nama_list))


def buat_model(mode, holidays_df):
    model = Prophet(seasonality_mode=mode, holidays=holidays_df, **PROPHET_PARAMS)
    model.add_seasonality(**DAILY_CUSTOM)
    return model


def _cv(model, **kw):
    try:
        return cross_validation(model, parallel=None, disable_tqdm=True, **CV_PARAMS)
    except TypeError:
        return cross_validation(model, parallel=None, **CV_PARAMS)


def pilih_mode_terbaik(df_prophet, holidays_df, log):
    hasil = {}
    for mode in ["additive", "multiplicative"]:
        try:
            m = buat_model(mode, holidays_df)
            m.fit(df_prophet)
            df_cv = _cv(m)
            df_cv["yhat"] = df_cv["yhat"].clip(lower=0)
            rmse = float(np.sqrt(mean_squared_error(df_cv["y"], df_cv["yhat"])))
            mae = float(mean_absolute_error(df_cv["y"], df_cv["yhat"]))
            hasil[mode] = {"rmse": rmse, "mae": mae, "df_cv": df_cv}
            log.append(f"[{mode}] MAE={mae:.3f} | RMSE={rmse:.3f}")
        except Exception as e:  # noqa: BLE001
            log.append(f"[{mode}] gagal dievaluasi ({e})")
    if not hasil:
        log.append("Kedua mode gagal dievaluasi, memakai additive.")
        return "additive", None, None
    terpilih = min(hasil, key=lambda k: hasil[k]["rmse"])
    catatan = {
        "Mode_Terpilih": terpilih,
        "RMSE_additive": hasil.get("additive", {}).get("rmse", np.nan),
        "RMSE_multiplicative": hasil.get("multiplicative", {}).get("rmse", np.nan),
        "MAE_additive": hasil.get("additive", {}).get("mae", np.nan),
        "MAE_multiplicative": hasil.get("multiplicative", {}).get("mae", np.nan),
    }
    log.append(f"Mode terpilih: '{terpilih}'")
    return terpilih, hasil[terpilih], catatan


def proses_kluster(df_subset, kluster, poli, tanggal_mulai, mode_seasonality,
                   horizon_bulan, jam_mulai, jam_selesai):
    """
    Pipeline per kluster (setara satu iterasi loop di skrip Prophet).

    mode_seasonality: 'auto' (cross-validation memilih additive/multiplicative),
                      'additive', atau 'multiplicative' (cepat, tanpa CV).
    """
    log = []
    out = {"kluster": kluster, "poli": poli, "status": "ok", "log": log}

    df_prophet = deret_kluster(df_subset, kluster, poli, jam_mulai, jam_selesai)
    if df_prophet.empty or len(df_prophet) < 2:
        out["status"] = "skip"
        log.append("Data kosong/terlalu sedikit. Dilewati.")
        return out

    tanggal_selesai = max(pd.Timestamp(TANGGAL_LIBUR_MINIMAL_SAMPAI),
                          df_prophet["ds"].max() + pd.DateOffset(months=horizon_bulan))
    holidays_df, libur_set, _ = bangun_libur(tanggal_mulai, tanggal_selesai)

    # --- ketersediaan jam / Minggu / libur (aturan pengecualian skrip asli) ---
    sub_valid = df_subset[(df_subset["Kluster"] == kluster) & (df_subset["Poli"] == poli)]
    sub_valid = sub_valid[sub_valid["Tanggal_Waktu"].dt.hour.between(jam_mulai, jam_selesai)]
    jam_valid = set(df_prophet["ds"].dt.hour.unique())
    dikecualikan = sorted(set(range(jam_mulai, jam_selesai + 1)) - jam_valid)
    log.append(f"Jam tanpa kunjungan historis (dikecualikan dari prediksi): {dikecualikan or 'tidak ada'}")

    df_minggu = sub_valid[sub_valid["Tanggal_Waktu"].dt.day_name() == "Sunday"]
    minggu_ada = not df_minggu.empty
    jam_minggu = set(df_minggu["Tanggal_Waktu"].dt.hour.unique()) if minggu_ada else set()
    log.append("Hari Minggu: " + (f"ada kunjungan pada jam {sorted(jam_minggu)}" if minggu_ada
                                  else "tidak ada kunjungan -> dikecualikan dari prediksi"))

    libur_ada = not sub_valid[sub_valid["Tanggal_Waktu"].dt.normalize().isin(libur_set)].empty
    log.append("Libur nasional: " + ("ada kunjungan historis -> tidak dikecualikan" if libur_ada
                                     else "tidak ada kunjungan -> dikecualikan dari prediksi"))

    # --- pemilihan mode seasonality ---
    mode = "additive" if mode_seasonality == "auto" else mode_seasonality
    mae_cv = rmse_cv = np.nan
    out["pemilihan_mode"] = None
    out["metrik_per_jam"] = pd.DataFrame()
    out["cv_perf"] = pd.DataFrame()

    if mode_seasonality == "auto":
        if len(df_prophet) >= MIN_DATA_UNTUK_CV:
            mode, hasil_cv, catatan = pilih_mode_terbaik(df_prophet, holidays_df, log)
            if hasil_cv is not None:
                mae_cv, rmse_cv = hasil_cv["mae"], hasil_cv["rmse"]
                df_cv = hasil_cv["df_cv"]
                out["pemilihan_mode"] = {"Kluster": kluster, "Poli": poli, **catatan}
                try:
                    perf = performance_metrics(df_cv)
                    out["cv_perf"] = perf.assign(Kluster=kluster, Poli=poli, Mode=mode)
                except Exception as e:  # noqa: BLE001
                    log.append(f"performance_metrics gagal: {e}")
                baris = []
                df_cv = df_cv.assign(Jam_Operasional=df_cv["ds"].dt.hour)
                for jam in range(jam_mulai, jam_selesai + 1):
                    dj = df_cv[df_cv["Jam_Operasional"] == jam]
                    if not dj.empty:
                        baris.append({"Kluster": kluster, "Poli": poli, "Jam": f"Jam {jam:02d}.00",
                                      "MAE": mean_absolute_error(dj["y"], dj["yhat"]),
                                      "RMSE": float(np.sqrt(mean_squared_error(dj["y"], dj["yhat"])))})
                out["metrik_per_jam"] = pd.DataFrame(baris)
        else:
            log.append("Data terlalu sedikit untuk cross-validation; mode default 'additive'.")
    else:
        log.append(f"Mode '{mode}' dipilih manual (cross-validation dilewati).")

    # --- model final ---
    try:
        model = buat_model(mode, holidays_df)
        model.fit(df_prophet)

        fc_hist = model.predict(df_prophet[["ds"]])
        fc_hist["yhat"] = fc_hist["yhat"].clip(lower=0)
        fc_hist["yhat_lower"] = fc_hist["yhat_lower"].clip(lower=0)

        ev = pd.merge(df_prophet[["ds", "y"]], fc_hist[["ds", "yhat"]], on="ds")
        mae_tr = float(mean_absolute_error(ev["y"], ev["yhat"]))
        rmse_tr = float(np.sqrt(mean_squared_error(ev["y"], ev["yhat"])))
        out["metrik"] = {
            "Kluster": kluster, "Poli": poli, "Mode_Seasonality": mode,
            "MAE_Training": mae_tr, "RMSE_Training": rmse_tr,
            "MAE_CrossValidation": mae_cv, "RMSE_CrossValidation": rmse_cv,
            "Selisih_MAE": mae_cv - mae_tr if pd.notna(mae_cv) else np.nan,
            "Selisih_RMSE": rmse_cv - rmse_tr if pd.notna(rmse_cv) else np.nan,
            "Rasio_MAE_CV_vs_Training": mae_cv / mae_tr if pd.notna(mae_cv) and mae_tr > 0 else np.nan,
            "Rasio_RMSE_CV_vs_Training": rmse_cv / rmse_tr if pd.notna(rmse_cv) and rmse_tr > 0 else np.nan,
        }
        out["mode"] = mode
        out["rata_rata_aktual"] = float(df_prophet["y"].mean())

        kolom = ["ds", "trend", "weekly", "daily_custom", "yhat", "yhat_upper", "yhat_lower"]
        if "holidays" in fc_hist.columns:
            kolom.append("holidays")

        def lengkapi(d, status, y=None):
            d = d[kolom].copy()
            d["y"] = y if y is not None else np.nan
            d["Kluster"], d["Poli"], d["Mode_Seasonality"] = kluster, poli, mode
            d["Jam"] = d["ds"].dt.hour
            d["Nama_Hari"] = d["ds"].dt.day_name().map(PETA_HARI)
            d["Status_Data"] = status
            return d

        out["hist"] = lengkapi(fc_hist, "Historis", y=df_prophet["y"].values)

        # pola jam operasional (daily_custom)
        dummy = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=24, freq="h")})
        pj = model.predict(dummy)
        pj = pj[pj["ds"].dt.hour.between(jam_mulai, jam_selesai)]
        out["pola_jam"] = pd.DataFrame({"Jam": pj["ds"].dt.hour.values, "Efek_Pola_Jam": pj["daily_custom"].values})

        # --- prediksi masa depan (aturan pengecualian sama dengan skrip asli) ---
        terakhir = df_prophet["ds"].max()
        batas = terakhir + pd.DateOffset(months=horizon_bulan)
        fut = model.make_future_dataframe(periods=7000, freq="h")
        fut = fut[fut["ds"].dt.hour.between(jam_mulai, jam_selesai)].copy()
        fut = fut[(fut["ds"] > terakhir) & (fut["ds"] <= batas)]
        sebelum = len(fut)
        fut = fut[fut["ds"].dt.hour.isin(jam_valid)]
        minggu = fut["ds"].dt.day_name() == "Sunday"
        if not minggu_ada:
            fut = fut[~minggu]
        else:
            fut = fut[(~minggu) | (minggu & fut["ds"].dt.hour.isin(jam_minggu))]
        if not libur_ada:
            fut = fut[~fut["ds"].dt.normalize().isin(libur_set)]
        log.append(f"Baris prediksi: {sebelum} -> {len(fut)} setelah pengecualian jam/Minggu/libur")

        if fut.empty:
            out["pred"] = pd.DataFrame()
        else:
            fc = model.predict(fut)
            fc["yhat"] = fc["yhat"].clip(lower=0)
            fc["yhat_lower"] = fc["yhat_lower"].clip(lower=0)
            out["pred"] = lengkapi(fc, "Prediksi_Masa_Depan")
        out["tanggal_terakhir_historis"] = terakhir
    except Exception as e:  # noqa: BLE001
        out["status"] = "error"
        log.append(f"Gagal memproses model: {e}")
    return out


def gabungkan_hasil(daftar_hasil: list) -> dict:
    """Gabungkan hasil per-kluster menjadi tabel-tabel ekspor."""
    ok = [h for h in daftar_hasil if h["status"] == "ok"]
    hist = [h["hist"] for h in ok]
    pred = [h["pred"] for h in ok if len(h.get("pred", [])) > 0]
    df_all = pd.concat(hist + pred, ignore_index=True) if hist else pd.DataFrame()
    cv_perf = [h["cv_perf"] for h in ok if len(h["cv_perf"]) > 0]
    return {
        "looker": df_all,
        "metrik": pd.DataFrame([h["metrik"] for h in ok]),
        "metrik_per_jam": pd.concat([h["metrik_per_jam"] for h in ok], ignore_index=True)
        if any(len(h["metrik_per_jam"]) for h in ok) else pd.DataFrame(),
        "mode": pd.DataFrame([h["pemilihan_mode"] for h in ok if h["pemilihan_mode"]]),
        "cv_perf": pd.concat(cv_perf, ignore_index=True) if cv_perf else pd.DataFrame(),
    }


def granular_prediksi(df_all: pd.DataFrame) -> pd.DataFrame:
    """Setara sheet 'Prediksi_per_Jam' (format sama dengan granular aktual)."""
    p = df_all[df_all["Status_Data"] == "Prediksi_Masa_Depan"]
    return pd.DataFrame({
        "Tanggal": p["ds"].dt.date.astype(str),
        "Jam": p["Jam"], "Nama_Hari": p["Nama_Hari"],
        "Kluster": p["Kluster"], "Poli": p["Poli"],
        "Jumlah_Pasien_Prediksi": p["yhat"],
    }).dropna(subset=["Jumlah_Pasien_Prediksi"]).reset_index(drop=True)
