"""
Analisis Kesalahan (Error Analysis) & Feature Importance
Proyek Akhir ML - Bank Marketing Dataset

Prasyarat: model_rbf_bank_marketing.py sudah dijalankan.
Cara pakai:
    python analisis_kesalahan_fi.py

Output (reports/analisis/):
    feature_importance_<varian>.csv     -> Koefisien & Odds Ratio Logistic Regression
    feature_importance_<varian>.png     -> Grafik Top 15 fitur pendorong 'yes' dan 'no'
    error_ringkasan_segmen_<varian>.csv -> Perbandingan profil TP, TN, FP, FN (mean/median numerik)
    error_kategori_<varian>.csv         -> Distribusi segmen kesalahan pada fitur kategorik utama
    error_kasus_ekstrem_<varian>.csv    -> Sampel False Positive & False Negative dengan keyakinan tertinggi
    kesepakatan_model_<varian>.csv      -> Perbandingan prediksi RBFNetwork vs LogisticRegression
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

# Impor kelas RBFNetwork agar joblib bisa memuat model_RBFNetwork.joblib
from model_rbf_bank_marketing import RBFNetwork  # noqa: F401

# ---------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------
PROC_DIR = Path("data/processed")
MODEL_DIR = Path("reports/model")
OUT_DIR = Path("reports/analisis")
VARIAN_LIST = ["tanpa_duration", "dengan_duration"]


def muat_threshold(varian: str, model_name: str) -> float:
    """Ambil nilai threshold hasil tuning dari hasil_metrik.csv."""
    df_m = pd.read_csv(MODEL_DIR / "hasil_metrik.csv")
    sub = df_m[
        (df_m["varian"] == varian)
        & (df_m["model"] == model_name)
        & (df_m["threshold"].str.startswith("thr_tuning="))
    ]
    thr_str = sub["threshold"].iloc[0].split("=")[1]
    return float(thr_str)


def analisis_feature_importance(varian: str, model_lr, feature_names: list[str]):
    """Ekstrak koefisien dan Odds Ratio dari Logistic Regression."""
    coef = model_lr.coef_[0]
    df_fi = pd.DataFrame({
        "fitur": feature_names,
        "koefisien": coef,
        "abs_koefisien": np.abs(coef),
        "odds_ratio": np.exp(coef),
        "arah": np.where(coef >= 0, "Mendorong YES (+)", "Mendorong NO (-)")
    }).sort_values("abs_koefisien", ascending=False)

    df_fi.to_csv(OUT_DIR / f"feature_importance_{varian}.csv", index=False)

    # Plot Top 15 Fitur Paling Berpengaruh
    top15 = df_fi.head(15).iloc[::-1]
    warna = ["#2e7d32" if c >= 0 else "#c62828" for c in top15["koefisien"]]

    plt.figure(figsize=(10, 6))
    plt.barh(top15["fitur"], top15["koefisien"], color=warna)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title(f"Top 15 Feature Importance - Logistic Regression ({varian})")
    plt.xlabel("Koefisien Log-Odds (Hijau = Positif/Yes, Merah = Negatif/No)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"feature_importance_{varian}.png", dpi=150)
    plt.close()

    print(f"\n[Feature Importance - {varian}] Top 10 Fitur Terkuat:")
    print(df_fi[["fitur", "koefisien", "odds_ratio", "arah"]].head(10).to_string(index=False))


def analisis_error_model(varian: str, model_name: str, proba: np.ndarray, thr: float, df_raw: pd.DataFrame):
    """Kelompokkan data uji ke dalam TP, TN, FP, FN dan analisis karakteristiknya."""
    y_true = np.load(PROC_DIR / "tanpa_duration" / "y_test.npy")
    y_pred = (proba >= thr).astype(int)

    hasil = df_raw.copy()
    hasil["y_true"] = y_true
    hasil["proba_yes"] = proba
    hasil["y_pred"] = y_pred

    kondisi = [
        (hasil["y_true"] == 1) & (hasil["y_pred"] == 1),
        (hasil["y_true"] == 0) & (hasil["y_pred"] == 0),
        (hasil["y_true"] == 0) & (hasil["y_pred"] == 1),
        (hasil["y_true"] == 1) & (hasil["y_pred"] == 0),
    ]
    label = ["TP (Benar Yes)", "TN (Benar No)", "FP (False Alarm)", "FN (Terlewat)"]
    hasil["segmen"] = np.select(kondisi, label, default="Unknown")

    # 1. Ringkasan fitur numerik per segmen TP/TN/FP/FN
    kolom_num = [c for c in ["age", "balance", "day", "duration", "campaign", "pdays", "previous"] if c in hasil.columns]
    ringkasan_num = hasil.groupby("segmen")[kolom_num].agg(["count", "mean", "median"]).round(2)
    ringkasan_num.to_csv(OUT_DIR / f"error_numerik_{varian}_{model_name}.csv")

    print(f"\n[Error Analysis - {varian} | {model_name} (thr={thr:.3f})]")
    print("Jumlah per segmen:")
    print(hasil["segmen"].value_counts().to_string())
    print("\nRata-rata Fitur Numerik per Segmen:")
    print(hasil.groupby("segmen")[kolom_num].mean().round(2).to_string())

    # 2. Proporsi kesalahan pada fitur kategorik penting
    kolom_kat = [c for c in ["job", "marital", "education", "housing", "loan", "contact", "month", "poutcome"] if c in hasil.columns]
    daftar_kat = []
    for k in kolom_kat:
        ct = pd.crosstab(hasil[k], hasil["segmen"], normalize="index").round(4) * 100
        ct.insert(0, "fitur", k)
        ct.insert(1, "kategori", ct.index)
        daftar_kat.append(ct.reset_index(drop=True))
    pd.concat(daftar_kat, ignore_index=True).to_csv(
        OUT_DIR / f"error_kategorik_{varian}_{model_name}.csv", index=False
    )

    # 3. Ekstrak 15 kasus paling ekstrem (FP probabilitas tertinggi & FN probabilitas terendah)
    fp_ekstrem = hasil[hasil["segmen"] == "FP (False Alarm)"].sort_values("proba_yes", ascending=False).head(15)
    fn_ekstrem = hasil[hasil["segmen"] == "FN (Terlewat)"].sort_values("proba_yes", ascending=True).head(15)
    ekstrem = pd.concat([fp_ekstrem, fn_ekstrem], ignore_index=True)
    ekstrem.to_csv(OUT_DIR / f"error_kasus_ekstrem_{varian}_{model_name}.csv", index=False)

    return hasil


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_raw = pd.read_csv(PROC_DIR / "test_raw.csv")

    for varian in VARIAN_LIST:
        print("\n" + "=" * 75)
        print(f"MENJALANKAN ANALISIS UNTUK VARIAN: {varian}")
        print("=" * 75)

        d = PROC_DIR / varian
        X_te = np.load(d / "X_test.npy")
        with open(d / "feature_names.txt", "r", encoding="utf-8") as f:
            feature_names = [line.strip() for line in f if line.strip()]

        # Muat model yang sudah dilatih
        lr_model = joblib.load(MODEL_DIR / varian / "model_LogisticRegression.joblib")
        rbf_model = joblib.load(MODEL_DIR / varian / "model_RBFNetwork.joblib")

        # 1. Feature Importance (dari Logistic Regression)
        analisis_feature_importance(varian, lr_model, feature_names)

        # 2. Error Analysis untuk kedua model menggunakan threshold optimal masing-masing
        thr_lr = muat_threshold(varian, "LogisticRegression")
        thr_rbf = muat_threshold(varian, "RBFNetwork")

        proba_lr = lr_model.predict_proba(X_te)[:, 1]
        proba_rbf = rbf_model.predict_proba(X_te)[:, 1]

        res_lr = analisis_error_model(varian, "LogisticRegression", proba_lr, thr_lr, test_raw)
        res_rbf = analisis_error_model(varian, "RBFNetwork", proba_rbf, thr_rbf, test_raw)

        # 3. Perbandingan Kesepakatan Prediksi RBFNetwork vs LogisticRegression
        banding = pd.crosstab(
            res_lr["segmen"], res_rbf["segmen"],
            rownames=["LogisticRegression"], colnames=["RBFNetwork"]
        )
        banding.to_csv(OUT_DIR / f"kesepakatan_model_{varian}.csv")
        print(f"\n[Matriks Kesepakatan Prediksi - {varian}] (LR vs RBF):")
        print(banding.to_string())

    print("\nSelesai! Semua tabel dan grafik tersimpan di folder: reports/analisis/")


if __name__ == "__main__":
    main()