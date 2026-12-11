"""
Step Akhir: Simulasi Dampak Bisnis (Lift & Ensemble) + Pengemasan Artefak Reproducibility
Proyek Akhir ML - Bank Marketing Dataset

Prasyarat: model_rbf_bank_marketing.py dan analisis_kesalahan_fi.py sudah dijalankan.
Cara pakai:
    python evaluasi_bisnis_final.py
"""

from pathlib import Path
import importlib.metadata
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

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
    """Ambil nilai threshold optimal dari hasil_metrik.csv."""
    df_m = pd.read_csv(MODEL_DIR / "hasil_metrik.csv")
    sub = df_m[
        (df_m["varian"] == varian)
        & (df_m["model"] == model_name)
        & (df_m["threshold"].str.startswith("thr_tuning="))
    ]
    return float(sub["threshold"].iloc[0].split("=")[1])


def hitung_tabel_lift(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Menghitung Cumulative Gains & Lift per Decile (10% - 100% nasabah teratas)."""
    df = pd.DataFrame({"y": y_true, "proba": proba}).sort_values("proba", ascending=False).reset_index(drop=True)
    total_nasabah = len(df)
    total_yes = df["y"].sum()
    baseline_rate = total_yes / total_nasabah

    df["decile"] = pd.qcut(df.index, q=n_bins, labels=[f"Top {(i + 1) * 10}%" for i in range(n_bins)])
    rows = []
    cum_nasabah = 0
    cum_yes = 0

    for dec in [f"Top {(i + 1) * 10}%" for i in range(n_bins)]:
        sub = df[df["decile"] == dec]
        n_bin = len(sub)
        yes_bin = int(sub["y"].sum())
        cum_nasabah += n_bin
        cum_yes += yes_bin

        persen_panggilan = (cum_nasabah / total_nasabah) * 100
        cumulative_gain = (cum_yes / total_yes) * 100
        conv_rate_kumulatif = (cum_yes / cum_nasabah) * 100
        lift = (cum_yes / cum_nasabah) / baseline_rate

        rows.append({
            "segmen_prioritas": dec,
            "jumlah_dihubungi_kumulatif": cum_nasabah,
            "persen_populasi_dihubungi": round(persen_panggilan, 1),
            "nasabah_yes_tertangkap": cum_yes,
            "cumulative_gain_persen": round(cumulative_gain, 2),
            "conversion_rate_persen": round(conv_rate_kumulatif, 2),
            "lift_vs_acak": round(lift, 2),
        })

    return pd.DataFrame(rows)


def evaluasi_ringkas(nama: str, y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    """Hitung metrik klasifikasi & efisiensi kampanye untuk satu model/ensemble."""
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    total = len(y_true)
    total_panggilan = tp + fp
    hemat_panggilan_persen = (1 - (total_panggilan / total)) * 100
    efisiensi_konversi = (tp / total_panggilan * 100) if total_panggilan > 0 else 0.0

    return {
        "model": nama,
        "threshold": round(thr, 3),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "total_panggilan": int(total_panggilan),
        "hemat_panggilan_persen": round(hemat_panggilan_persen, 2),
        "conversion_rate_prediksi_persen": round(efisiensi_konversi, 2),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def buat_artefak_reproducibility():
    """Membuat requirements.txt dan README.md di root proyek."""
    paket = ["numpy", "pandas", "scikit-learn", "matplotlib", "joblib"]
    lines_req = []
    for p in paket:
        try:
            ver = importlib.metadata.version(p)
            lines_req.append(f"{p}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            lines_req.append(p)
    Path("requirements.txt").write_text("\n".join(lines_req) + "\n", encoding="utf-8")

    readme_lines = [
        "# Proyek Akhir Machine Learning: Prediksi Berlangganan Deposito Berjangka",
        "",
        "Perbandingan kinerja RBF Network (K-Means + aktivasi Gaussian + Logistic Regression)",
        "dengan Logistic Regression sebagai baseline pada UCI Bank Marketing Dataset.",
        "",
        "## Struktur Direktori",
        "- data/raw/ : Dataset mentah UCI Bank Marketing (bank-full.csv)",
        "- data/processed/ : Hasil split 80:20 dan fitur tertransformasi",
        "- reports/eda/ : Grafik dan tabel Exploratory Data Analysis",
        "- reports/model/ : Hasil CV, metrik evaluasi, kurva ROC-PR, confusion matrix, dan model .joblib",
        "- reports/analisis/ : Feature importance, error analysis, dan simulasi lift bisnis",
        "",
        "## Urutan Eksekusi Pipeline",
        "1. python download_bank_marketing.py",
        "2. python eda_bank_marketing.py",
        "3. python preprocessing_bank_marketing.py",
        "4. python model_rbf_bank_marketing.py",
        "5. python analisis_kesalahan_fi.py",
        "6. python evaluasi_bisnis_final.py",
    ]
    Path("README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for varian in VARIAN_LIST:
        print("\n" + "=" * 75)
        print(f"SIMULASI DAMPAK BISNIS & ENSEMBLE - VARIAN: {varian}")
        print("=" * 75)

        d = PROC_DIR / varian
        X_te = np.load(d / "X_test.npy")
        y_te = np.load(d / "y_test.npy")

        lr_model = joblib.load(MODEL_DIR / varian / "model_LogisticRegression.joblib")
        rbf_model = joblib.load(MODEL_DIR / varian / "model_RBFNetwork.joblib")

        proba_lr = lr_model.predict_proba(X_te)[:, 1]
        proba_rbf = rbf_model.predict_proba(X_te)[:, 1]
        proba_ens = 0.5 * proba_lr + 0.5 * proba_rbf

        thr_lr = muat_threshold(varian, "LogisticRegression")
        thr_rbf = muat_threshold(varian, "RBFNetwork")
        thr_ens = 0.5 * (thr_lr + thr_rbf)

        ringkasan = pd.DataFrame([
            evaluasi_ringkas("LogisticRegression", y_te, proba_lr, thr_lr),
            evaluasi_ringkas("RBFNetwork", y_te, proba_rbf, thr_rbf),
            evaluasi_ringkas("Ensemble (LR + RBF)", y_te, proba_ens, thr_ens),
        ])
        ringkasan.to_csv(OUT_DIR / f"perbandingan_ensemble_{varian}.csv", index=False)
        print("\n[Perbandingan Efisiensi Panggilan & Ensemble]")
        print(ringkasan.to_string(index=False))

        lift_lr = hitung_tabel_lift(y_te, proba_lr)
        lift_rbf = hitung_tabel_lift(y_te, proba_rbf)
        lift_ens = hitung_tabel_lift(y_te, proba_ens)

        lift_lr.to_csv(OUT_DIR / f"simulasi_lift_{varian}_LR.csv", index=False)
        lift_ens.to_csv(OUT_DIR / f"simulasi_lift_{varian}_Ensemble.csv", index=False)

        print(f"\n[Simulasi Cumulative Gains & Lift - LogisticRegression ({varian})]")
        print(lift_lr.to_string(index=False))

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        x_persen = lift_lr["persen_populasi_dihubungi"]

        ax[0].plot(x_persen, lift_lr["cumulative_gain_persen"], marker="o", label="Logistic Regression")
        ax[0].plot(x_persen, lift_rbf["cumulative_gain_persen"], marker="s", label="RBF Network")
        ax[0].plot(x_persen, lift_ens["cumulative_gain_persen"], marker="^", label="Ensemble (LR + RBF)")
        ax[0].plot([0, 100], [0, 100], "k--", lw=1, label="Panggilan Acak (Baseline)")
        ax[0].set(
            title=f"Cumulative Gains Curve ({varian})",
            xlabel="% Populasi Nasabah Dihubungi",
            ylabel="% Total Nasabah 'Yes' Tertangkap",
        )
        ax[0].grid(True, alpha=0.3)
        ax[0].legend()

        ax[1].plot(x_persen, lift_lr["lift_vs_acak"], marker="o", label="Logistic Regression")
        ax[1].plot(x_persen, lift_rbf["lift_vs_acak"], marker="s", label="RBF Network")
        ax[1].plot(x_persen, lift_ens["lift_vs_acak"], marker="^", label="Ensemble (LR + RBF)")
        ax[1].axhline(1.0, color="k", linestyle="--", lw=1, label="Baseline Acak (Lift = 1.0x)")
        ax[1].set(
            title=f"Lift Chart per Decile ({varian})",
            xlabel="% Populasi Nasabah Dihubungi",
            ylabel="Lift (Kelipatan vs Acak)",
        )
        ax[1].grid(True, alpha=0.3)
        ax[1].legend()

        plt.tight_layout()
        plt.savefig(OUT_DIR / f"kurva_lift_{varian}.png", dpi=150)
        plt.close()

    buat_artefak_reproducibility()
    print("\n" + "=" * 75)
    print("STEP AKHIR SELESAI!")
    print("Artefak dibuat: requirements.txt, README.md, dan grafik/tabel Lift di reports/analisis/")
    print("=" * 75)


if __name__ == "__main__":
    main()