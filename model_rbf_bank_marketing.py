"""
Pemodelan Bank Marketing: RBF Network (metode utama) vs Logistic Regression (baseline)

Prasyarat: preprocessing_bank_marketing.py sudah dijalankan (folder data/processed/).

Cara pakai:
    python -m pip install scikit-learn joblib matplotlib pandas numpy
    python model_rbf_bank_marketing.py

Hasil (reports/model/):
    hasil_metrik.csv                   -> tabel metrik semua model & varian
    <varian>/cv_<model>.csv            -> hasil tuning (ruang pencarian + skor CV)
    <varian>/kurva_roc_pr.png          -> kurva ROC & Precision-Recall (data uji)
    <varian>/confusion_matrix.png      -> confusion matrix (threshold hasil tuning)
    <varian>/model_<nama>.joblib       -> model terbaik

Prinsip:
  * Tuning hiperparameter HANYA dengan stratified CV di data latih.
  * Threshold keputusan dipilih dari prediksi out-of-fold data latih (bukan data uji).
  * Data uji dipakai SATU KALI untuk evaluasi akhir.

RBF Network yang dibuat di sini (ditulis sendiri, bukan dari pustaka siap pakai):
  Lapisan 1 (pusat)   : MiniBatch K-Means -> pusat RBF (lebih cepat dari K-Means penuh)
  Lapisan 2 (hidden)  : phi_j(x) = exp(-gamma * ||x - c_j||^2)
  Lapisan 3 (keluaran): Logistic Regression di atas fitur phi(x)
"""

import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict)
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------
RANDOM_STATE = 42
PROC_DIR = Path("data/processed")
OUT_DIR = Path("reports/model")
VARIAN = ["tanpa_duration", "dengan_duration"]   # model utama = tanpa_duration
CV_FOLDS = 5
SCORING = "average_precision"                    # PR-AUC, cocok untuk data tidak seimbang
SEARCH = "grid"                                  # "grid" = semua kombinasi diuji (putaran 2)
N_ITER = 20                                      # jumlah kombinasi bila SEARCH="random"
N_JOBS = -1

RUANG_LR = {"C": [0.01, 0.1, 1, 10, 100]}
# Putaran 3 (final): putaran 2 memilih n_centers=200, gamma=0.05, C=100, ketiganya di tepi atas grid.
# Ruang digeser ke atas dan titik terbaik putaran 2 tetap disertakan sebagai jangkar.
RUANG_RBF = {
    "n_centers": [200, 400],
    "gamma": [0.05, 0.1],
    "C": [100, 1000],
}


# ---------------------------------------------------------------
# RBF NETWORK (ditulis sendiri, kompatibel dengan scikit-learn)
# ---------------------------------------------------------------
class RBFNetwork(ClassifierMixin, BaseEstimator):
    def __init__(self, n_centers=50, gamma=0.01, C=1.0,
                 class_weight="balanced", max_iter=2000, random_state=42):
        self.n_centers = n_centers
        self.gamma = gamma
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state

    def _phi(self, X):
        """Aktivasi Gaussian: exp(-gamma * jarak_kuadrat ke tiap pusat)."""
        d2 = euclidean_distances(X, self.centers_, squared=True)
        return np.exp(-self.gamma * d2)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        km = MiniBatchKMeans(n_clusters=self.n_centers, batch_size=2048, n_init=1,
                             random_state=self.random_state).fit(X)
        self.centers_ = km.cluster_centers_
        self.out_ = LogisticRegression(C=self.C, class_weight=self.class_weight,
                                       max_iter=self.max_iter).fit(self._phi(X), y)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["centers_", "out_"])
        return self.out_.predict_proba(self._phi(check_array(X)))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ---------------------------------------------------------------
# FUNGSI BANTU
# ---------------------------------------------------------------
def tuning(nama, estimator, ruang, X, y, folder):
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_kombinasi = int(np.prod([len(v) for v in ruang.values()]))
    if SEARCH == "random" and n_kombinasi > N_ITER:
        cari = RandomizedSearchCV(estimator, ruang, n_iter=N_ITER, scoring=SCORING,
                                  cv=cv, n_jobs=N_JOBS, random_state=RANDOM_STATE,
                                  return_train_score=True)
        jenis = f"RandomizedSearch ({N_ITER} dari {n_kombinasi} kombinasi)"
    else:
        cari = GridSearchCV(estimator, ruang, scoring=SCORING, cv=cv,
                            n_jobs=N_JOBS, return_train_score=True)
        jenis = f"GridSearch ({n_kombinasi} kombinasi)"

    t0 = time.time()
    cari.fit(X, y)
    print(f"    [{nama}] {jenis} x {CV_FOLDS}-fold selesai {time.time() - t0:.0f} detik")
    print(f"    [{nama}] parameter terbaik: {cari.best_params_}")
    print(f"    [{nama}] PR-AUC CV terbaik: {cari.best_score_:.4f}")

    hasil = pd.DataFrame(cari.cv_results_)
    kolom = [c for c in hasil.columns if c.startswith("param_")] + [
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"]
    hasil = hasil[kolom].sort_values("rank_test_score")
    hasil.to_csv(folder / f"cv_{nama}.csv", index=False)
    return cari.best_estimator_, cari.best_params_, cari.best_score_, cv


def pilih_threshold(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def metrik(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    semua = []

    for varian in VARIAN:
        print("\n" + "=" * 70)
        print(f"VARIAN: {varian}")
        print("=" * 70)
        d = PROC_DIR / varian
        X_tr, X_te = np.load(d / "X_train.npy"), np.load(d / "X_test.npy")
        y_tr, y_te = np.load(d / "y_train.npy"), np.load(d / "y_test.npy")
        folder = OUT_DIR / varian
        folder.mkdir(parents=True, exist_ok=True)
        print(f"  X_train {X_tr.shape}, X_test {X_te.shape}, "
              f"yes train {y_tr.mean() * 100:.2f}%, test {y_te.mean() * 100:.2f}%")

        model_def = {
            "LogisticRegression": (
                LogisticRegression(class_weight="balanced", max_iter=2000), RUANG_LR),
            "RBFNetwork": (
                RBFNetwork(random_state=RANDOM_STATE), RUANG_RBF),
        }

        proba_uji = {}
        thr_pilihan = {}
        for nama, (est, ruang) in model_def.items():
            print(f"\n  >> Tuning {nama}")
            best, params, skor_cv, cv = tuning(nama, est, ruang, X_tr, y_tr, folder)

            # Threshold dari prediksi out-of-fold di data LATIH (tanpa menyentuh data uji)
            oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba",
                                    n_jobs=N_JOBS)[:, 1]
            thr, f1_oof = pilih_threshold(y_tr, oof)
            print(f"    [{nama}] threshold terpilih (maks F1 OOF): {thr:.3f} (F1 OOF {f1_oof:.3f})")

            best.fit(X_tr, y_tr)
            joblib.dump(best, folder / f"model_{nama}.joblib")
            p_tr = best.predict_proba(X_tr)[:, 1]
            p_te = best.predict_proba(X_te)[:, 1]
            proba_uji[nama], thr_pilihan[nama] = p_te, thr

            for label, t in [("thr=0.5", 0.5), (f"thr_tuning={thr:.3f}", thr)]:
                m = metrik(y_te, p_te, t)
                m.update({"varian": varian, "model": nama, "threshold": label,
                          "pr_auc_train": average_precision_score(y_tr, p_tr),
                          "pr_auc_cv": skor_cv, "params": str(params)})
                semua.append(m)

        # Kurva ROC & PR (data uji)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for nama, p in proba_uji.items():
            fpr, tpr, _ = roc_curve(y_te, p)
            ax[0].plot(fpr, tpr, label=f"{nama} (AUC {roc_auc_score(y_te, p):.3f})")
            pr, rc, _ = precision_recall_curve(y_te, p)
            ax[1].plot(rc, pr, label=f"{nama} (AP {average_precision_score(y_te, p):.3f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=1)
        ax[0].set(title=f"ROC ({varian})", xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax[1].axhline(y_te.mean(), color="k", ls="--", lw=1, label="acak (rasio 'yes')")
        ax[1].set(title=f"Precision-Recall ({varian})", xlabel="Recall", ylabel="Precision")
        ax[0].legend(); ax[1].legend()
        plt.tight_layout(); plt.savefig(folder / "kurva_roc_pr.png", dpi=150); plt.close()

        # Confusion matrix (threshold hasil tuning)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for a, (nama, p) in zip(ax, proba_uji.items()):
            cm = confusion_matrix(y_te, (p >= thr_pilihan[nama]).astype(int))
            a.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    a.text(j, i, cm[i, j], ha="center", va="center",
                           color="white" if cm[i, j] > cm.max() / 2 else "black")
            a.set(title=f"{nama}\nthr={thr_pilihan[nama]:.3f}", xticks=[0, 1], yticks=[0, 1],
                  xticklabels=["no", "yes"], yticklabels=["no", "yes"],
                  xlabel="Prediksi", ylabel="Aktual")
        plt.tight_layout(); plt.savefig(folder / "confusion_matrix.png", dpi=150); plt.close()

    tabel = pd.DataFrame(semua)
    urut = ["varian", "model", "threshold", "accuracy", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "pr_auc_cv", "pr_auc_train", "TN", "FP", "FN", "TP", "params"]
    tabel = tabel[urut]
    tabel.to_csv(OUT_DIR / "hasil_metrik.csv", index=False)

    print("\n" + "=" * 70)
    print("RINGKASAN METRIK (DATA UJI)")
    print("=" * 70)
    tampil = tabel.drop(columns=["params", "TN", "FP", "FN", "TP"]).round(4)
    print(tampil.to_string(index=False))
    print(f"\nTabel lengkap: {OUT_DIR / 'hasil_metrik.csv'}")
    print("Cek overfitting: bandingkan pr_auc_train vs pr_auc_cv vs pr_auc (uji).")


if __name__ == "__main__":
    main()