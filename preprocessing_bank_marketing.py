"""
Pra-pemrosesan + pembagian data Bank Marketing (tanpa kebocoran data)

Cara pakai (dari folder proyek yang berisi data/raw/bank-full.csv):
    python -m pip install scikit-learn joblib
    python preprocessing_bank_marketing.py

Hasil (data/processed/):
    train_raw.csv, test_raw.csv        -> data latih/uji (belum ditransformasi)
    <varian>/X_train.npy, X_test.npy   -> fitur siap model
    <varian>/y_train.npy, y_test.npy   -> target (0/1)
    <varian>/feature_names.txt         -> nama kolom hasil transformasi
    <varian>/preprocessor.joblib       -> transformer yang di-fit HANYA di data latih
    ringkasan_split.txt                -> bukti split & proporsi kelas

Dua varian fitur:
    tanpa_duration  -> model utama (realistis, tanpa kebocoran informasi)
    dengan_duration -> pembanding untuk eksperimen kebocoran data

Aturan anti-leakage: split DULU, lalu fit transformer di data latih saja,
data uji hanya di-transform.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------
# KONFIGURASI (ubah di sini, catat alasannya di laporan)
# ---------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
DATA_PATH = Path("data/raw/bank-full.csv")
OUT_DIR = Path("data/processed")

DROP_DEFAULT = True   # Cramer's V = 0.022 dan hanya 1.8% 'yes'

KATEGORIK = ["job", "marital", "education", "housing", "loan",
             "contact", "month", "poutcome"]            # 'default' ditambah bila DROP_DEFAULT=False
NUMERIK_LOG = ["balance", "campaign", "previous", "pdays_clean"]  # miring ke kanan
NUMERIK_BIASA = ["age", "day"]
BINER = ["pernah_dihubungi"]


def signed_log1p(x):
    """log1p yang aman untuk nilai negatif (balance bisa minus)."""
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------
# LANGKAH 1: Muat data & rekayasa fitur (aturan tetap, bukan hasil belajar dari data)
# ---------------------------------------------------------------
def muat_dan_rekayasa():
    df = pd.read_csv(DATA_PATH, sep=";")
    df["y"] = (df["y"] == "yes").astype(int)
    # pdays = -1 berarti belum pernah dihubungi -> pisahkan sebagai flag + nilai 0
    df["pernah_dihubungi"] = (df["pdays"] != -1).astype(int)
    df["pdays_clean"] = df["pdays"].where(df["pdays"] != -1, 0)
    df = df.drop(columns="pdays")
    print(f"[1] Data dimuat: {df.shape[0]} baris, {df.shape[1] - 1} fitur setelah rekayasa")
    return df


# ---------------------------------------------------------------
# LANGKAH 2: Split stratified DULU sebelum transformasi apa pun
# ---------------------------------------------------------------
def pisah(df):
    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["y"], random_state=RANDOM_STATE)
    print(f"[2] Split stratified: train={len(train)}, test={len(test)}")
    print(f"    proporsi 'yes' -> train {train['y'].mean() * 100:.2f}% | "
          f"test {test['y'].mean() * 100:.2f}% | semua {df['y'].mean() * 100:.2f}%")
    return train, test


# ---------------------------------------------------------------
# LANGKAH 3: Bangun transformer
# ---------------------------------------------------------------
def bangun_preprocessor(dengan_duration):
    kat = KATEGORIK + ([] if DROP_DEFAULT else ["default"])
    log_cols = NUMERIK_LOG + (["duration"] if dengan_duration else [])

    log_pipe = Pipeline([
        ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("log", log_pipe, log_cols),
        ("num", StandardScaler(), NUMERIK_BIASA),
        ("bin", "passthrough", BINER),
        # 'unknown' dibiarkan sebagai kategori sendiri (bukan data hilang acak)
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), kat),
    ])


# ---------------------------------------------------------------
# LANGKAH 4: Fit di TRAIN saja, transform train & test
# ---------------------------------------------------------------
def proses_varian(nama, dengan_duration, train, test):
    pre = bangun_preprocessor(dengan_duration)
    fitur = [c for c in train.columns if c != "y" and (dengan_duration or c != "duration")]
    pre.fit(train[fitur])                      # <-- hanya data latih
    X_tr = pre.transform(train[fitur])
    X_te = pre.transform(test[fitur])          # <-- data uji hanya di-transform
    y_tr, y_te = train["y"].values, test["y"].values

    d = OUT_DIR / nama
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "X_train.npy", X_tr)
    np.save(d / "X_test.npy", X_te)
    np.save(d / "y_train.npy", y_tr)
    np.save(d / "y_test.npy", y_te)
    nama_fitur = list(pre.get_feature_names_out())
    (d / "feature_names.txt").write_text("\n".join(nama_fitur), encoding="utf-8")
    joblib.dump(pre, d / "preprocessor.joblib")

    # Bukti anti-leakage: statistik scaler berasal dari train
    kolom_log = NUMERIK_LOG + (["duration"] if dengan_duration else [])
    scaler = pre.named_transformers_["log"].named_steps["scale"]
    bukti = signed_log1p(train[kolom_log]).mean().values
    assert np.allclose(scaler.mean_, bukti), "Scaler tidak dipelajari dari data latih!"

    print(f"[3] Varian '{nama}': {len(fitur)} fitur mentah -> {X_tr.shape[1]} kolom "
          f"setelah encoding | X_train {X_tr.shape}, X_test {X_te.shape}")
    print(f"    cek NaN: train={np.isnan(X_tr).sum()}, test={np.isnan(X_te).sum()}")
    return X_tr.shape[1]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = muat_dan_rekayasa()
    train, test = pisah(df)
    train.to_csv(OUT_DIR / "train_raw.csv", index=False)
    test.to_csv(OUT_DIR / "test_raw.csv", index=False)

    d1 = proses_varian("tanpa_duration", False, train, test)
    d2 = proses_varian("dengan_duration", True, train, test)

    ringkas = (
        f"random_state={RANDOM_STATE}, test_size={TEST_SIZE}, drop_default={DROP_DEFAULT}\n"
        f"train={len(train)} (yes {train['y'].mean() * 100:.2f}%), "
        f"test={len(test)} (yes {test['y'].mean() * 100:.2f}%)\n"
        f"kolom akhir: tanpa_duration={d1}, dengan_duration={d2}\n"
    )
    (OUT_DIR / "ringkasan_split.txt").write_text(ringkas, encoding="utf-8")
    print("\n[4] Selesai. Ringkasan disimpan di data/processed/ringkasan_split.txt")
    print("    Langkah berikut: model baseline (Logistic Regression) & RBF Network,")
    print("    tuning dengan cross-validation STRATIFIED di data latih saja.")


if __name__ == "__main__":
    main()