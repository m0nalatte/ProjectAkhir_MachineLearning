"""
EDA Bank Marketing (UCI id=222)

Cara pakai (dari folder yang sama dengan data/raw/bank-full.csv):
    python -m pip install pandas numpy matplotlib
    python eda_bank_marketing.py

Hasil:
    reports/eda/figures/*.png   -> semua grafik
    reports/eda/tables/*.csv    -> semua tabel ringkasan
    Ringkasan temuan dicetak di terminal.

PENTING: EDA ini hanya MENGAMATI data. Tidak ada pengisian nilai,
penskalaan, atau encoding yang dipelajari dari seluruh data (hindari leakage).
Keputusan pra-pemrosesan dilakukan nanti setelah train/test split.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------
DATA_PATH = Path("data/raw/bank-full.csv")
OUT_FIG = Path("reports/eda/figures")
OUT_TAB = Path("reports/eda/tables")

NUMERIK = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
KATEGORIK = ["job", "marital", "education", "default", "housing",
             "loan", "contact", "month", "poutcome"]
TARGET = "y"
URUTAN_BULAN = ["jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"]


def simpan_fig(nama):
    plt.tight_layout()
    plt.savefig(OUT_FIG / nama, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      grafik: {OUT_FIG / nama}")


def simpan_tab(df, nama, index=True):
    df.to_csv(OUT_TAB / nama, index=index)
    print(f"      tabel : {OUT_TAB / nama}")


def judul(teks):
    print("\n" + "=" * 70)
    print(teks)
    print("=" * 70)


# ---------------------------------------------------------------
# 1. MUAT DATA
# ---------------------------------------------------------------
def muat():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, sep=";")
    df["y_bin"] = (df[TARGET] == "yes").astype(int)
    return df


# ---------------------------------------------------------------
# 2. GAMBARAN UMUM
# ---------------------------------------------------------------
def gambaran_umum(df):
    judul("2. GAMBARAN UMUM DATA")
    print(f"Baris: {df.shape[0]}, kolom: {df.shape[1] - 1} (termasuk target y)")
    print(f"Duplikat: {df.duplicated().sum()}")
    print(f"NaN total: {int(df.isna().sum().sum())}")
    print("\nTipe data:")
    print(df.drop(columns="y_bin").dtypes.to_string())


# ---------------------------------------------------------------
# 3. DISTRIBUSI TARGET
# ---------------------------------------------------------------
def distribusi_target(df):
    judul("3. DISTRIBUSI TARGET (KETIDAKSEIMBANGAN KELAS)")
    jml = df[TARGET].value_counts()
    pct = df[TARGET].value_counts(normalize=True) * 100
    tabel = pd.DataFrame({"jumlah": jml, "persen": pct.round(2)})
    print(tabel.to_string())
    rasio = jml.max() / jml.min()
    print(f"\nRasio mayoritas:minoritas = {rasio:.2f} : 1")
    print(f"Model yang selalu menebak 'no' akurasinya {pct['no']:.1f}% "
          "-> akurasi saja menyesatkan, pakai Recall/F1/PR-AUC/ROC-AUC.")
    simpan_tab(tabel, "distribusi_target.csv")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(jml.index, jml.values, color=["#4C78A8", "#E45756"])
    for b, p in zip(bars, pct.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{p:.1f}%", ha="center", va="bottom")
    ax.set_title("Distribusi target y")
    ax.set_ylabel("Jumlah nasabah")
    simpan_fig("01_distribusi_target.png")


# ---------------------------------------------------------------
# 4. STATISTIK DESKRIPTIF + SKEWNESS NUMERIK
# ---------------------------------------------------------------
def statistik_numerik(df):
    judul("4. STATISTIK DESKRIPTIF FITUR NUMERIK")
    desc = df[NUMERIK].describe().T
    desc["skewness"] = df[NUMERIK].skew()
    desc = desc.round(3)
    print(desc.to_string())
    simpan_tab(desc, "statistik_numerik.csv")

    print("\nCatatan khusus:")
    print(f"- balance negatif   : {(df['balance'] < 0).sum()} nasabah "
          f"({(df['balance'] < 0).mean() * 100:.1f}%) -> saldo minus itu wajar (overdraft)")
    print(f"- pdays == -1       : {(df['pdays'] == -1).sum()} nasabah "
          f"({(df['pdays'] == -1).mean() * 100:.1f}%) -> kode 'belum pernah dihubungi', "
          "BUKAN jarak hari")
    print(f"- previous == 0     : {(df['previous'] == 0).sum()} nasabah "
          f"({(df['previous'] == 0).mean() * 100:.1f}%)")
    print(f"- duration == 0     : {(df['duration'] == 0).sum()} nasabah "
          "(panggilan tanpa durasi, y pasti 'no' menurut dokumentasi UCI)")


# ---------------------------------------------------------------
# 5. HISTOGRAM NUMERIK
# ---------------------------------------------------------------
def histogram_numerik(df):
    judul("5. DISTRIBUSI FITUR NUMERIK")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, kol in zip(axes.ravel(), NUMERIK):
        data = df[kol]
        if kol == "pdays":
            data = data[data != -1]
            ket = " (tanpa -1)"
        else:
            ket = ""
        batas = data.quantile(0.99)
        ax.hist(data[data <= batas], bins=40, color="#4C78A8", edgecolor="white")
        ax.set_title(f"{kol}{ket}\n(dipotong di persentil 99)")
        ax.set_ylabel("Frekuensi")
    for ax in axes.ravel()[len(NUMERIK):]:
        ax.axis("off")
    simpan_fig("02_histogram_numerik.png")


# ---------------------------------------------------------------
# 6. OUTLIER (IQR) + BOXPLOT PER KELAS
# ---------------------------------------------------------------
def outlier(df):
    judul("6. PENCILAN (OUTLIER) METODE IQR")
    baris = []
    for kol in NUMERIK:
        q1, q3 = df[kol].quantile([0.25, 0.75])
        iqr = q3 - q1
        bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[kol] < bawah) | (df[kol] > atas)).sum())
        baris.append({"variabel": kol, "batas_bawah": round(bawah, 2),
                      "batas_atas": round(atas, 2), "jumlah_outlier": n,
                      "persen": round(n / len(df) * 100, 2)})
    tabel = pd.DataFrame(baris)
    print(tabel.to_string(index=False))
    print("\nCatatan: outlier pada balance/duration/campaign adalah nilai nyata "
          "(nasabah kaya, panggilan lama). Putuskan perlakuannya dengan alasan "
          "(mis. transformasi log atau scaling robust), jangan langsung dibuang.")
    simpan_tab(tabel, "outlier_iqr.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, kol in zip(axes.ravel(), NUMERIK):
        data = [df.loc[df[TARGET] == k, kol].clip(upper=df[kol].quantile(0.99))
                for k in ["no", "yes"]]
        ax.boxplot(data, tick_labels=["no", "yes"], showfliers=True)
        ax.set_title(f"{kol} menurut y")
    for ax in axes.ravel()[len(NUMERIK):]:
        ax.axis("off")
    simpan_fig("03_boxplot_numerik_per_kelas.png")


# ---------------------------------------------------------------
# 7. NILAI 'unknown'
# ---------------------------------------------------------------
def analisis_unknown(df):
    judul("7. NILAI HILANG TERSEMBUNYI ('unknown')")
    baris = []
    for kol in KATEGORIK:
        n = int((df[kol] == "unknown").sum())
        baris.append({"kolom": kol, "jumlah_unknown": n,
                      "persen": round(n / len(df) * 100, 2)})
    tabel = pd.DataFrame(baris).sort_values("persen", ascending=False)
    print(tabel.to_string(index=False))
    simpan_tab(tabel, "unknown_per_kolom.csv", index=False)

    # Apakah 'unknown' berkaitan dengan target? (informatif atau acak)
    print("\nPersentase y='yes' pada kategori 'unknown' vs bukan 'unknown':")
    for kol in KATEGORIK:
        mask = df[kol] == "unknown"
        if mask.sum() > 0:
            print(f"- {kol:10s}: unknown {df.loc[mask, 'y_bin'].mean() * 100:5.1f}% "
                  f"| lainnya {df.loc[~mask, 'y_bin'].mean() * 100:5.1f}%")
    print("\nCatatan: bila 'unknown' punya tingkat 'yes' yang berbeda jauh, "
          "kategori itu informatif -> pertimbangkan dijadikan kategori tersendiri.")

    t = tabel[tabel["persen"] > 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(t["kolom"], t["persen"], color="#F58518")
    ax.invert_yaxis()
    ax.set_xlabel("% 'unknown'")
    ax.set_title("Proporsi nilai 'unknown' per kolom")
    simpan_fig("04_unknown_per_kolom.png")


# ---------------------------------------------------------------
# 8. FITUR KATEGORIKAL: DISTRIBUSI & TINGKAT 'yes'
# ---------------------------------------------------------------
def cramers_v(x, y):
    obs = pd.crosstab(x, y).values.astype(float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    n = obs.sum()
    k = min(obs.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def analisis_kategorik(df):
    judul("8. FITUR KATEGORIKAL TERHADAP TARGET")
    semua = []
    for kol in KATEGORIK:
        t = df.groupby(kol).agg(jumlah=("y_bin", "size"),
                                persen_yes=("y_bin", lambda s: round(s.mean() * 100, 2)))
        t["fitur"] = kol
        semua.append(t.reset_index().rename(columns={kol: "kategori"}))
    gabung = pd.concat(semua)[["fitur", "kategori", "jumlah", "persen_yes"]]
    simpan_tab(gabung, "kategorik_vs_target.csv", index=False)

    v = pd.Series({k: cramers_v(df[k], df[TARGET]) for k in KATEGORIK})
    v = v.sort_values(ascending=False).round(3)
    print("Cramer's V (kekuatan hubungan fitur kategorikal dengan y, 0-1):")
    print(v.to_string())
    simpan_tab(v.rename("cramers_v").to_frame(), "cramers_v.csv")

    # Grafik: tingkat 'yes' per kategori
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    rata = df["y_bin"].mean() * 100
    for ax, kol in zip(axes.ravel(), KATEGORIK):
        t = df.groupby(kol)["y_bin"].mean() * 100
        if kol == "month":
            t = t.reindex([m for m in URUTAN_BULAN if m in t.index])
        else:
            t = t.sort_values(ascending=False)
        ax.bar(t.index, t.values, color="#54A24B")
        ax.axhline(rata, color="red", ls="--", lw=1, label=f"rata-rata {rata:.1f}%")
        ax.set_title(f"% yes menurut {kol}")
        ax.tick_params(axis="x", rotation=60)
        ax.legend(fontsize=8)
    simpan_fig("05_tingkat_yes_per_kategori.png")

    # Grafik: jumlah per kategori
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for ax, kol in zip(axes.ravel(), KATEGORIK):
        c = df[kol].value_counts()
        if kol == "month":
            c = c.reindex([m for m in URUTAN_BULAN if m in c.index])
        ax.bar(c.index, c.values, color="#4C78A8")
        ax.set_title(f"Jumlah nasabah menurut {kol}")
        ax.tick_params(axis="x", rotation=60)
    simpan_fig("06_jumlah_per_kategori.png")

    print("\nCatatan: 'default' hampir seluruhnya 'no' (variansi sangat kecil), "
          "kandidat dibuang atau dibahas keterbatasannya.")
    print(f"default='yes' hanya {(df['default'] == 'yes').mean() * 100:.2f}% data.")


# ---------------------------------------------------------------
# 9. KORELASI
# ---------------------------------------------------------------
def korelasi(df):
    judul("9. KORELASI FITUR NUMERIK")
    kolom = NUMERIK + ["y_bin"]
    corr = df[kolom].corr(method="pearson").round(3)
    sp = df[kolom].corr(method="spearman").round(3)
    print("Pearson dengan target (y_bin):")
    print(corr["y_bin"].drop("y_bin").sort_values(key=abs, ascending=False).to_string())
    print("\nSpearman dengan target (y_bin):")
    print(sp["y_bin"].drop("y_bin").sort_values(key=abs, ascending=False).to_string())
    simpan_tab(corr, "korelasi_pearson.csv")
    simpan_tab(sp, "korelasi_spearman.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(kolom)))
    ax.set_yticks(range(len(kolom)))
    ax.set_xticklabels(kolom, rotation=45, ha="right")
    ax.set_yticklabels(kolom)
    for i in range(len(kolom)):
        for j in range(len(kolom)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Korelasi Pearson")
    simpan_fig("07_heatmap_korelasi.png")

    print("\nPemeriksaan multikolinearitas (|r| > 0.5 antar fitur):")
    ada = False
    for i, a in enumerate(NUMERIK):
        for b in NUMERIK[i + 1:]:
            if abs(corr.loc[a, b]) > 0.5:
                print(f"- {a} vs {b}: {corr.loc[a, b]}")
                ada = True
    if not ada:
        print("- tidak ada pasangan fitur numerik dengan |r| > 0.5")
    print("\nCatatan: korelasi Pearson terhadap target biner hanya gambaran kasar; "
          "gunakan bersama Spearman dan Cramer's V.")


# ---------------------------------------------------------------
# 10. KEBOCORAN DATA: duration
# ---------------------------------------------------------------
def analisis_duration(df):
    judul("10. DURATION & RISIKO KEBOCORAN DATA")
    bins = [-1, 60, 120, 180, 300, 600, 1200, df["duration"].max()]
    label = ["<=1m", "1-2m", "2-3m", "3-5m", "5-10m", "10-20m", ">20m"]
    df = df.copy()
    df["durasi_bin"] = pd.cut(df["duration"], bins=bins, labels=label)
    t = df.groupby("durasi_bin", observed=True).agg(
        jumlah=("y_bin", "size"),
        persen_yes=("y_bin", lambda s: round(s.mean() * 100, 2)))
    print(t.to_string())
    simpan_tab(t, "duration_vs_yes.csv")
    print("\nTemuan: semakin lama panggilan, semakin besar peluang 'yes'. "
          "Namun duration baru diketahui SETELAH panggilan selesai, sehingga "
          "tidak tersedia saat memutuskan siapa yang dihubungi. "
          "Dokumentasi UCI menyarankan membuangnya untuk model prediktif realistis.")
    print("Rencana: bandingkan model DENGAN dan TANPA duration di laporan.")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(t.index.astype(str), t["persen_yes"], color="#E45756")
    ax.set_ylabel("% yes")
    ax.set_title("Tingkat 'yes' menurut lama panggilan")
    simpan_fig("08_duration_vs_yes.png")


# ---------------------------------------------------------------
# 11. pdays / previous / poutcome  &  bulan
# ---------------------------------------------------------------
def analisis_riwayat_kampanye(df):
    judul("11. RIWAYAT KAMPANYE (pdays, previous, poutcome) & BULAN")
    df = df.copy()
    df["pernah_dihubungi"] = (df["pdays"] != -1).astype(int)
    t = df.groupby("pernah_dihubungi")["y_bin"].agg(["size", "mean"])
    t["mean"] = (t["mean"] * 100).round(2)
    t.columns = ["jumlah", "persen_yes"]
    print("Tingkat yes menurut 'pernah dihubungi di kampanye sebelumnya':")
    print(t.to_string())
    simpan_tab(t, "pernah_dihubungi_vs_yes.csv")

    print("\nTingkat yes menurut poutcome:")
    p = df.groupby("poutcome")["y_bin"].agg(["size", "mean"])
    p["mean"] = (p["mean"] * 100).round(2)
    p.columns = ["jumlah", "persen_yes"]
    print(p.to_string())

    # Bulan
    b = df.groupby("month").agg(jumlah=("y_bin", "size"), persen_yes=("y_bin", "mean"))
    b["persen_yes"] = (b["persen_yes"] * 100).round(2)
    b = b.reindex([m for m in URUTAN_BULAN if m in b.index])
    print("\nJumlah kontak & tingkat yes per bulan:")
    print(b.to_string())
    simpan_tab(b, "bulan_vs_yes.csv")

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(b.index, b["jumlah"], color="#4C78A8")
    ax1.set_ylabel("Jumlah kontak")
    ax2 = ax1.twinx()
    ax2.plot(b.index, b["persen_yes"], color="red", marker="o")
    ax2.set_ylabel("% yes")
    ax1.set_title("Volume kontak dan tingkat 'yes' per bulan")
    simpan_fig("09_bulan.png")

    print("\nCatatan: bulan dengan kontak sedikit (mis. mar, sep, oct, dec) "
          "bisa punya tingkat 'yes' tinggi karena sampel kecil. "
          "Data tidak memuat tahun, jadi jangan klaim urutan kronologis "
          "sebelum memeriksa bank-names.txt.")


# ---------------------------------------------------------------
# 12. RINGKASAN KEPUTUSAN PRA-PEMROSESAN (diisi tim)
# ---------------------------------------------------------------
def ringkasan():
    judul("12. DAFTAR KEPUTUSAN UNTUK TAHAP PRA-PEMROSESAN")
    print("""Diskusikan dan tulis alasan tiap keputusan di laporan:
1. 'unknown' (poutcome, contact, education, job): kategori sendiri atau dibuang?
2. pdays = -1: buat fitur biner 'pernah_dihubungi', lalu tangani pdays.
3. duration: eksperimen DENGAN vs TANPA (model utama sebaiknya TANPA).
4. default: variansi sangat kecil, pertahankan atau buang?
5. balance, campaign, previous (miring ke kanan): transformasi log / scaling.
6. Encoding kategorikal (one-hot) dan scaling: fit HANYA pada data latih.
7. Split stratified (mis. 70/15/15 atau 80/20) agar proporsi 'yes' terjaga.
8. Ketidakseimbangan kelas: class weight / threshold tuning (SMOTE hanya di data latih).
""")


def main():
    df = muat()
    gambaran_umum(df)
    distribusi_target(df)
    statistik_numerik(df)
    histogram_numerik(df)
    outlier(df)
    analisis_unknown(df)
    analisis_kategorik(df)
    korelasi(df)
    analisis_duration(df)
    analisis_riwayat_kampanye(df)
    ringkasan()
    print("EDA selesai. Cek folder reports/eda/figures dan reports/eda/tables.")


if __name__ == "__main__":
    main()