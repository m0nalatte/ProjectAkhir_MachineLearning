"""
Download dataset Bank Marketing (UCI ML Repository, id=222)

Cara pakai:
    pip install pandas requests ucimlrepo
    python download_bank_marketing.py

Hasil:
    data/raw/bank-full.csv        -> data mentah (45.211 baris, versi lengkap)
    data/raw/bank.csv             -> versi sampel 10% (opsional)
    data/raw/bank-names.txt       -> deskripsi fitur dari UCI
    data/raw/metadata_akses.txt   -> tanggal akses, sumber, jumlah baris (untuk laporan)
"""

import io
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------
# LANGKAH 1: Konfigurasi
# ---------------------------------------------------------------
UCI_ID = 222
URL_ZIP = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
URL_HALAMAN = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
RAW_DIR = Path("data/raw")
RANDOM_STATE = 42


# ---------------------------------------------------------------
# LANGKAH 2: Buat folder penyimpanan
# ---------------------------------------------------------------
def buat_folder():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Folder siap: {RAW_DIR.resolve()}")


# ---------------------------------------------------------------
# LANGKAH 3A: Unduh langsung dari UCI (zip bersarang)
# ---------------------------------------------------------------
def unduh_dari_zip():
    print("[2/5] Mengunduh zip dari UCI ...")
    resp = requests.get(URL_ZIP, timeout=120)
    resp.raise_for_status()
    print(f"      Ukuran unduhan: {len(resp.content) / 1024:.0f} KB")

    # Zip luar berisi bank.zip dan bank-additional.zip.
    # Kita pakai bank.zip (bank-full.csv, 16 fitur + target).
    luar = zipfile.ZipFile(io.BytesIO(resp.content))
    print("      Isi zip luar:", luar.namelist())

    if "bank.zip" not in luar.namelist():
        raise FileNotFoundError("bank.zip tidak ada di dalam zip. Struktur UCI mungkin berubah.")

    dalam = zipfile.ZipFile(io.BytesIO(luar.read("bank.zip")))
    print("      Isi bank.zip:", dalam.namelist())
    dalam.extractall(RAW_DIR)
    print(f"      Diekstrak ke {RAW_DIR}")


# ---------------------------------------------------------------
# LANGKAH 3B (cadangan): Unduh lewat paket ucimlrepo
# ---------------------------------------------------------------
def unduh_dari_ucimlrepo():
    print("[2/5] Cadangan: memakai paket ucimlrepo ...")
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=UCI_ID)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.to_csv(RAW_DIR / "bank-full.csv", sep=";", index=False)
    # Simpan tabel variabel (data dictionary) dari UCI
    ds.variables.to_csv(RAW_DIR / "variabel_uci.csv", index=False)
    print("      Tersimpan: bank-full.csv dan variabel_uci.csv")
    print("      CATATAN: versi ini menandai nilai hilang sebagai NaN,")
    print("      sedangkan berkas asli memakai teks 'unknown'.")


# ---------------------------------------------------------------
# LANGKAH 4: Verifikasi isi data
# ---------------------------------------------------------------
def verifikasi():
    print("[3/5] Verifikasi data ...")
    path = RAW_DIR / "bank-full.csv"
    df = pd.read_csv(path, sep=";")

    print(f"      Jumlah baris : {df.shape[0]}")
    print(f"      Jumlah kolom : {df.shape[1]} (termasuk target y)")
    print(f"      Jumlah fitur : {df.shape[1] - 1}")
    print("\n      Tipe data per kolom:")
    print(df.dtypes.to_string())

    print("\n      5 baris pertama:")
    print(df.head().to_string())

    print("\n      Distribusi target y:")
    dist = df["y"].value_counts()
    persen = df["y"].value_counts(normalize=True) * 100
    print(pd.DataFrame({"jumlah": dist, "persen": persen.round(2)}).to_string())

    print("\n      Nilai hilang (NaN) per kolom:")
    print(df.isna().sum().to_string())

    print("\n      Jumlah nilai 'unknown' per kolom kategorikal:")
    unk = {c: int((df[c] == "unknown").sum()) for c in df.select_dtypes("object").columns}
    print({k: v for k, v in unk.items() if v > 0})

    print(f"\n      Baris duplikat: {df.duplicated().sum()}")

    # Pemeriksaan syarat PjBL
    ok_baris = df.shape[0] >= 500
    ok_fitur = (df.shape[1] - 1) >= 5
    print(f"\n      Syarat PjBL: >=500 baris -> {ok_baris}; >=5 fitur -> {ok_fitur}")
    return df


# ---------------------------------------------------------------
# LANGKAH 5: Simpan metadata akses untuk laporan
# ---------------------------------------------------------------
def simpan_metadata(df):
    print("[4/5] Menyimpan metadata akses ...")
    teks = (
        f"Nama dataset : Bank Marketing\n"
        f"Sumber       : UCI Machine Learning Repository\n"
        f"Halaman      : {URL_HALAMAN}\n"
        f"URL unduhan  : {URL_ZIP}\n"
        f"Berkas dipakai: bank-full.csv\n"
        f"Tanggal akses: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"Jumlah baris : {df.shape[0]}\n"
        f"Jumlah fitur : {df.shape[1] - 1}\n"
        f"Target       : y (yes/no)\n"
        f"Lisensi      : ISI SETELAH MELIHAT HALAMAN UCI (kemungkinan CC BY 4.0)\n"
        f"Rujukan      : Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI ML Repository.\n"
    )
    (RAW_DIR / "metadata_akses.txt").write_text(teks, encoding="utf-8")
    print(teks)


def main():
    buat_folder()
    try:
        unduh_dari_zip()
    except Exception as e:
        print(f"      Gagal unduh zip: {e}")
        try:
            unduh_dari_ucimlrepo()
        except Exception as e2:
            print(f"      Cadangan juga gagal: {e2}")
            print("\nUnduh manual: buka", URL_HALAMAN)
            print("klik tombol Download, ekstrak bank.zip, taruh bank-full.csv di", RAW_DIR)
            sys.exit(1)

    df = verifikasi()
    simpan_metadata(df)
    print("[5/5] Selesai. Lanjut ke EDA dengan membaca data/raw/bank-full.csv (sep=';').")


if __name__ == "__main__":
    main()