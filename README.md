# Proyek Akhir Machine Learning: Prediksi Berlangganan Deposito Berjangka

Perbandingan kinerja RBF Network (K-Means + aktivasi Gaussian + Logistic Regression)
dengan Logistic Regression sebagai baseline pada UCI Bank Marketing Dataset.

## Struktur Direktori
- data/raw/ : Dataset mentah UCI Bank Marketing (bank-full.csv)
- data/processed/ : Hasil split 80:20 dan fitur tertransformasi
- reports/eda/ : Grafik dan tabel Exploratory Data Analysis
- reports/model/ : Hasil CV, metrik evaluasi, kurva ROC-PR, confusion matrix, dan model .joblib
- reports/analisis/ : Feature importance, error analysis, dan simulasi lift bisnis

## Urutan Eksekusi Pipeline
1. python download_bank_marketing.py
2. python eda_bank_marketing.py
3. python preprocessing_bank_marketing.py
4. python model_rbf_bank_marketing.py
5. python analisis_kesalahan_fi.py
6. python evaluasi_bisnis_final.py
