# Dashboard Deteksi Penipuan Kartu Kredit

Proyek Kelompok 3, mata kuliah Analitik Big Data, Universitas Sriwijaya (2026).

Dataset: [Credit Card Fraud Detection (MLG-ULB, Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Struktur folder

| Folder | Isi |
|---|---|
| `01_raw/` | Data mentah (`creditcard.csv`) |
| `02_processed/` | Data bersih dan indeks pembagian data |
| `03_notebooks/` | `app.py` (dashboard) dan `jalankan_dashboard.py` (khusus Google Colab) |
| `04_models/` | Model `.joblib` dan `model_config.json` |
| `05_dashboard_data/` | CSV dan parquet yang dibaca dashboard |
| `06_reports/` | Gambar dan hasil audit |

## Persiapan (sekali saja)

Butuh Python 3.9 atau lebih baru. Proyek ini sudah diuji di Windows dengan Python 3.10.

Buka PowerShell di folder `BigData_Kelompok3`, lalu jalankan:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit pandas numpy matplotlib scikit-learn imbalanced-learn joblib pyarrow
```

Di Mac atau Linux (belum diuji):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install streamlit pandas numpy matplotlib scikit-learn imbalanced-learn joblib pyarrow
```

Folder `.venv` tidak bisa dipindahkan antar komputer. Kalau proyek disalin ke komputer lain, hapus `.venv` lalu ulangi langkah di atas.

## Menjalankan dashboard

Dari folder `BigData_Kelompok3`, di PowerShell:

```powershell
$env:BASE_DIR = (Get-Location).Path; .\.venv\Scripts\python.exe -m streamlit run 03_notebooks\app.py
```

Di Mac atau Linux:

```bash
BASE_DIR="$(pwd)" .venv/bin/python -m streamlit run 03_notebooks/app.py
```

Buka <http://localhost:8501>. Untuk berhenti, tekan **Ctrl+C** di terminal tersebut.

## Halaman dashboard

- **Eksplorasi Transaksi:** filter kelas, nilai transaksi, dan interval waktu.
- **Evaluasi Model:** perbandingan metrik, kurva precision-recall, dan confusion matrix.
- **Tentang:** ringkasan dataset, alur analisis, dan keterbatasan.

## File data yang dibutuhkan

Semua berada di `05_dashboard_data/`:

- `eda_kpi.csv`
- `eda_amount_stats.csv`
- `eda_time_agg.csv`
- `eda_corr_class.csv`
- `split_info.csv`
- `metrics_validation.csv`
- `metrics_test.csv`
- `pr_curves_test.csv`
- `predictions_test.parquet` (atau `.csv`)
- `transaksi_dashboard.parquet` (atau `.csv`)
- `rf_feature_importance.csv` (opsional)

## Kalau ada masalah

| Masalah | Solusi |
|---|---|
| "Folder dashboard tidak ditemukan" | `BASE_DIR` salah. Pastikan perintah dijalankan dari folder `BigData_Kelompok3`. |
| Port 8501 sudah dipakai | Tambahkan `--server.port 8502` di akhir perintah. |
| `No module named streamlit` | Ulangi langkah persiapan. |
