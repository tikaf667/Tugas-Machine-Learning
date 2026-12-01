# 🩺 Prediksi Kanker Payudara (Streamlit)

Mini project Machine Learning end-to-end (CRISP-DM): klasifikasi tumor **ganas vs jinak**
dari 30 fitur pengukuran inti sel (*Breast Cancer Wisconsin Diagnostic*), dengan antarmuka Streamlit.

> Hanya untuk edukasi / tugas kuliah, **bukan** alat diagnosis medis.

**Demo:** (isi link Streamlit Cloud setelah deploy)

## Isi repository

```
├── app.py                 # aplikasi Streamlit
├── train.py               # training + tuning + simpan model
├── requirements.txt
├── data/breast_cancer.csv # dataset (target: 0 = jinak, 1 = ganas)
├── model/                 # model_kanker.pkl, fitur_kanker.pkl, metrics.json
├── notebook/              # notebook praktikum (Colab)
└── .streamlit/config.toml
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
python train.py          # opsional: melatih ulang model
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Upload semua file ini ke repository GitHub (public).
2. Buka https://share.streamlit.io lalu login dengan akun GitHub.
3. Klik **Create app** → pilih repository, branch `main`, dan main file path `app.py`.
4. Klik **Deploy**. Tunggu beberapa menit sampai aplikasi online.

Jika versi scikit-learn di server berbeda dari saat model disimpan, aplikasi otomatis
melatih ulang model dari `data/breast_cancer.csv`.

## Ringkasan model

| Model | Keterangan |
|---|---|
| Logistic Regression | baseline linear (scaling + GridSearchCV) |
| Random Forest | ensemble tree |
| SVM RBF | batas keputusan non-linear |

Pemilihan model: **recall tertinggi** → F1 → ROC-AUC, karena false negative
(kanker terlewat) lebih berbahaya daripada false positive. Metrik lengkap ada di tab **Model** aplikasi.

## Pembuat

(isi nama) · NPM (isi NPM) · Kelas (isi kelas)
