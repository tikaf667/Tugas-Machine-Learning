"""Aplikasi Streamlit: Prediksi Kanker Payudara (ganas vs jinak).

Jalankan lokal:  streamlit run app.py
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

import train  # add_features, load_data, train_and_save, path konstanta

st.set_page_config(page_title="Prediksi Kanker Payudara", page_icon="🩺", layout="wide")


# ----------------------------------------------------------------------------
# Loader (di-cache supaya tidak dimuat ulang tiap interaksi)
# ----------------------------------------------------------------------------
@st.cache_data
def load_df() -> pd.DataFrame:
    return train.load_data()


@st.cache_resource
def load_model():
    """Muat model .pkl. Jika file tidak ada / tidak cocok dengan versi
    scikit-learn di server, latih ulang otomatis dari CSV."""
    try:
        model = joblib.load(train.MODEL_PATH)
        fitur = joblib.load(train.FITUR_PATH)
        return model, fitur
    except Exception:
        train.train_and_save(verbose=False)
        return joblib.load(train.MODEL_PATH), joblib.load(train.FITUR_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(train.METRICS_PATH):
        load_model()  # memicu training jika metrics belum ada
    with open(train.METRICS_PATH) as f:
        return json.load(f)


df = load_df()
model, fitur_model = load_model()
metrics = load_metrics()
FITUR_ASLI = [c for c in df.columns if c != "target"]  # 30 fitur mentah


def kelompok(nama: str) -> str:
    if nama.startswith("mean "):
        return "Rata-rata (mean)"
    if nama.startswith("worst "):
        return "Terburuk (worst)"
    return "Standard error"


GRUP = {"Rata-rata (mean)": [], "Standard error": [], "Terburuk (worst)": []}
for f in FITUR_ASLI:
    GRUP[kelompok(f)].append(f)


def key_of(nama: str) -> str:
    return "in_" + nama.replace(" ", "_")


# ----------------------------------------------------------------------------
# State & callback untuk tombol contoh
# ----------------------------------------------------------------------------
def isi_nilai(series: pd.Series):
    for f in FITUR_ASLI:
        st.session_state[key_of(f)] = float(series[f])


def cb_jinak():
    isi_nilai(df[df["target"] == 0][FITUR_ASLI].median())


def cb_ganas():
    isi_nilai(df[df["target"] == 1][FITUR_ASLI].median())


def cb_reset():
    isi_nilai(df[FITUR_ASLI].median())


for f in FITUR_ASLI:  # nilai awal = median seluruh data
    st.session_state.setdefault(key_of(f), float(df[f].median()))

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    threshold = st.slider(
        "Threshold klasifikasi ganas", 0.05, 0.95, 0.50, 0.05,
        help="Pasien diklasifikasikan GANAS bila probabilitas ≥ threshold. "
             "Threshold lebih rendah = lebih sensitif (recall naik, false positive naik).")
    st.caption("Default 0,50. Pada kasus medis, threshold yang lebih rendah sering dipakai "
               "supaya lebih sedikit kasus kanker yang terlewat.")
    st.divider()
    st.warning("Aplikasi ini hanya untuk **edukasi / tugas kuliah**, "
               "**bukan** pengganti diagnosis dokter.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🩺 Prediksi Kanker Payudara")
st.markdown("Klasifikasi tumor **ganas (malignant)** vs **jinak (benign)** dari 30 fitur "
            "pengukuran inti sel (dataset *Breast Cancer Wisconsin Diagnostic*).")

tab_prediksi, tab_cara, tab_data, tab_model, tab_tentang = st.tabs(
    ["🔍 Prediksi", "📖 Cara Pakai", "📊 Data", "🤖 Model", "ℹ️ Tentang"])

# ----------------------------------------------------------------------------
# Tab Prediksi
# ----------------------------------------------------------------------------
with tab_prediksi:
    st.subheader("Masukkan data pengukuran")
    c1, c2, c3 = st.columns(3)
    c1.button("Isi contoh tumor jinak", on_click=cb_jinak, use_container_width=True)
    c2.button("Isi contoh tumor ganas", on_click=cb_ganas, use_container_width=True)
    c3.button("Reset ke rata-rata", on_click=cb_reset, use_container_width=True)
    st.caption("Contoh diisi dengan nilai median tiap kelas dari dataset. "
               "Geser slider untuk mengubah nilai secara manual.")

    kolom = st.columns(3)
    for col, (nama_grup, daftar) in zip(kolom, GRUP.items()):
        with col:
            st.markdown(f"**{nama_grup}**")
            for f in daftar:
                lo, hi = float(df[f].min()), float(df[f].max())
                st.slider(f, lo, hi, key=key_of(f), step=(hi - lo) / 200, format="%.4f")

    st.divider()
    if st.button("🔍 Prediksi Sekarang", type="primary"):
        data = {f: st.session_state[key_of(f)] for f in FITUR_ASLI}
        row = train.add_features(pd.DataFrame([data]))[fitur_model]
        p_ganas = float(model.predict_proba(row)[0, 1])
        ganas = p_ganas >= threshold

        if ganas:
            st.error(f"### ⚠️ Hasil: RISIKO TINGGI (terklasifikasi GANAS)\n"
                     f"Probabilitas ganas: **{p_ganas:.1%}**")
        else:
            st.success(f"### ✅ Hasil: RISIKO RENDAH (terklasifikasi JINAK)\n"
                       f"Probabilitas ganas: **{p_ganas:.1%}**")
        st.progress(min(max(p_ganas, 0.0), 1.0), text=f"Probabilitas ganas {p_ganas:.1%} "
                                                      f"(threshold {threshold:.0%})")
        st.caption("Hasil model hanya untuk edukasi. Konsultasikan hasil pemeriksaan "
                   "sebenarnya ke tenaga medis.")

        with st.expander("Lihat 2 fitur turunan yang dihitung otomatis"):
            st.dataframe(row[["radius_worst_ratio", "concavity_worst_ratio"]],
                         hide_index=True)

# ----------------------------------------------------------------------------
# Tab Cara Pakai
# ----------------------------------------------------------------------------
with tab_cara:
    st.subheader("Cara menggunakan aplikasi")
    st.markdown("""
1. Buka tab **🔍 Prediksi**.
2. Klik **Isi contoh tumor jinak / ganas** untuk mencoba cepat, atau geser slider
   untuk memasukkan 30 nilai pengukuran sendiri.
3. (Opsional) Atur **threshold** di sidebar kiri.
4. Klik **Prediksi Sekarang**.
5. Baca hasil: klasifikasi (risiko tinggi/rendah) dan probabilitas ganas.

**Arti 3 kelompok fitur**

| Kelompok | Arti |
|---|---|
| Rata-rata (mean) | Nilai rata-rata dari seluruh inti sel pada citra |
| Standard error | Variasi (galat baku) nilai tersebut |
| Terburuk (worst) | Rata-rata dari 3 nilai terbesar (bagian paling ekstrem) |

Sepuluh ukuran dasar: *radius, texture, perimeter, area, smoothness, compactness,
concavity, concave points, symmetry, fractal dimension*.
""")

# ----------------------------------------------------------------------------
# Tab Data
# ----------------------------------------------------------------------------
with tab_data:
    st.subheader("Dataset Breast Cancer Wisconsin (Diagnostic)")
    a, b, c = st.columns(3)
    a.metric("Jumlah sampel", len(df))
    b.metric("Jumlah fitur", len(FITUR_ASLI))
    c.metric("Proporsi ganas", f"{df['target'].mean():.1%}")

    dist = df["target"].map({0: "Jinak", 1: "Ganas"}).value_counts()
    st.markdown("**Sebaran target**")
    st.bar_chart(dist)

    st.markdown("**Cuplikan data** (`target`: 0 = jinak, 1 = ganas)")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("**Statistik deskriptif**")
    st.dataframe(df.describe().T, use_container_width=True)

    korelasi = (df.corr()["target"].drop("target").abs()
                .sort_values(ascending=False).head(10))
    st.markdown("**10 fitur paling berkorelasi dengan target**")
    st.bar_chart(korelasi)

# ----------------------------------------------------------------------------
# Tab Model
# ----------------------------------------------------------------------------
with tab_model:
    st.subheader("Perbandingan model")
    ev = metrics["evaluasi"]
    tabel = pd.DataFrame({
        n: {"Akurasi": m["akurasi"], "Precision": m["precision"], "Recall": m["recall"],
            "F1": m["f1"], "ROC-AUC": m["roc_auc"]} for n, m in ev.items()}).T
    st.dataframe(tabel.style.format("{:.4f}"), use_container_width=True)
    st.success(f"Model terpilih: **{metrics['model_terbaik']}** "
               f"(recall tertinggi, lalu F1).")
    st.caption(f"Data latih: {metrics['n_train']} sampel · data uji: {metrics['n_test']} sampel · "
               "tuning GridSearchCV 5-fold dengan scoring recall.")

    st.markdown("**Confusion matrix model terpilih (data uji)**")
    cm = ev[metrics["model_terbaik"]]["confusion"]
    st.dataframe(pd.DataFrame(
        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
        index=["Asli: Jinak", "Asli: Ganas"],
        columns=["Prediksi: Jinak", "Prediksi: Ganas"]))
    st.markdown(f"Kasus kanker yang terlewat (false negative): **{cm['fn']}** "
                f"dari {cm['fn'] + cm['tp']}.")

    st.markdown("""
**Mengapa recall jadi prioritas?** Pasien kanker yang terdeteksi sehat (false negative)
jauh lebih berbahaya daripada tumor jinak yang disarankan cek ulang (false positive).
""")

# ----------------------------------------------------------------------------
# Tab Tentang
# ----------------------------------------------------------------------------
with tab_tentang:
    st.subheader("Tentang proyek")
    st.markdown("""
Mini project Machine Learning end-to-end (CRISP-DM): EDA, preprocessing, feature engineering,
training & tuning 3 algoritma (Logistic Regression, Random Forest, SVM RBF), evaluasi, dan deployment
dengan Streamlit.

**Dibuat oleh:** (isi nama) · NPM (isi NPM) · Kelas (isi kelas)

**Sumber data:** Wolberg, Street & Mangasarian, *Breast Cancer Wisconsin (Diagnostic)*,
UCI Machine Learning Repository (tersedia juga lewat `scikit-learn`).

**Disclaimer:** aplikasi ini murni untuk pembelajaran dan bukan alat diagnosis medis.
""")
