from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="WDBC | Breast Cancer Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

ANGGOTA_KELOMPOK = "Kelompok 7"
ANGGOTA = [
    ("Fitri Oktapia", "241011400580"),
    ("Muhammad Afrizal Alamsyah", "241011401617"),
    ("Sulistia Ramadhani", "241011400580"),
]
RANDOM_STATE = 42
TEST_SIZE = 0.25
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "wdbc.data"

# Palet warna konsisten: teal untuk Benign, merah-oranye untuk Malignant
WARNA_B = "#0b7a71"
WARNA_M = "#c4432a"
WARNA_NETRAL = "#1687a7"
WARNA_TEKS = "#18344e"

NAMA_KOLOM = [
    "id", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
]
FITUR_UTAMA = [
    "radius_mean", "texture_mean", "concavity_mean",
    "concave_points_mean", "area_worst", "concave_points_worst",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c9d6e2",
        "axes.labelcolor": WARNA_TEKS,
        "xtick.color": "#4a5d70",
        "ytick.color": "#4a5d70",
        "axes.titleweight": "bold",
        "axes.titlecolor": WARNA_TEKS,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# ============================================================
# STYLE
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f8fc; }

    /* Sidebar: hanya teks navigasi yang diputihkan, bukan input widget */
    [data-testid="stSidebar"] {
        background: #10243a;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label div {
        color: #edf4fb !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 7px 10px;
        border-radius: 9px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.09);
    }
    .brand {
        padding: 8px 4px 22px 4px;
        border-bottom: 1px solid rgba(255,255,255,.15);
        margin-bottom: 22px;
    }
    .brand-mark {
        display: inline-flex; width: 42px; height: 42px;
        align-items: center; justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg,#22b8a7,#1687a7);
        font-size: 22px; margin-bottom: 12px;
    }
    .brand-name {
        font-family: 'Manrope', sans-serif; font-size: 18px;
        font-weight: 800; color: white; margin: 0;
    }
    .brand-caption {
        color: #a9bdcf; font-size: 11px; letter-spacing: 1.4px;
        text-transform: uppercase; margin-top: 4px;
    }
    .hero {
        background: linear-gradient(120deg,#0e2740 0%,#124a5f 58%,#14706b 100%);
        padding: 34px 36px; border-radius: 20px; color: white;
        margin-bottom: 24px; box-shadow: 0 12px 28px rgba(16,43,70,.12);
    }
    .hero-kicker {
        color: #c9f6ef; text-transform: uppercase; letter-spacing: 2px;
        font-size: 11px; font-weight: 700; margin-bottom: 10px;
    }
    .hero h1 {
        color: white !important; font-family: 'Manrope', sans-serif;
        font-size: clamp(25px,4vw,38px); line-height: 1.2;
        margin: 0; font-weight: 800;
    }
    .hero p {
        color: #f2fbfc; font-size: 15.5px; margin: 12px 0 0 0; max-width: 760px;
    }
    .section-title {
        font-family: 'Manrope', sans-serif; color: #18344e;
        font-size: 20px; font-weight: 800; margin: 14px 0 4px 0;
    }
    .section-subtitle { color: #4a5d70; font-size: 14px; margin-bottom: 14px; }
    .metric-card {
        background: white; border: 1px solid #e5edf4; border-radius: 15px;
        padding: 17px 18px; min-height: 112px;
        box-shadow: 0 4px 14px rgba(25,55,85,.035);
    }
    .metric-label { color: #3f5266; font-size: 12.5px; font-weight: 700; margin-bottom: 8px; }
    .metric-value {
        color: #18344e; font-family: 'Manrope', sans-serif;
        font-size: 27px; font-weight: 800; line-height: 1.2;
    }
    .metric-note { color: #5b6b7c; font-size: 12px; margin-top: 6px; }
    .info-panel {
        background: white; border: 1px solid #e5edf4; border-radius: 15px;
        padding: 20px; margin: 10px 0;
    }
    .info-panel h3 {
        color: #18344e; font-family: 'Manrope', sans-serif;
        font-size: 16px; margin: 0 0 8px 0;
    }
    .info-panel p { color: #34495e; font-size: 14px; margin: 0; line-height: 1.65; }
    .insight {
        background: #eaf6f5; border-left: 4px solid #159b91;
        border-radius: 8px; padding: 12px 16px; margin: 12px 0;
        color: #18344e; font-size: 14px; line-height: 1.6;
    }
    .result-box {
        border-radius: 16px; padding: 22px 26px; margin: 12px 0; color: white;
    }
    .result-box.benign { background: linear-gradient(120deg,#0a5f58,#0b7a71); }
    .result-box.malignant { background: linear-gradient(120deg,#8f2616,#c4432a); }
    .result-box .label {
        font-size: 12px; letter-spacing: 1.5px; text-transform: uppercase; opacity: 1; font-weight: 600;
    }
    .result-box .value {
        font-family: 'Manrope', sans-serif; font-size: 30px; font-weight: 800;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #e5edf4; border-radius: 12px; overflow: hidden;
    }
    div.stButton > button, div.stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg,#0f6f7a,#0d766f);
        color: white; border: 0; border-radius: 10px;
        padding: 10px 22px; font-weight: 700;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #0b565f; color: white; border: 0;
    }
    /* Kartu metrik bawaan Streamlit dibuat senada dengan kartu kustom */
    [data-testid="stMetric"] {
        background: white; border: 1px solid #e5edf4; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 4px 14px rgba(25,55,85,.035);
    }
    [data-testid="stMetricLabel"] p { color: #3f5266; font-weight: 700; font-size: 13px; }
    [data-testid="stMetricValue"] {
        color: #18344e; font-family: 'Manrope', sans-serif; font-weight: 800;
    }
    .metric-card, .info-panel { transition: transform .15s ease, box-shadow .15s ease; }
    .metric-card:hover, .info-panel:hover {
        transform: translateY(-2px); box-shadow: 0 8px 20px rgba(25,55,85,.08);
    }
    .stApp [data-testid="stCaptionContainer"] { color: #4a5d70; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600; border-radius: 10px 10px 0 0; padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] { color: #137f8b; }
    .guide-step {
        display: flex; gap: 12px; align-items: flex-start; margin: 8px 0;
        color: #2c3e50; font-size: 14px; line-height: 1.55;
    }
    .guide-num {
        flex: 0 0 26px; height: 26px; border-radius: 50%;
        background: #0f6f7a; color: white;
        font-weight: 700; font-size: 12px; display: flex;
        align-items: center; justify-content: center;
    }
    .footer {
        color: #5b6b7c; font-size: 12px; text-align: center;
        padding: 22px 0 8px 0;
    }
    @media (max-width: 700px) {
        .hero { padding: 25px 22px; }
        .metric-card { min-height: 96px; }
    }
    /* Warna teks utama pada halaman (di luar sidebar dan hero/result-box) */
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMain"] [data-testid="stMarkdownContainer"] span {
        color: #111827 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def hero(judul, deskripsi, kicker="BREAST CANCER DATA ANALYTICS"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <h1>{judul}</h1>
            <p>{deskripsi}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(judul, deskripsi=None):
    st.markdown(f'<div class="section-title">{judul}</div>', unsafe_allow_html=True)
    if deskripsi:
        st.markdown(f'<div class="section-subtitle">{deskripsi}</div>', unsafe_allow_html=True)


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


ARTI_DASAR = {
    "radius": "jari-jari inti sel",
    "texture": "variasi tingkat keabuan pada citra",
    "perimeter": "keliling inti sel",
    "area": "luas inti sel",
    "smoothness": "kehalusan tepi inti sel",
    "compactness": "kekompakan bentuk inti sel",
    "concavity": "tingkat cekungan pada tepi inti sel",
    "concave_points": "jumlah titik cekung pada tepi inti sel",
    "symmetry": "kesimetrisan bentuk inti sel",
    "fractal_dimension": "kerumitan garis tepi inti sel",
}
ARTI_JENIS = {
    "mean": "rata-rata",
    "se": "variasi pengukuran / standard error",
    "worst": "nilai terburuk atau terbesar",
}


def arti_fitur(nama):
    """Penjelasan singkat bahasa Indonesia untuk nama fitur, mis. radius_mean."""
    dasar, jenis = nama.rsplit("_", 1)
    return f"{ARTI_DASAR[dasar].capitalize()} ({ARTI_JENIS[jenis]})"


def label_fitur(nama):
    return f"{nama} — {arti_fitur(nama)}"


def insight(teks):
    st.markdown(f'<div class="insight">{teks}</div>', unsafe_allow_html=True)


def tampilkan_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def rapikan(ax):
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)


# ============================================================
# DATA DAN MODEL
# ============================================================
def buat_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


@st.cache_data
def muat_data():
    data = pd.read_csv(DATA_PATH, header=None, names=NAMA_KOLOM)
    data["Status"] = data["diagnosis"].map(
        {"B": "Benign (Jinak)", "M": "Malignant (Ganas)"}
    )
    return data


@st.cache_resource
def latih_model():
    data = muat_data()
    X_data = data[NAMA_KOLOM[2:]]
    y_data = data["diagnosis"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_data
    )
    pipeline = buat_pipeline(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
    pipeline.fit(X_tr, y_tr)
    return pipeline, X_tr, X_te, y_tr, y_te


def daftar_model():
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }


@st.cache_data
def hitung_cross_validation():
    data = muat_data()
    X_data = data[NAMA_KOLOM[2:]]
    y_data = (data["diagnosis"] == "M").astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    hasil = cross_validate(
        buat_pipeline(LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        X_data, y_data, cv=skf,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    )
    tabel = pd.DataFrame(
        {
            "Fold": [f"Fold {i}" for i in range(1, 6)],
            "Accuracy": hasil["test_accuracy"],
            "Precision": hasil["test_precision"],
            "Recall": hasil["test_recall"],
            "F1-Score": hasil["test_f1"],
            "AUC": hasil["test_roc_auc"],
        }
    )
    return tabel


@st.cache_data
def bandingkan_model():
    data = muat_data()
    X_data = data[NAMA_KOLOM[2:]]
    y_data = data["diagnosis"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_data, y_data, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_data
    )
    y_cv = (y_data == "M").astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baris = []
    for nama, est in daftar_model().items():
        pipe = buat_pipeline(est)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        if hasattr(pipe, "predict_proba"):
            skor = pipe.predict_proba(X_te)[:, list(pipe.classes_).index("M")]
        else:  # SVC tanpa probability: kelas positif (M) adalah classes_[1]
            skor = pipe.decision_function(X_te)
        cv = cross_validate(buat_pipeline(est), X_data, y_cv, cv=skf, scoring="accuracy")
        baris.append(
            {
                "Model": nama,
                "Accuracy": accuracy_score(y_te, pred),
                "Precision (M)": precision_score(y_te, pred, pos_label="M"),
                "Recall (M)": recall_score(y_te, pred, pos_label="M"),
                "F1 (M)": f1_score(y_te, pred, pos_label="M"),
                "AUC": roc_auc_score(y_te == "M", skor),
                "CV Acc (mean)": cv["test_score"].mean(),
                "CV Acc (std)": cv["test_score"].std(),
            }
        )
    return pd.DataFrame(baris).sort_values("F1 (M)", ascending=False).reset_index(drop=True)


if not DATA_PATH.exists():
    st.error("Dataset wdbc.data tidak ditemukan. Pastikan file berada satu folder dengan main.py.")
    st.stop()

try:
    df = muat_data()
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

if df.shape != (569, 33):
    st.error(f"Ukuran dataset tidak sesuai. Data terbaca {df.shape}, seharusnya (569, 33).")
    st.stop()

fitur = NAMA_KOLOM[2:]
X = df[fitur]
y = df["diagnosis"]
model, X_train, X_test, y_train, y_test = latih_model()

jumlah_b = int((y == "B").sum())
jumlah_m = int((y == "M").sum())
akurasi = accuracy_score(y_test, model.predict(X_test))


# ============================================================
# HALAMAN BERANDA
# ============================================================
def halaman_beranda():
    hero(
        "Memahami Data. Mendukung Analisis.",
        "Tujuan proyek: memprediksi apakah sel tumor payudara jinak (benign) atau ganas "
        "(malignant) dari 30 pengukuran citra sel, memakai dataset Breast Cancer Wisconsin "
        "dan algoritma Logistic Regression.",
    )
    st.caption(f"Disusun oleh {ANGGOTA_KELOMPOK}  ·  Praktikum Machine Learning")

    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown(
            """
            <div class="info-panel">
                <h3>Cara menjelajahi dashboard ini</h3>
                <div class="guide-step"><div class="guide-num">1</div><div><b>Tentang Dataset</b> — kenali data dan arti tiap pengukuran.</div></div>
                <div class="guide-step"><div class="guide-num">2</div><div><b>Eksplorasi Data</b> — lihat perbedaan sel jinak dan ganas lewat grafik.</div></div>
                <div class="guide-step"><div class="guide-num">3</div><div><b>Modelling &amp; Evaluasi</b> — cek seberapa baik model menebak.</div></div>
                <div class="guide-step"><div class="guide-num">4</div><div><b>Simulasi Prediksi</b> — coba ubah nilai dan lihat tebakan model.</div></div>
                <div class="guide-step"><div class="guide-num">5</div><div><b>Kesimpulan</b> — ringkasan temuan dan keterbatasan.</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            "<div class='info-panel'><h3>Anggota Kelompok</h3><p>"
            + "<br>".join(f"{nama}<br><span style='color:#4a5d70'>{nim}</span><br>" for nama, nim in ANGGOTA)
            + "</p></div>",
            unsafe_allow_html=True,
        )

    y_pred = model.predict(X_test)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL SAMPEL", f"{len(df):,}", "Data pada dataset WDBC")
    with c2:
        metric_card("FITUR NUMERIK", str(len(fitur)), "Variabel pengukuran inti sel")
    with c3:
        metric_card("MISSING VALUE", str(int(df[NAMA_KOLOM].isna().sum().sum())), "Pada kolom dataset asli")
    with c4:
        metric_card("AKURASI MODEL", f"{akurasi * 100:.2f}%", "Data testing · Logistic Regression")

    st.write("")
    d1, d2, d3 = st.columns(3)
    with d1:
        metric_card(
            "RECALL (MALIGNANT)",
            f"{recall_score(y_test, y_pred, pos_label='M') * 100:.2f}%",
            "Kemampuan menangkap kasus ganas",
        )
    with d2:
        metric_card(
            "PRECISION (MALIGNANT)",
            f"{precision_score(y_test, y_pred, pos_label='M') * 100:.2f}%",
            "Ketepatan prediksi kelas ganas",
        )
    with d3:
        metric_card("KOMPOSISI KELAS", f"{jumlah_b} : {jumlah_m}", "Benign : Malignant")

    section("Alur Proyek", "Tahapan pengolahan data yang diterapkan pada aplikasi.")
    a, b = st.columns(2)
    with a:
        st.markdown(
            """
            <div class="info-panel">
                <h3>01 · Dataset</h3>
                <p>Menggunakan Breast Cancer Wisconsin (Diagnostic) yang berisi 569 sampel
                dan 30 fitur numerik hasil pengukuran inti sel.</p>
            </div>
            <div class="info-panel">
                <h3>02 · Eksplorasi Data</h3>
                <p>Distribusi kelas, statistik deskriptif, perbandingan fitur per diagnosis,
                dan korelasi antarfitur.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="info-panel">
                <h3>03 · Pemodelan</h3>
                <p>Data dibagi 75% training dan 25% testing. StandardScaler digabung dengan
                Logistic Regression dalam satu pipeline, lalu dibandingkan dengan KNN, SVM,
                dan Random Forest.</p>
            </div>
            <div class="info-panel">
                <h3>04 · Evaluasi dan Prediksi</h3>
                <p>Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC,
                cross-validation 5-fold, dan feature importance.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    section("Komposisi Diagnosis", "Perbandingan jumlah data berdasarkan label pada dataset.")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    nilai = [jumlah_b, jumlah_m]
    bar = ax.barh(["Benign (Jinak)", "Malignant (Ganas)"], nilai, color=[WARNA_B, WARNA_M])
    for b_, n in zip(bar, nilai):
        ax.text(n + 4, b_.get_y() + b_.get_height() / 2, f"{n} ({n / len(df) * 100:.1f}%)", va="center")
    ax.set_xlim(0, max(nilai) * 1.2)
    ax.set_xlabel("Jumlah sampel")
    rapikan(ax)
    fig.tight_layout()
    tampilkan_fig(fig)

    st.info(
        "Catatan: aplikasi ini merupakan proyek pembelajaran machine learning. "
        "Hasil model bukan diagnosis medis dan tidak dapat menggantikan pemeriksaan tenaga kesehatan."
    )


# ============================================================
# HALAMAN DATASET
# ============================================================
def halaman_dataset():
    hero(
        "Tentang Dataset",
        "Mengenal struktur, variabel, dan distribusi data yang digunakan dalam proses klasifikasi.",
        "DATA OVERVIEW",
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Sampel", f"{len(df):,}")
    c2.metric("Jumlah Kolom Asli", "32")
    c3.metric("Jumlah Fitur", f"{len(fitur)}")

    section("Mengenal Dataset")
    st.markdown(
        """
        Dataset **Breast Cancer Wisconsin (Diagnostic)** berisi hasil pengukuran
        karakteristik inti sel dari citra massa payudara. Setiap baris merepresentasikan
        satu sampel, sedangkan kolom diagnosis menjadi label target klasifikasi.
        """
    )
    st.markdown(
        """
        - **B (Benign):** label jinak.
        - **M (Malignant):** label ganas.
        - **Mean:** nilai rata-rata pengukuran.
        - **SE:** standard error dari pengukuran.
        - **Worst:** nilai terburuk atau terbesar dari pengukuran.
        """
    )

    section("Kelompok Fitur", "Sepuluh jenis pengukuran, masing-masing dalam tiga versi (mean, SE, worst).")
    arti_fitur = pd.DataFrame(
        {
            "Pengukuran": [
                "Radius", "Texture", "Perimeter", "Area", "Smoothness",
                "Compactness", "Concavity", "Concave points", "Symmetry",
                "Fractal dimension",
            ],
            "Keterangan": [
                "Rata-rata jarak dari pusat ke titik pada tepi inti sel",
                "Variasi nilai skala abu-abu pada citra",
                "Keliling inti sel",
                "Luas inti sel",
                "Variasi lokal panjang radius",
                "Ukuran kekompakan bentuk inti sel",
                "Tingkat keparahan bagian cekung pada kontur",
                "Jumlah titik cekung pada kontur",
                "Tingkat kesimetrisan inti sel",
                "Ukuran kompleksitas bentuk kontur",
            ],
        }
    )
    st.dataframe(arti_fitur, hide_index=True)

    section("Contoh Data", "Sepuluh baris pertama dari dataset.")
    st.dataframe(df[NAMA_KOLOM].head(10), hide_index=True)

    section("Distribusi Diagnosis")
    left, right = st.columns([1, 2])
    with left:
        st.metric("Benign (Jinak)", f"{jumlah_b} ({jumlah_b / len(df) * 100:.1f}%)")
        st.metric("Malignant (Ganas)", f"{jumlah_m} ({jumlah_m / len(df) * 100:.1f}%)")
    with right:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.pie(
            [jumlah_b, jumlah_m],
            labels=["Benign", "Malignant"],
            colors=[WARNA_B, WARNA_M],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.45, "edgecolor": "white"},
            textprops={"color": WARNA_TEKS},
        )
        ax.axis("equal")
        fig.tight_layout()
        tampilkan_fig(fig)


# ============================================================
# HALAMAN EKSPLORASI DATA
# ============================================================
def halaman_eksplorasi():
    hero(
        "Eksplorasi Data",
        "Gunakan filter untuk melihat karakteristik sampel dan pola pada fitur dataset.",
        "DATA EXPLORATION",
    )

    section("Filter Data")
    f1, f2, f3 = st.columns(3)
    pilihan_diagnosis = f1.selectbox("Diagnosis", ["Semua", "Benign (B)", "Malignant (M)"])
    r_min = float(np.floor(df["radius_mean"].min()))
    r_max = float(np.ceil(df["radius_mean"].max()))
    radius = f2.slider("Rentang radius_mean", r_min, r_max, (r_min, r_max))
    a_min = float(np.floor(df["area_mean"].min()))
    a_max = float(np.ceil(df["area_mean"].max()))
    luas = f3.slider("Rentang area_mean", a_min, a_max, (a_min, a_max), step=10.0)

    data = df[df["radius_mean"].between(*radius) & df["area_mean"].between(*luas)]
    if pilihan_diagnosis == "Benign (B)":
        data = data[data["diagnosis"] == "B"]
    elif pilihan_diagnosis == "Malignant (M)":
        data = data[data["diagnosis"] == "M"]

    if data.empty:
        st.warning("Tidak ada data yang sesuai dengan filter. Silakan ubah rentang filter.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Sampel", f"{len(data)}")
    m2.metric("Persentase Malignant", f"{(data['diagnosis'] == 'M').mean() * 100:.1f}%")
    m3.metric("Rata-rata Radius", f"{data['radius_mean'].mean():.2f}")
    m4.metric("Rata-rata Area", f"{data['area_mean'].mean():.1f}")

    tab_tabel, tab_dist, tab_korelasi, tab_stat = st.tabs(
        ["📋 Tabel Data", "📊 Distribusi Fitur", "🔗 Korelasi", "📐 Statistik"]
    )

    with tab_tabel:
        semua_kolom = st.checkbox("Tampilkan semua kolom", value=False)
        kolom_utama = [
            "id", "Status", "radius_mean", "texture_mean",
            "perimeter_mean", "area_mean", "smoothness_mean",
        ]
        kolom_tampil = NAMA_KOLOM + ["Status"] if semua_kolom else kolom_utama
        st.dataframe(data[kolom_tampil], hide_index=True)
        st.download_button(
            "⬇️ Unduh data hasil filter (CSV)",
            data=data[NAMA_KOLOM].to_csv(index=False).encode("utf-8"),
            file_name="wdbc_filter.csv",
            mime="text/csv",
        )

    with tab_dist:
        fitur_pilihan = st.selectbox(
            "Pilih fitur", fitur, index=fitur.index("radius_mean"), format_func=label_fitur
        )
        b_vals = data.loc[data["diagnosis"] == "B", fitur_pilihan]
        m_vals = data.loc[data["diagnosis"] == "M", fitur_pilihan]

        k1, k2 = st.columns(2)
        with k1:
            st.markdown("**Histogram per diagnosis**")
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            bins = np.histogram_bin_edges(data[fitur_pilihan], bins=25)
            ax.hist(b_vals, bins=bins, alpha=0.7, color=WARNA_B, label="Benign")
            ax.hist(m_vals, bins=bins, alpha=0.7, color=WARNA_M, label="Malignant")
            ax.set_xlabel(fitur_pilihan)
            ax.set_ylabel("Frekuensi")
            ax.legend(frameon=False)
            rapikan(ax)
            fig.tight_layout()
            tampilkan_fig(fig)
        with k2:
            st.markdown("**Box plot per diagnosis**")
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            kumpulan = [v for v in (b_vals, m_vals) if len(v) > 0]
            label = [n for n, v in (("Benign", b_vals), ("Malignant", m_vals)) if len(v) > 0]
            warna = [c for c, v in ((WARNA_B, b_vals), (WARNA_M, m_vals)) if len(v) > 0]
            bp = ax.boxplot(kumpulan, patch_artist=True, tick_labels=label)
            for kotak, c in zip(bp["boxes"], warna):
                kotak.set_facecolor(c)
                kotak.set_alpha(0.7)
            for med in bp["medians"]:
                med.set_color(WARNA_TEKS)
            ax.set_ylabel(fitur_pilihan)
            rapikan(ax)
            fig.tight_layout()
            tampilkan_fig(fig)

        st.markdown("**Hubungan dua fitur (scatter plot)**")
        s1, s2 = st.columns(2)
        fx = s1.selectbox(
            "Sumbu X", fitur, index=fitur.index("radius_mean"), key="sx", format_func=label_fitur
        )
        fy = s2.selectbox(
            "Sumbu Y", fitur, index=fitur.index("area_mean"), key="sy", format_func=label_fitur
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.scatter(data.loc[data["diagnosis"] == "B", fx], data.loc[data["diagnosis"] == "B", fy],
                   s=22, alpha=0.65, color=WARNA_B, label="Benign")
        ax.scatter(data.loc[data["diagnosis"] == "M", fx], data.loc[data["diagnosis"] == "M", fy],
                   s=22, alpha=0.65, color=WARNA_M, label="Malignant")
        ax.set_xlabel(fx)
        ax.set_ylabel(fy)
        ax.legend(frameon=False)
        rapikan(ax)
        fig.tight_layout()
        tampilkan_fig(fig)

    with tab_korelasi:
        grup = st.radio(
            "Kelompok fitur",
            ["Mean (10 fitur)", "SE (10 fitur)", "Worst (10 fitur)"],
            horizontal=True,
        )
        idx = {"Mean": 0, "SE": 10, "Worst": 20}[grup.split(" ")[0]]
        kolom_k = fitur[idx: idx + 10]
        korelasi = data[kolom_k].corr()
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        im = ax.imshow(korelasi.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(kolom_k)))
        ax.set_yticks(range(len(kolom_k)))
        ax.set_xticklabels(kolom_k, rotation=45, ha="right")
        ax.set_yticklabels(kolom_k)
        for i in range(len(kolom_k)):
            for j in range(len(kolom_k)):
                v = korelasi.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 else WARNA_TEKS)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        tampilkan_fig(fig)
        insight(
            "<b>Cara membaca:</b> nilai mendekati +1 berarti dua fitur naik bersamaan, mendekati -1 "
            "berarti berlawanan. Radius, perimeter, dan area berkorelasi sangat tinggi karena "
            "ketiganya menggambarkan ukuran inti sel. Korelasi setinggi ini (multikolinearitas) "
            "perlu diperhatikan saat menafsirkan koefisien model linear."
        )

    with tab_stat:
        st.markdown("**Statistik deskriptif (mengikuti filter)**")
        pilih_stat = st.multiselect(
            "Pilih fitur", fitur, default=fitur[:6], key="stat_fitur", format_func=label_fitur
        )
        if pilih_stat:
            st.dataframe(data[pilih_stat].describe().T.round(4))
        st.markdown("**Rata-rata fitur per diagnosis**")
        pilih_rata = st.selectbox(
            "Fitur", fitur, index=fitur.index("area_mean"), key="rata_fitur", format_func=label_fitur
        )
        rata = data.groupby("Status")[pilih_rata].mean()
        fig, ax = plt.subplots(figsize=(6, 3))
        warna_rata = [WARNA_B if "Benign" in s else WARNA_M for s in rata.index]
        ax.bar(rata.index, rata.values, color=warna_rata)
        for i, v in enumerate(rata.values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
        ax.set_ylabel(pilih_rata)
        rapikan(ax)
        fig.tight_layout()
        tampilkan_fig(fig)


# ============================================================
# HALAMAN MODELLING DAN EVALUASI
# ============================================================
def halaman_modelling():
    hero(
        "Modelling & Evaluasi",
        "Mengukur performa Logistic Regression pada data testing yang tidak digunakan saat pelatihan.",
        "MODEL PERFORMANCE",
    )
    y_pred = model.predict(X_test)
    indeks_m = list(model.classes_).index("M")
    skor_m = model.predict_proba(X_test)[:, indeks_m]
    auc = roc_auc_score(y_test == "M", skor_m)

    section("Pembagian Data")
    p1, p2, p3 = st.columns(3)
    p1.metric("Data Training", f"{len(X_train)} baris")
    p2.metric("Data Testing", f"{len(X_test)} baris")
    p3.metric("Jumlah Fitur", f"{X_train.shape[1]}")
    st.caption(
        f"Pembagian 75:25 · random_state={RANDOM_STATE} · stratify digunakan "
        "untuk menjaga proporsi kelas."
    )

    with st.expander("Lihat proses standardisasi dan potongan kode model"):
        st.markdown(
            """
            - **StandardScaler** menyamakan skala fitur dengan rata-rata 0 dan standar deviasi 1.
            - Scaler dipelajari dari data training, kemudian diterapkan pada data testing
              sehingga tidak terjadi kebocoran data (*data leakage*).
            - Pipeline menggabungkan standardisasi dan Logistic Regression.
            """
        )
        st.code(
            "model = Pipeline([\n"
            "    ('scaler', StandardScaler()),\n"
            "    ('model', LogisticRegression(max_iter=3000, random_state=42)),\n"
            "])\n"
            "model.fit(X_train, y_train)",
            language="python",
        )

    tab_eval, tab_imp, tab_cv, tab_banding = st.tabs(
        ["🎯 Evaluasi", "⭐ Feature Importance", "🔁 Cross-Validation", "⚖️ Perbandingan Model"]
    )

    with tab_eval:
        section("Metrik Evaluasi", "Kelas positif untuk Precision, Recall, dan F1-Score adalah M (Malignant).")
        e1, e2, e3, e4, e5 = st.columns(5)
        acc_v = accuracy_score(y_test, y_pred)
        prec_v = precision_score(y_test, y_pred, pos_label="M")
        rec_v = recall_score(y_test, y_pred, pos_label="M")
        e1.metric("Accuracy", f"{acc_v:.4f}", help="Persentase tebakan yang benar dari seluruh data testing.")
        e2.metric("Precision", f"{prec_v:.4f}", help="Kalau model bilang ganas, seberapa sering benar-benar ganas.")
        e3.metric("Recall", f"{rec_v:.4f}", help="Dari semua kasus ganas, berapa yang berhasil terdeteksi.")
        e4.metric("F1-Score", f"{f1_score(y_test, y_pred, pos_label='M'):.4f}", help="Gabungan Precision dan Recall dalam satu angka.")
        e5.metric("AUC", f"{auc:.4f}", help="Kemampuan membedakan jinak dan ganas. 1,0 sempurna, 0,5 sama dengan menebak.")

        with st.expander("💡 Apa arti angka-angka ini? (bahasa sederhana)"):
            st.markdown(
                f"""
                - **Accuracy:** dari 100 sampel, sekitar **{acc_v * 100:.0f}** ditebak dengan benar.
                - **Recall:** dari 100 kasus ganas, sekitar **{rec_v * 100:.0f}** berhasil terdeteksi.
                  Ini yang paling penting, karena kasus ganas yang terlewat paling berbahaya.
                - **Precision:** dari 100 sampel yang diprediksi ganas, sekitar **{prec_v * 100:.0f}**
                  memang benar-benar ganas.
                - **AUC:** nilai mendekati 1 berarti model sangat baik memisahkan kedua kelas.
                """
            )

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=["B", "M"]).ravel()
        insight(
            f"<b>Interpretasi:</b> pada kasus deteksi kanker, <b>Recall</b> paling penting karena "
            f"kesalahan terburuk adalah ganas yang terlewat (False Negative). Model menemukan "
            f"{tp} dari {tp + fn} kasus ganas di data testing (FN = {fn}), sedangkan {fp} kasus jinak "
            f"salah diprediksi ganas (FP = {fp}). Accuracy saja kurang cukup karena kedua jenis "
            f"kesalahan punya dampak yang tidak sama."
        )

        section("Classification Report")
        laporan = classification_report(
            y_test, y_pred, labels=["B", "M"], output_dict=True, zero_division=0
        )
        st.dataframe(pd.DataFrame(laporan).T.round(4))

        kiri, kanan = st.columns(2)
        with kiri:
            section("Confusion Matrix")
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                y_test, y_pred, labels=["B", "M"],
                display_labels=["Benign", "Malignant"],
                ax=ax_cm, cmap="GnBu", colorbar=False,
            )
            ax_cm.set_xlabel("Prediksi")
            ax_cm.set_ylabel("Aktual")
            fig_cm.tight_layout()
            tampilkan_fig(fig_cm)
            st.caption(f"TN: {tn} · FP: {fp} · FN: {fn} · TP: {tp}")
            insight(
                "<b>Cara membaca:</b> baris = kenyataan, kolom = tebakan model. Kotak diagonal "
                "(kiri atas dan kanan bawah) adalah tebakan benar. Kotak di luar diagonal adalah "
                "kesalahan, dan yang paling dihindari adalah <i>ganas yang diprediksi jinak</i>."
            )
        with kanan:
            section("Kurva ROC")
            fpr, tpr, _ = roc_curve(y_test == "M", skor_m)
            fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
            ax_roc.plot(fpr, tpr, color=WARNA_B, lw=2.2, label=f"Logistic Regression (AUC = {auc:.3f})")
            ax_roc.fill_between(fpr, tpr, alpha=0.12, color=WARNA_B)
            ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Tebakan acak")
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(loc="lower right", frameon=False)
            rapikan(ax_roc)
            fig_roc.tight_layout()
            tampilkan_fig(fig_roc)
            insight(
                "<b>Cara membaca:</b> semakin kurva melengkung ke pojok kiri atas, semakin baik "
                "model. Garis putus-putus adalah tebakan acak, jadi kurva harus jauh di atasnya."
            )

    with tab_imp:
        section(
            "Feature Importance",
            "Koefisien Logistic Regression pada fitur yang sudah distandardisasi.",
        )
        koef = pd.Series(model.named_steps["model"].coef_[0], index=fitur)
        n_top = st.slider("Jumlah fitur teratas", 5, 20, 10)
        top = koef.reindex(koef.abs().sort_values(ascending=False).index).head(n_top)[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.42 * n_top + 1.5))
        ax.barh(top.index, top.values, color=[WARNA_M if v > 0 else WARNA_B for v in top.values])
        ax.axvline(0, color=WARNA_TEKS, lw=0.8)
        ax.set_xlabel("Koefisien (ke kanan: condong Malignant, ke kiri: condong Benign)")
        rapikan(ax)
        fig.tight_layout()
        tampilkan_fig(fig)
        insight(
            "<b>Cara membaca:</b> koefisien positif mendorong prediksi ke <b>Malignant</b>, "
            "koefisien negatif ke <b>Benign</b>. Semakin panjang batang, semakin besar pengaruhnya. "
            "Karena fitur saling berkorelasi tinggi, pengaruhnya bisa terbagi antar fitur serupa, "
            "sehingga urutan sebaiknya dibaca sebagai petunjuk, bukan bukti sebab-akibat."
        )

    with tab_cv:
        section(
            "Cross-Validation 5-Fold",
            "Evaluasi lebih stabil karena data diuji pada 5 pembagian berbeda (stratified).",
        )
        cv = hitung_cross_validation()
        ringkas = pd.DataFrame(
            {
                "Mean": cv.drop(columns="Fold").mean(),
                "Std": cv.drop(columns="Fold").std(),
            }
        ).T
        cv_tampil = pd.concat([cv.set_index("Fold"), ringkas]).round(4)
        st.dataframe(cv_tampil)
        c_acc = cv["Accuracy"]
        insight(
            f"Rata-rata accuracy 5-fold: <b>{c_acc.mean() * 100:.2f}%</b> "
            f"(± {c_acc.std() * 100:.2f}%). Simpangan baku yang kecil menunjukkan performa model "
            f"konsisten dan tidak bergantung pada satu pembagian data tertentu."
        )
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(cv["Fold"], cv["Accuracy"], marker="o", color=WARNA_B, label="Accuracy")
        ax.plot(cv["Fold"], cv["Recall"], marker="s", color=WARNA_M, label="Recall")
        ax.set_ylim(0.9, 1.01)
        ax.set_ylabel("Skor")
        ax.legend(frameon=False)
        rapikan(ax)
        fig.tight_layout()
        tampilkan_fig(fig)

    with tab_banding:
        section(
            "Perbandingan Model",
            "Semua model memakai StandardScaler, pembagian data, dan random_state yang sama.",
        )
        with st.spinner("Melatih dan membandingkan model..."):
            hasil = bandingkan_model()
        st.dataframe(hasil.round(4), hide_index=True)
        terbaik = hasil.iloc[0]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        posisi = np.arange(len(hasil))
        lebar = 0.27
        ax.bar(posisi - lebar, hasil["Accuracy"], lebar, label="Accuracy", color=WARNA_NETRAL)
        ax.bar(posisi, hasil["Recall (M)"], lebar, label="Recall (M)", color=WARNA_M)
        ax.bar(posisi + lebar, hasil["F1 (M)"], lebar, label="F1 (M)", color=WARNA_B)
        ax.set_xticks(posisi)
        ax.set_xticklabels(hasil["Model"])
        ax.set_ylim(0.85, 1.02)
        ax.legend(frameon=False, ncol=3, loc="upper center")
        rapikan(ax)
        fig.tight_layout()
        tampilkan_fig(fig)
        insight(
            f"Berdasarkan F1 (M) pada data testing, model teratas adalah <b>{terbaik['Model']}</b>. "
            "Selisih antarmodel pada dataset ini umumnya kecil. Logistic Regression tetap dipilih "
            "sebagai model utama karena sederhana, cepat, dan koefisiennya dapat ditafsirkan "
            "(lihat tab Feature Importance), sehingga cocok untuk tujuan pembelajaran."
        )


# ============================================================
# HALAMAN PREDIKSI
# ============================================================
def halaman_prediksi():
    hero(
        "Simulasi Prediksi",
        "Ubah nilai fitur untuk melihat keluaran klasifikasi dari model yang telah dilatih.",
        "MODEL SIMULATION",
    )
    st.warning(
        "Fitur ini hanya untuk demonstrasi akademik. Hasil prediksi tidak boleh digunakan "
        "untuk mendiagnosis, menentukan kondisi kesehatan, atau mengambil keputusan medis."
    )

    kiri, kanan = st.columns(2)
    sumber_awal = kiri.radio(
        "Contoh nilai awal",
        ["Median dataset", "Contoh data testing: Malignant", "Contoh data testing: Benign"],
    )
    mode = kanan.radio(
        "Mode input",
        ["Sederhana (6 fitur utama)", "Lengkap (30 fitur)"],
    )

    if sumber_awal == "Contoh data testing: Malignant":
        nilai_awal = X_test[y_test == "M"].iloc[0]
    elif sumber_awal == "Contoh data testing: Benign":
        nilai_awal = X_test[y_test == "B"].iloc[0]
    else:
        nilai_awal = X.median()

    nilai_input = {nama: float(nilai_awal[nama]) for nama in fitur}
    prefix = sumber_awal.replace(" ", "_").replace(":", "")

    with st.form("form_prediksi"):
        if mode.startswith("Sederhana"):
            st.caption(
                "Hanya 6 fitur utama yang bisa diubah. Fitur lain memakai nilai dari contoh awal. "
                "Karena beberapa fitur saling berkorelasi, gunakan mode lengkap untuk kontrol penuh."
            )
            cols = st.columns(2)
            for i, nama in enumerate(FITUR_UTAMA):
                lo = float(X[nama].min())
                hi = float(X[nama].max())
                awal = float(np.clip(nilai_awal[nama], lo, hi))
                with cols[i % 2]:
                    nilai_input[nama] = st.slider(
                        nama, lo, hi, awal, step=(hi - lo) / 200,
                        key=f"s_{prefix}_{nama}", help=arti_fitur(nama),
                    )
        else:
            kelompok = [
                ("Nilai Rata-rata (Mean)", fitur[0:10]),
                ("Standard Error (SE)", fitur[10:20]),
                ("Nilai Terburuk (Worst)", fitur[20:30]),
            ]
            kolom_form = st.columns(3)
            for kolom, (judul, daftar_fitur) in zip(kolom_form, kelompok):
                with kolom:
                    st.markdown(f"**{judul}**")
                    for nama in daftar_fitur:
                        nilai_input[nama] = st.number_input(
                            nama,
                            min_value=0.0,
                            value=float(nilai_awal[nama]),
                            format="%.5f",
                            key=f"n_{prefix}_{nama}",
                            help=arti_fitur(nama),
                        )
        submitted = st.form_submit_button("Jalankan Simulasi Prediksi")

    if submitted:
        data_baru = pd.DataFrame([nilai_input])[fitur]
        hasil = model.predict(data_baru)[0]
        proba_m = float(model.predict_proba(data_baru)[0][list(model.classes_).index("M")])
        proba_b = 1 - proba_m

        section("Hasil Simulasi")
        if hasil == "M":
            kelas, label = "malignant", "Malignant (Ganas)"
        else:
            kelas, label = "benign", "Benign (Jinak)"
        st.markdown(
            f"""
            <div class="result-box {kelas}">
                <div class="label">Kelas yang diprediksi model</div>
                <div class="value">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        p1.metric("Probabilitas Benign", f"{proba_b * 100:.2f}%")
        p2.metric("Probabilitas Malignant", f"{proba_m * 100:.2f}%")

        fig, ax = plt.subplots(figsize=(8, 1.3))
        ax.barh([0], [proba_b], color=WARNA_B)
        ax.barh([0], [proba_m], left=[proba_b], color=WARNA_M)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.axvline(0.5, color="white", lw=2)
        ax.text(proba_b / 2, 0, "Benign", ha="center", va="center", color="white", fontweight="bold")
        ax.text(proba_b + proba_m / 2, 0, "Malignant", ha="center", va="center", color="white", fontweight="bold")
        for sisi in ("top", "right", "left"):
            ax.spines[sisi].set_visible(False)
        fig.tight_layout()
        tampilkan_fig(fig)
        st.caption(
            "Bar menunjukkan pembagian probabilitas kedua kelas dari keluaran model. "
            "Angka ini bukan tingkat kepastian diagnosis medis."
        )

        # Penjelasan: fitur mana yang paling mendorong keputusan model
        z = model.named_steps["scaler"].transform(data_baru)[0]
        sumbangan = model.named_steps["model"].coef_[0] * z
        arah = 1 if hasil == "M" else -1
        urut = np.argsort(-(sumbangan * arah))[:2]
        potongan = []
        for i in urut:
            kata = "lebih tinggi" if z[i] > 0 else "lebih rendah"
            potongan.append(f"<b>{fitur[i]}</b> ({arti_fitur(fitur[i]).lower()}) yang {kata} dari rata-rata data")
        insight(
            f"<b>Jadi apa artinya?</b> Model condong ke <b>{label}</b> terutama karena "
            f"{potongan[0]} dan {potongan[1]}. Ini hanya penjelasan cara model berpikir, "
            "bukan penilaian medis."
        )


# ============================================================
# HALAMAN KESIMPULAN
# ============================================================
def halaman_kesimpulan():
    hero(
        "Kesimpulan & Saran",
        "Ringkasan temuan, keterbatasan, dan arah pengembangan proyek.",
        "SUMMARY",
    )
    y_pred = model.predict(X_test)
    rec = recall_score(y_test, y_pred, pos_label="M")
    prec = precision_score(y_test, y_pred, pos_label="M")
    cv = hitung_cross_validation()

    section("Temuan Utama")
    st.markdown(
        f"""
        1. Dataset WDBC berisi **{len(df)} sampel** dengan **{len(fitur)} fitur** numerik tanpa
           missing value, dengan komposisi **{jumlah_b} Benign** dan **{jumlah_m} Malignant**.
        2. Fitur ukuran dan bentuk inti sel (radius, perimeter, area, concave points) tampak
           berbeda jelas antara kelas jinak dan ganas pada tahap eksplorasi.
        3. Logistic Regression dengan StandardScaler mencapai **accuracy {akurasi * 100:.2f}%**,
           **recall {rec * 100:.2f}%**, dan **precision {prec * 100:.2f}%** pada data testing.
        4. Cross-validation 5-fold memberi accuracy rata-rata **{cv['Accuracy'].mean() * 100:.2f}%**,
           sehingga hasilnya tidak bergantung pada satu pembagian data.
        5. Perbandingan dengan KNN, SVM, dan Random Forest menunjukkan selisih performa yang kecil
           pada dataset ini.
        """
    )

    section("Keterbatasan")
    st.markdown(
        """
        - Dataset relatif kecil (569 sampel) dan berasal dari satu sumber, sehingga belum tentu
          berlaku pada populasi atau alat ukur lain.
        - Fitur saling berkorelasi tinggi, jadi koefisien model sebaiknya dibaca hati-hati.
        - Model belum melalui validasi eksternal maupun klinis.
        - Aplikasi ini untuk pembelajaran dan **bukan alat diagnosis medis**.
        """
    )

    section("Saran Pengembangan")
    st.markdown(
        """
        - Melakukan *hyperparameter tuning* (misalnya GridSearchCV) dan memilih threshold
          berdasarkan kebutuhan recall.
        - Mengurangi multikolinearitas dengan seleksi fitur atau PCA.
        - Menguji pada dataset eksternal dan menambah analisis kalibrasi probabilitas.
        """
    )


# ============================================================
# NAVIGASI SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">🧬</div>
            <div class="brand-name">WDBC Analytics</div>
            <div class="brand-caption">Machine Learning Project</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**MENU UTAMA**")
    pilihan = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Tentang Dataset",
            "Eksplorasi Data",
            "Modelling & Evaluasi",
            "Simulasi Prediksi",
            "Kesimpulan",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(f"{ANGGOTA_KELOMPOK}")
    for nama, nim in ANGGOTA:
        st.caption(f"{nama} · {nim}")
    st.caption("Praktikum Machine Learning")
    st.caption("Dataset: Wisconsin Diagnostic")

HALAMAN = {
    "Beranda": halaman_beranda,
    "Tentang Dataset": halaman_dataset,
    "Eksplorasi Data": halaman_eksplorasi,
    "Modelling & Evaluasi": halaman_modelling,
    "Simulasi Prediksi": halaman_prediksi,
    "Kesimpulan": halaman_kesimpulan,
}
HALAMAN[pilihan]()

st.markdown(
    '<div class="footer">WDBC Analytics · Educational Machine Learning Project · '
    'Bukan aplikasi diagnosis medis</div>',
    unsafe_allow_html=True,
)
