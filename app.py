"""CardioStat Lab — Sistem Analisis Empiris Faktor Risiko Serangan Jantung Berbasis Statistika Terapan."""

from __future__ import annotations

import base64
import importlib
import mimetypes
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import stats_engine

importlib.reload(stats_engine)
from dashboard import render_dashboard
from stats_engine import (
    classify_columns,
    export_results_to_excel,
    load_dataset,
    run_assumption_tests,
    run_chi_square_association,
    run_correlation,
    run_multi_group_comparison,
    run_multiple_regression,
    run_profile_and_risk,
    run_two_group_comparison,
)

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "heart_attack_prediction_dataset.csv"

ANALYSIS_MODULES = [
    ("profil", "1. Deskriptif & Risiko (PAN/PAK)"),
    ("asumsi", "2. Uji Asumsi (Shapiro-Wilk & Levene)"),
    ("komparasi_2", "3. Uji Beda 2 Kelompok (t-test / Mann-Whitney)"),
    ("komparasi_multi", "4. Uji Beda >2 Kelompok (ANOVA / Kruskal-Wallis)"),
    ("asosiasi", "5. Uji Asosiasi (Chi-Square & Cramér's V)"),
    ("korelasi_regresi", "6. Korelasi & Regresi Berganda"),
]

# Tim di balik CardioStat (section "Tentang Kami" pada halaman unggah).
TEAM_MEMBERS: list[dict[str, str | None]] = [
    {
        "name": "Dr. Muh. Asriadi AM, S.Pd., M.Pd.",
        "role": "Dosen Pembimbing",
        "photo": "data/Dosen Pembimbing.png",
    },
    {
        "name": "Adzril Ilham Ramadhan",
        "role": "NIM: 2401263",
        "photo": "data/Adzril.png",
    },
    {
        "name": "Muhammad Ihsan Ansori",
        "role": "NIM: 2400409",
        "photo": "data/Ansor.png",
    },
    {
        "name": "Moch. Yussar Rizky",
        "role": "NIM: 2403195",
        "photo": "data/Yussar.png",
    },
]

MODULE_INFO: dict[str, dict[str, str]] = {
    "profil": {
        "title": "Statistik Deskriptif & Kategorisasi Risiko Klinis (PAN / PAK)",
        "use": "Merangkum karakteristik parameter numerik pasien (Mean, Median, SD, Min, Max, IQR, Skewness) serta mengelompokkan pasien ke dalam 3 tingkat risiko (Rendah, Sedang, Tinggi).",
        "criteria": "Metode PAK menggunakan ambang batas klinis tetap (AHA/WHO/NCEP). Jika kolom belum memiliki ambang klinis tetap, sistem otomatis memakai PAN (Mean ± 1 SD). Periksa Skewness dan grafik Histogram/Boxplot/Violin untuk melihat bentuk sebaran data.",
        "ref": "Field, A. (2018). Discovering Statistics Using IBM SPSS Statistics; Azwar, S. (2012/2021). Penyusunan Skala Psikologi.",
    },
    "asumsi": {
        "title": "Uji Prasyarat / Asumsi — Normalitas (Shapiro–Wilk) & Homogenitas (Levene)",
        "use": "Memeriksa apakah sebaran data mendekati distribusi normal dan apakah varians antar kelompok pasien homogen sebelum memilih uji parametrik atau nonparametrik.",
        "criteria": "Shapiro–Wilk: p >= 0.05 menandakan data konsisten dengan distribusi normal (otomatis mengambil maks. 5.000 sampel acak jika N > 5.000), selalu kombinasikan dengan Q-Q Plot. Levene's Test: p >= 0.05 mendukung homogenitas varians; jika tidak homogen, gunakan Welch t-test atau uji nonparametrik.",
        "ref": "Shapiro & Wilk (1965); Levene (1960); Ghasemi & Zahediasl (2012); Field (2018).",
    },
    "komparasi_2": {
        "title": "Komparasi 2 Kelompok Independen — Independent t-test & Mann–Whitney U",
        "use": "Membandingkan parameter klinis numerik antara tepat dua kelompok pasien independen (misalnya Berisiko vs Tidak Berisiko, atau Perokok vs Non-Perokok).",
        "criteria": "Gunakan Independent t-test (Student jika varians homogen, Welch jika tidak homogen) untuk data normal, atau Mann–Whitney U untuk data non-normal/ordinal. Signifikan jika p < 0.05. Laporkan besaran efek Cohen's d (<0.2 sangat kecil, 0.2–0.5 kecil, 0.5–0.8 sedang, >=0.8 besar).",
        "ref": "Field, A. (2018); Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences; Welch (1947).",
    },
    "komparasi_multi": {
        "title": "Komparasi >2 Kelompok Independen — One-Way ANOVA, Kruskal–Wallis & Tukey HSD",
        "use": "Membandingkan parameter klinis numerik antar tiga atau lebih kelompok pasien independen (misalnya pola Diet: Healthy/Average/Unhealthy, atau antar Benua).",
        "criteria": "Gunakan One-Way ANOVA (parametrik) atau Kruskal–Wallis (nonparametrik). Jika uji omnibus signifikan (p < 0.05), periksa uji lanjut Post-Hoc Tukey HSD untuk mengetahui pasangan kelompok yang berbeda signifikan serta laporkan Eta-squared (η²).",
        "ref": "Field, A. (2018); Cohen, J. (1988).",
    },
    "asosiasi": {
        "title": "Uji Asosiasi Faktor Risiko Kategorik — Chi-Square & Cramér's V",
        "use": "Menguji apakah terdapat hubungan yang signifikan antara dua variabel kategorik (misalnya Riwayat Merokok, Diabetes, atau Obesitas terhadap Risiko Serangan Jantung).",
        "criteria": "Signifikan jika p < 0.05. Periksa jumlah sel dengan frekuensi harapan (expected count) < 5 agar hasil Chi-Square tetap andal. Kekuatan hubungan diukur dengan Cramér's V (<0.1 lemah, 0.1–0.3 sedang, >=0.3 kuat).",
        "ref": "Agresti, A. (2019). An Introduction to Categorical Data Analysis.",
    },
    "korelasi_regresi": {
        "title": "Korelasi (Pearson / Spearman) & Regresi Linear Berganda (OLS)",
        "use": "Mengukur arah dan kekuatan hubungan antar variabel numerik (Pearson untuk linear, Spearman untuk nonparametrik/monoton) serta memodelkan pengaruh simultan beberapa prediktor terhadap satu variabel target.",
        "criteria": "Korelasi: periksa koefisien (r / ρ) dan p < 0.05. Regresi Berganda: evaluasi R², Adjusted R², uji simultan F (p < 0.05), signifikansi parsial tiap koefisien B, serta VIF (< 5–10 menandakan bebas multikolinearitas serius) dan plot residual.",
        "ref": "Schober et al. (2018); Fox, J. (2016); Field, A. (2018).",
    },
}


st.set_page_config(
    page_title="CardioStat Lab — Analisis Statistika Kardiovaskular",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #F8F8EE;
    --yellow: #FFD928;
    --ink: #111111;
    --orange: #FF7138;
    --blue: #2458E8;
    --card: #FFFDF4;
    --drop-bg: #F2F1E4;
    --muted: #55554E;
    --font-display: 'Space Grotesk', 'Inter', sans-serif;
    --font-body: 'Inter', sans-serif;
    --font-heavy: 'Inter', 'Space Grotesk', sans-serif;
}

/* Base ------------------------------------------------------------ */
html,
body {
    background-color: var(--bg) !important;
    color: var(--ink) !important;
    font-family: var(--font-body) !important;
}

/* IMPORTANT: do not override .stApp position. Streamlit fills the
   viewport with an absolutely positioned .stApp; forcing relative
   collapses it to 0px height and clips the whole page. */
.stApp {
    background-color: var(--bg) !important;
}

[data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
}

/* Subtle pale-blue arc in the lower-left, as in the reference. */
[data-testid="stMain"] {
    isolation: isolate;
}

.bg-deco-circle {
    position: fixed;
    left: -260px;
    bottom: -300px;
    width: 720px;
    height: 720px;
    background-color: #E5EFF8;
    border-radius: 50%;
    z-index: -1;
    pointer-events: none;
}

/* Keep the decorative layer out of the content flow so it adds no gap. */
[data-testid="stElementContainer"]:has(.bg-deco-circle) {
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"],
#MainMenu,
footer {
    display: none !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 118px 48px 96px !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: var(--font-display) !important;
    color: var(--ink) !important;
    letter-spacing: -0.02em;
}

p, li, label, .stMarkdown {
    color: var(--ink);
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span:not(.pill),
[data-testid="stWidgetLabel"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    font-family: var(--font-body) !important;
}

/* Navbar ---------------------------------------------------------- */
.full-width-header-wrapper {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    width: 100%;
    height: 96px;
    background-color: var(--bg);
    border-bottom: 3px solid var(--ink);
    z-index: 99999;
    display: flex;
    align-items: center;
}

.main-header-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    width: 100%;
    max-width: 1440px;
    margin: 0 auto;
    padding: 0 48px;
}

.brand-logo {
    background-color: var(--yellow);
    border: 3px solid var(--ink);
    padding: 0.5rem 1.3rem;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.62rem;
    line-height: 1;
    letter-spacing: 0.01em;
    box-shadow: 5px 5px 0 var(--ink);
    text-transform: uppercase;
    color: var(--ink);
    border-radius: 8px;
}

.stage-indicator {
    background-color: var(--yellow);
    border: 3px solid var(--ink);
    padding: 0.55rem 1.1rem;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 0.95rem;
    line-height: 1;
    letter-spacing: 0.04em;
    box-shadow: 5px 5px 0 var(--ink);
    color: var(--ink);
    border-radius: 8px;
}

/* Hero ------------------------------------------------------------ */
.hero-badge {
    display: inline-block;
    background-color: var(--orange);
    color: var(--ink);
    border: 3px solid var(--ink);
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 0.9rem;
    line-height: 1;
    padding: 0.55rem 1.15rem;
    margin-bottom: 1.25rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    box-shadow: 4px 4px 0 var(--ink);
    border-radius: 4px;
}

.hero-title {
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 76px !important;
    line-height: 0.98 !important;
    margin: 0 0 1.15rem 0 !important;
    padding: 0 !important;
    color: var(--ink);
    letter-spacing: -0.05em !important;
    max-width: 660px;
}

.hero-subtitle {
    font-family: var(--font-body) !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    margin: 0 0 0.55rem 0 !important;
    padding: 0 !important;
    color: var(--ink);
    line-height: 1.35 !important;
    letter-spacing: -0.01em;
}

.hero-desc {
    font-family: var(--font-body) !important;
    font-size: 16.5px !important;
    color: var(--muted);
    max-width: 580px;
    line-height: 1.6 !important;
    font-weight: 500 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Upload card ----------------------------------------------------- */
.st-key-upload_card {
    --card-pad: 28px;
    --drop-h: 340px;
    position: relative !important;
    background-color: var(--card) !important;
    border: 3px solid var(--ink) !important;
    border-radius: 12px !important;
    box-shadow: 8px 8px 0 var(--ink) !important;
    padding: var(--card-pad) !important;
    gap: 0.8rem !important;
}

/* The callout's anchor: the column holding the upload card. */
.st-key-hero_row [data-testid="stColumn"]:has(.st-key-upload_card) {
    position: relative !important;
}

.st-key-hero_row [data-testid="stColumn"]:has(.info-callout) > [data-testid="stVerticalBlock"] {
    position: static !important;
}

/* Pull the callout out of the flow so it overlaps instead of stacking. */
[data-testid="stElementContainer"]:has(.info-callout) {
    position: absolute !important;
    top: 0 !important;
    right: 0 !important;
    width: auto !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
    z-index: 30 !important;
}

/* Keep the inner Streamlit stack tight and predictable */
.st-key-upload_card [data-testid="stVerticalBlock"] {
    gap: 0.8rem !important;
}

.st-key-upload_card [data-testid="stElementContainer"] {
    margin: 0 !important;
}

.dropzone-container {
    position: relative;
    width: 100%;
    height: var(--drop-h);
    border: 2px dashed #9D9D92;
    border-radius: 8px;
    background-color: var(--drop-bg);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 22px 18px;
    margin-bottom: 0;
    overflow: hidden;
}

.upload-icon {
    margin-bottom: 0.75rem;
    color: var(--ink);
    line-height: 0;
}

.upload-icon svg {
    width: 62px;
    height: 62px;
    display: block;
}

.dropzone-title {
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 1.85rem;
    line-height: 1.1;
    letter-spacing: -0.025em;
    color: var(--ink);
    margin-bottom: 0.3rem;
}

.dropzone-sub {
    font-family: var(--font-body) !important;
    font-size: 1.05rem !important;
    font-weight: 500 !important;
    color: var(--ink);
    margin-bottom: 0.55rem;
}

.format-pills {
    display: flex;
    justify-content: center;
    gap: 0.55rem;
    margin: 0.55rem 0 0.6rem 0;
}

.pill {
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    padding: 0.35rem 0.9rem;
    border-radius: 4px;
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 0.85rem;
    line-height: 1;
    letter-spacing: 0.02em;
    box-shadow: 2px 2px 0 var(--ink);
    color: var(--ink);
}

.dropzone-note {
    font-family: var(--font-body) !important;
    font-size: 0.9rem !important;
    font-weight: 500;
    color: var(--ink);
}

/* Real file uploader, made invisible but laid exactly over the
   custom dropzone so clicking/dropping still uses Streamlit. */
.st-key-upload_card [data-testid="stElementContainer"]:has([data-testid="stFileUploader"]) {
    position: absolute !important;
    top: var(--card-pad) !important;
    left: var(--card-pad) !important;
    right: var(--card-pad) !important;
    height: var(--drop-h) !important;
    width: auto !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 5 !important;
}

.st-key-upload_card [data-testid="stFileUploader"] {
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    opacity: 0 !important;
}

.st-key-upload_card [data-testid="stFileUploaderDropzone"] {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
    cursor: pointer !important;
}

.st-key-upload_card [data-testid="stFileUploaderDropzone"] > span {
    position: absolute !important;
    inset: 0 !important;
    display: block !important;
}

.st-key-upload_card [data-testid="stFileUploaderDropzone"] button {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    box-shadow: none !important;
    background: transparent !important;
    cursor: pointer !important;
}

.st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] {
    display: none !important;
}

.st-key-upload_card .st-key-load_dataset_btn button {
    width: 100% !important;
    min-height: 58px !important;
    height: 58px !important;
    margin-top: 0.15rem !important;
    background-color: var(--yellow) !important;
    color: var(--ink) !important;
    border: 3px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 5px 5px 0 var(--ink) !important;
    font-family: var(--font-heavy) !important;
    font-weight: 800 !important;
    font-size: 1.2rem !important;
    letter-spacing: -0.015em !important;
    transition: transform 0.06s ease, box-shadow 0.06s ease !important;
}

.st-key-upload_card .st-key-load_dataset_btn button p,
.st-key-upload_card .st-key-load_dataset_btn button span,
.st-key-upload_card .st-key-load_dataset_btn button div {
    font-family: var(--font-heavy) !important;
    font-weight: 800 !important;
    font-size: 1.2rem !important;
    color: var(--ink) !important;
    margin: 0 !important;
}

.st-key-upload_card .st-key-load_dataset_btn button:hover {
    transform: translate(-2px, -2px) !important;
    box-shadow: 7px 7px 0 var(--ink) !important;
    background-color: var(--yellow) !important;
}

.st-key-upload_card .st-key-load_dataset_btn button:active {
    transform: translate(2px, 2px) !important;
    box-shadow: 1px 1px 0 var(--ink) !important;
}

.st-key-upload_card .st-key-load_dataset_btn button:focus:not(:active) {
    border-color: var(--ink) !important;
    color: var(--ink) !important;
}

/* Analysis module navigation (stage 3) ---------------------------- */
[class*="st-key-modnav_"] div.stButton > button {
    width: 100% !important;
    min-height: 58px !important;
    height: auto !important;
    padding: 9px 12px !important;
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
    border: 2px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 3px 3px 0 var(--ink) !important;
    white-space: normal !important;
    line-height: 1.25 !important;
}

[class*="st-key-modnav_"] div.stButton > button p {
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    color: var(--ink) !important;
    white-space: normal !important;
    margin: 0 !important;
    line-height: 1.3 !important;
}

[class*="st-key-modnav_"] div.stButton > button[kind="primary"] {
    background-color: var(--yellow) !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
}

[class*="st-key-modnav_"] div.stButton > button:hover {
    background-color: var(--yellow) !important;
    transform: translate(-1px, -1px) !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
}

/* Info notification ----------------------------------------------- */
/* Anchored to the upload card and overlapping its top-right corner,
   exactly as in the mockup. It sits above the card border only, so the
   dropzone and the CTA stay fully usable. */
.info-callout {
    position: absolute;
    top: -44px;
    right: -34px;
    background-color: var(--blue);
    color: #FFFFFF;
    padding: 12px 14px;
    border: 3px solid var(--ink);
    box-shadow: 5px 5px 0 var(--ink);
    width: 300px;
    max-width: calc(100vw - 36px);
    z-index: 30;
    display: flex;
    gap: 11px;
    align-items: flex-start;
    border-radius: 8px;
    pointer-events: none;
    animation: toast-in 0.25s ease-out both, toast-out 0.45s ease-in 14s forwards;
}

.info-callout .info-icon {
    font-size: 1rem;
    font-weight: 800;
    background: #FFFFFF;
    color: var(--blue);
    width: 24px;
    height: 24px;
    min-width: 24px;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid var(--ink);
    line-height: 1;
}

.info-callout .info-text {
    font-family: var(--font-body) !important;
    font-size: 0.82rem;
    font-weight: 600;
    line-height: 1.4;
    color: #FFFFFF;
}

@keyframes toast-in {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes toast-out {
    to { opacity: 0; visibility: hidden; transform: translateY(10px); }
}

/* Dataset toolbar (after a dataset is loaded) --------------------- */
.dataset-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--card);
    border: 2px solid var(--ink);
    box-shadow: 3px 3px 0 var(--ink);
    border-radius: 8px;
    padding: 9px 14px;
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 0.88rem;
    color: var(--ink);
    margin-bottom: 0.4rem;
}

.dataset-dot {
    width: 10px;
    height: 10px;
    background: var(--orange);
    border: 2px solid var(--ink);
    border-radius: 50%;
    flex: none;
}

/* Buttons --------------------------------------------------------- */
div.stButton > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    border: 2px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 3px 3px 0 var(--ink) !important;
    min-height: 44px !important;
    transition: transform 0.06s ease, box-shadow 0.06s ease !important;
}

[data-testid="stBaseButton-primary"],
div.stButton > button[kind="primary"],
[data-testid="stDownloadButton"] button {
    background-color: var(--yellow) !important;
    color: var(--ink) !important;
}

[data-testid="stBaseButton-secondary"],
div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
}

div.stButton > button:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0 var(--ink) !important;
}

div.stButton > button:active,
[data-testid="stBaseButton-primary"]:active,
[data-testid="stBaseButton-secondary"]:active {
    transform: translate(2px, 2px);
    box-shadow: 1px 1px 0 var(--ink) !important;
}

/* Tabs ------------------------------------------------------------ */
[data-testid="stTabs"] [role="tablist"] {
    gap: 8px !important;
    border-bottom: 3px solid var(--ink) !important;
    padding-bottom: 8px !important;
}

[data-testid="stTabs"] [data-testid="stTab"] {
    background: #FFFFFF !important;
    border: 2px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 3px 3px 0 var(--ink) !important;
    padding: 5px 14px !important;
    color: var(--ink) !important;
}

[data-testid="stTabs"] [data-testid="stTab"] p {
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    color: var(--ink) !important;
    font-size: 0.95rem !important;
    margin: 0 !important;
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    background: var(--yellow) !important;
}

[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [role="tablist"] > div::after {
    display: none !important;
}

/* Metrics / cards / expanders ------------------------------------- */
[data-testid="stMetric"] {
    background-color: var(--card) !important;
    border: 3px solid var(--ink) !important;
    padding: 14px 16px !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
    border-radius: 10px !important;
}

[data-testid="stMetricLabel"] {
    font-family: var(--font-display) !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

[data-testid="stMetricValue"] {
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    color: var(--ink) !important;
    font-size: 1.6rem !important;
    line-height: 1.15 !important;
}

[data-testid="stExpander"] {
    background-color: var(--card) !important;
    border: 2px solid var(--ink) !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
    border-radius: 10px !important;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    color: var(--ink) !important;
}

[class*="st-key-clinical_box"] {
    background-color: var(--card);
    border: 3px solid var(--ink);
    padding: 1.35rem 1.5rem;
    box-shadow: 5px 5px 0 var(--ink);
    border-radius: 10px;
    margin-bottom: 1.5rem;
    color: var(--ink);
}

[class*="st-key-clinical_box"] p {
    margin: 0;
    line-height: 1.65;
}

[class*="st-key-clinical_box"] p + p {
    margin-top: 0.6rem;
}

[data-testid="stDataFrame"] {    border: 2px solid var(--ink);
    border-radius: 8px;
    box-shadow: 4px 4px 0 var(--ink);
    overflow: hidden;
}

[data-testid="stAlert"] {
    border: 2px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 3px 3px 0 var(--ink) !important;
    background-color: var(--card) !important;
}

[data-testid="stAlert"] [data-testid="stAlertContainer"] {
    background-color: transparent !important;
    border: 0 !important;
    color: var(--ink) !important;
}

[data-testid="stAlert"] [data-testid="stAlertContainer"] p,
[data-testid="stAlert"] [data-testid="stAlertContainer"] div,
[data-testid="stAlert"] [data-testid="stAlertContainer"] span {
    color: var(--ink) !important;
    font-family: var(--font-body) !important;
    font-weight: 500 !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentError"] {
    border-left: 6px solid #D92D20 !important;
    padding-left: 10px !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentInfo"] {
    border-left: 6px solid var(--blue) !important;
    padding-left: 10px !important;
}

[data-testid="stAlert"] [data-testid="stAlertContentWarning"] {
    border-left: 6px solid var(--orange) !important;
    padding-left: 10px !important;
}

/* Bordered containers (st.container(border=True)) get the same
   neo-brutalist treatment as the cards. */
[class*="st-key-bordered_"] {
    border: 3px solid var(--ink) !important;
    border-radius: 10px !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
    background-color: var(--card) !important;
    padding: 1.1rem 1.25rem !important;
}

[class*="st-key-bordered_"] [data-testid="stHorizontalBlock"] {
    gap: 0.9rem !important;
}

[data-testid="stVerticalBlock"] {
    color: var(--ink) !important;
}

/* Inputs inside bordered config containers */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="combobox"] {
    border: 2px solid var(--ink) !important;
    border-radius: 6px !important;
    background-color: #FFFFFF !important;
    box-shadow: none !important;
}

[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label,
[data-testid="stSlider"] label {
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: var(--yellow) !important;
    border: 2px solid var(--ink) !important;
    box-shadow: 2px 2px 0 var(--ink) !important;
}

hr {
    border: 0 !important;
    border-top: 2px solid var(--ink) !important;
    opacity: 1 !important;
    margin: 1.6rem 0 !important;
}

/* Inputs ---------------------------------------------------------- */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    border: 2px solid var(--ink) !important;
    border-radius: 6px !important;
    background: #FFFFFF !important;
    color: var(--ink) !important;
}

[data-baseweb="select"] > div {
    border: 2px solid var(--ink) !important;
    border-radius: 6px !important;
    background: #FFFFFF !important;
    color: var(--ink) !important;
}

[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background-color: var(--yellow) !important;
    color: var(--ink) !important;
    border: 1px solid var(--ink) !important;
}

[data-testid="stMultiSelect"] [data-baseweb="tag"] span {
    color: var(--ink) !important;
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
}

/* Plotly figures -------------------------------------------------- */
.js-plotly-plot {
    border: 2px solid var(--ink);
    border-radius: 8px;
    box-shadow: 4px 4px 0 var(--ink);
    background: #FFFFFF;
    padding: 6px;
}

/* Dashboard Ringkasan Klinis (mock-up panel) ---------------------- */
.section-banner {
    display: inline-block;
    background-color: var(--orange);
    border: 3px solid var(--ink);
    border-radius: 6px;
    box-shadow: 4px 4px 0 var(--ink);
    padding: 0.45rem 1.05rem;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.05rem;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: var(--ink);
    margin: 0 0 1.1rem 0;
}

.st-key-dash_filter_box {
    background-color: var(--card) !important;
    border: 3px solid var(--ink) !important;
    border-radius: 10px !important;
    box-shadow: 5px 5px 0 var(--ink) !important;
    padding: 16px 20px 4px !important;
    gap: 0.4rem !important;
}

.dash-filter-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.02rem;
    color: var(--ink);
    margin-bottom: 0.35rem;
}

.dash-filter-icon {
    display: inline-flex;
    align-items: center;
    line-height: 0;
}

.dash-filter-icon svg {
    width: 16px;
    height: 16px;
}

.stat-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
    margin: 0.4rem 0 1.2rem 0;
}

.stat-card {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    background-color: var(--card);
    border: 3px solid var(--ink);
    border-radius: 10px;
    box-shadow: 5px 5px 0 var(--ink);
    padding: 12px 14px;
    min-height: 104px;
}

.stat-label {
    font-family: var(--font-body);
    font-weight: 600;
    font-size: 0.82rem;
    line-height: 1.25;
    color: var(--ink);
}

.stat-value {
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.65rem;
    line-height: 1.1;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin-top: 2px;
}

.stat-sub {
    font-family: var(--font-body);
    font-weight: 600;
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 4px;
}

.stat-icon {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    line-height: 0;
    color: var(--ink);
}

.stat-icon svg {
    display: block;
    width: 27px;
    height: 27px;
}

[class*="st-key-dashpanel_"] {
    border: 3px solid var(--ink) !important;
    border-radius: 10px !important;
    box-shadow: 5px 5px 0 var(--ink) !important;
    overflow: hidden !important;
    background-color: #FFFFFF !important;
    padding: 0 !important;
    gap: 0 !important;
    margin-bottom: 20px !important;
}

[class*="st-key-dashpanel_"] > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}

[class*="st-key-dashpanel_"] [data-testid="stElementContainer"] {
    margin: 0 !important;
}

.dash-panel-head {
    display: flex;
    align-items: center;
    gap: 9px;
    background-color: var(--yellow);
    border-bottom: 3px solid var(--ink);
    padding: 8px 14px;
    margin: 0 !important;
}

.dash-panel-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    line-height: 0;
    flex: 0 0 auto;
}

.dash-panel-icon svg {
    width: 17px;
    height: 17px;
    display: block;
}

.dash-panel-title {
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 0.95rem;
    letter-spacing: -0.01em;
    color: var(--ink);
}

[class*="st-key-dashpanel_"] [data-testid="stPlotlyChart"] {
    padding: 4px 8px 6px !important;
}

[class*="st-key-dashpanel_"] [data-testid="stAlert"] {
    margin: 12px !important;
}

/* Plotly figures di dalam panel tidak perlu bingkai ganda */
[class*="st-key-dashpanel_"] .js-plotly-plot {
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Tentang Kami ---------------------------------------------------- */
.team-section {
    display: flex;
    align-items: flex-start;
    gap: 26px;
    margin-top: 44px;
    padding-top: 28px;
    border-top: 3px solid var(--ink);
    width: 100%;
}

.team-intro {
    flex: 0 0 268px;
    max-width: 268px;
}

.team-heading {
    display: inline-block;
    background-color: var(--yellow);
    border: 3px solid var(--ink);
    box-shadow: 4px 4px 0 var(--ink);
    border-radius: 8px;
    padding: 0.45rem 1rem;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.75rem;
    line-height: 1.1;
    letter-spacing: -0.03em;
    color: var(--ink);
    margin-bottom: 0.95rem;
}

.team-text {
    font-family: var(--font-body) !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    line-height: 1.55 !important;
    color: var(--ink);
    margin: 0 !important;
}

.team-grid {
    flex: 1 1 auto;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
}

.team-card {
    display: flex;
    align-items: center;
    gap: 11px;
    background-color: var(--card);
    border: 3px solid var(--ink);
    border-radius: 10px;
    box-shadow: 5px 5px 0 var(--ink);
    padding: 11px;
    min-height: 128px;
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}

.team-card:hover {
    transform: translate(-2px, -2px);
    box-shadow: 7px 7px 0 var(--ink);
}

.team-photo {
    flex: 0 0 84px;
    width: 84px;
    height: 102px;
    border: 2px solid var(--ink);
    border-radius: 6px;
    overflow: hidden;
    background-color: #EDEBDA;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    cursor: zoom-in;
    -webkit-tap-highlight-color: transparent;
}

.team-photo img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.25s ease;
}

.team-card:hover .team-photo img {
    transform: scale(1.08);
}

.team-photo-zoom {
    position: absolute;
    right: 3px;
    bottom: 3px;
    width: 18px;
    height: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    border-radius: 4px;
    font-family: var(--font-heavy);
    font-size: 0.62rem;
    line-height: 1;
    color: var(--ink);
    pointer-events: none;
}

/* Lightbox foto tim (CSS-only: checkbox + label) ------------------- */
.team-toggle {
    position: absolute;
    width: 1px;
    height: 1px;
    margin: -1px;
    padding: 0;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
    border: 0;
}

.team-lightbox {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 9999999;
    padding: 28px;
    align-items: center;
    justify-content: center;
    overflow: auto;
}

.team-toggle:checked + .team-lightbox {
    display: flex;
    animation: team-lb-fade 0.18s ease-out;
}

.team-toggle:checked + .team-lightbox .team-lightbox-figure {
    animation: team-lb-pop 0.2s ease-out;
}

.team-lightbox-backdrop {
    position: absolute;
    inset: 0;
    background-color: rgba(17, 17, 17, 0.78);
    cursor: zoom-out;
}

.team-lightbox-figure {
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    margin: 0;
    max-width: min(900px, calc(100vw - 56px));
}

.team-lightbox-figure img {
    display: block;
    width: auto;
    height: auto;
    max-width: 100%;
    max-height: 78vh;
    object-fit: contain;
    background-color: #FFFDF4;
    border: 4px solid var(--ink);
    border-radius: 12px;
    box-shadow: 8px 8px 0 var(--yellow);
}

.team-lightbox-caption {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 1rem;
    line-height: 1.35;
    color: #FFFFFF;
    text-align: center;
}

.team-lightbox-close {
    position: absolute;
    top: 24px;
    right: 24px;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    background-color: var(--yellow);
    border: 3px solid var(--ink);
    border-radius: 8px;
    box-shadow: 4px 4px 0 var(--ink);
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 1.1rem;
    line-height: 1;
    color: var(--ink);
    cursor: pointer;
    transition: transform 0.06s ease, box-shadow 0.06s ease;
}

.team-lightbox-close:hover {
    transform: translate(-1px, -1px);
    box-shadow: 5px 5px 0 var(--ink);
}

@keyframes team-lb-fade {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes team-lb-pop {
    from { opacity: 0; transform: scale(0.96); }
    to { opacity: 1; transform: scale(1); }
}

@media (prefers-reduced-motion: reduce) {
    .team-card,
    .team-photo img {
        transition: none;
    }

    .team-card:hover {
        transform: none;
        box-shadow: 5px 5px 0 var(--ink);
    }

    .team-card:hover .team-photo img {
        transform: none;
    }

    .team-toggle:checked + .team-lightbox,
    .team-toggle:checked + .team-lightbox .team-lightbox-figure {
        animation: none;
    }

    .team-lightbox-close {
        transition: none;
    }
}

.team-photo .team-initial {
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 2rem;
    color: var(--ink);
    opacity: 0.55;
}

.team-body {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
    flex: 1 1 auto;
}

.team-name {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 0.92rem;
    line-height: 1.3;
    color: var(--ink);
    overflow-wrap: anywhere;
}

.team-role {
    display: inline-block;
    align-self: flex-start;
    max-width: 100%;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    border-radius: 4px;
    box-shadow: 2px 2px 0 var(--ink);
    padding: 0.22rem 0.55rem;
    font-family: var(--font-body);
    font-weight: 700;
    font-size: 0.68rem;
    line-height: 1.2;
    color: var(--ink);
    white-space: nowrap;
    text-align: center;
}

/* Responsive ------------------------------------------------------ */
@media (max-width: 1280px) {
    .hero-title {
        font-size: 64px !important;
        letter-spacing: -0.045em !important;
    }
}

@media (max-width: 1100px) {
    .full-width-header-wrapper {
        height: 84px;
    }

    .main-header-container {
        padding: 0 24px;
    }

    .brand-logo {
        font-size: 1.35rem;
        padding: 0.44rem 0.95rem;
        box-shadow: 4px 4px 0 var(--ink);
    }

    .stage-indicator {
        font-size: 0.85rem;
        padding: 0.48rem 0.85rem;
        box-shadow: 4px 4px 0 var(--ink);
    }

    [data-testid="stMainBlockContainer"] {
        padding: 110px 32px 120px !important;
    }

    .main-header-container {
        max-width: 100%;
    }

    .hero-title {
        font-size: 62px !important;
        max-width: none;
    }

    .hero-subtitle {
        font-size: 21px !important;
    }

    .st-key-hero_row [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        gap: 2.4rem !important;
    }

    .st-key-hero_row [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        flex: 1 1 100% !important;
    }

    .st-key-hero_row [data-testid="stColumn"]:has(.st-key-upload_card) {
        padding-top: 0 !important;
    }

    .st-key-upload_card {
        max-width: 640px;
    }

    .stat-row {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }

    .dash-panel-title {
        font-size: 0.85rem;
    }

    /* The card is narrower than the column here, so the callout is not
       pinned to the card's corner any more: place it as a small info
       panel below the card instead of letting it overflow the viewport. */
    [data-testid="stElementContainer"]:has(.info-callout) {
        position: static !important;
        height: auto !important;
        margin: 10px 0 0 0 !important;
    }

    .info-callout {
        position: static !important;
        top: auto !important;
        right: auto !important;
        width: auto !important;
        max-width: 640px !important;
        box-shadow: 4px 4px 0 var(--ink) !important;
    }

    .team-section {
        flex-direction: column;
        gap: 22px;
        margin-top: 48px;
        padding-top: 26px;
    }

    .team-intro {
        flex: 0 0 auto;
        max-width: none;
    }

    .team-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        width: 100%;
    }

    .team-role {
        white-space: normal;
    }

    .stat-row {
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)) !important;
    }

    .st-key-dash_filter_box {
        padding: 14px 14px 2px !important;
    }

    .section-banner {
        font-size: 0.95rem;
        padding: 0.45rem 0.85rem;
    }
}

@media (max-width: 640px) {
    .full-width-header-wrapper {
        height: 76px;
    }

    .main-header-container {
        padding: 0 16px;
    }

    .brand-logo {
        font-size: 1.1rem;
        padding: 0.4rem 0.7rem;
        border-width: 2px;
        box-shadow: 3px 3px 0 var(--ink);
    }

    .stage-indicator {
        font-size: 0.7rem;
        padding: 0.42rem 0.62rem;
        border-width: 2px;
        box-shadow: 3px 3px 0 var(--ink);
    }

    [data-testid="stMainBlockContainer"] {
        padding: 96px 16px 100px !important;
    }

    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        padding-top: 0 !important;
    }

    .hero-title {
        font-size: 42px !important;
        letter-spacing: -0.035em !important;
        margin-bottom: 1rem !important;
    }

    .hero-badge {
        font-size: 0.7rem !important;
        letter-spacing: 0.06em !important;
        margin-bottom: 1.2rem !important;
    }

    .hero-subtitle {
        font-size: 18px !important;
    }

    .hero-desc {
        font-size: 15px !important;
    }

    .st-key-upload_card {
        --card-pad: 16px;
        --drop-h: 272px;
        box-shadow: 6px 6px 0 var(--ink) !important;
        max-width: none;
        width: calc(100% - 8px) !important;
    }

    .dropzone-title {
        font-size: 1.4rem !important;
    }

    .dropzone-sub {
        font-size: 0.95rem !important;
    }

    .st-key-upload_card .st-key-load_dataset_btn button {
        height: 54px !important;
        min-height: 54px !important;
        font-size: 0.95rem !important;
        white-space: nowrap !important;
    }

    .st-key-upload_card .st-key-load_dataset_btn button p,
    .st-key-upload_card .st-key-load_dataset_btn button span,
    .st-key-upload_card .st-key-load_dataset_btn button div {
        font-size: 0.95rem !important;
        white-space: nowrap !important;
    }

    .team-grid {
        grid-template-columns: minmax(0, 1fr);
    }

    .team-heading {
        font-size: 1.5rem;
    }

    .team-card {
        min-height: 108px;
        padding: 10px;
    }

    .team-photo {
        flex: 0 0 76px;
        width: 76px;
        height: 92px;
    }

    .info-callout {
        /* Sit directly on top of the card instead of overlapping outside it. */
        position: static !important;
        top: auto !important;
        right: auto !important;
        width: auto !important;
        max-width: 100% !important;
        margin: 0 0 10px 0 !important;
        padding: 9px 11px !important;
        gap: 8px !important;
        box-shadow: 4px 4px 0 var(--ink) !important;
    }

    [data-testid="stElementContainer"]:has(.info-callout) {
        position: static !important;
        height: auto !important;
        overflow: visible !important;
    }

    .info-callout .info-text {
        font-size: 0.72rem !important;
    }

    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
    }

    [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        flex: 1 1 100% !important;
    }
}
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "df": None,
        "dataset_name": None,
        "bp_parsed": False,
        "active_module": None,
        "analysis_result": None,
        "analysis_module_ran": None,
        "table_page": 1,
        "upload_error": None,
        "uploader_version": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_header() -> None:
    # Determine stage dynamically
    stage_text = "TAHAP 1 / 3"
    if st.session_state.df is not None:
        stage_text = "TAHAP 2 / 3"
        if st.session_state.active_module:
            stage_text = "TAHAP 3 / 3"

    st.markdown(
        f"""
        <div class="full-width-header-wrapper">
            <div class="main-header-container">
                <div class="brand-logo">CARDIOSTAT</div>
                <div class="stage-indicator">{stage_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stage_1_upload() -> None:
    st.markdown('<div class="bg-deco-circle" aria-hidden="true"></div>', unsafe_allow_html=True)

    # Surface any upload error from the previous run (the uploader widget
    # itself is visually hidden, so errors must be shown outside it).
    if st.session_state.upload_error:
        err_col, dismiss_col = st.columns([6, 1], vertical_alignment="center")
        with err_col:
            st.error(st.session_state.upload_error)
        with dismiss_col:
            if st.button("Tutup", key="dismiss_upload_error", use_container_width=True):
                st.session_state.upload_error = None
                st.rerun()

    with st.container(key="hero_row"):
        col_hero, col_card = st.columns([1, 1], gap="large")
        with col_hero:
            st.markdown(
                """
                <div class="hero-badge">ANALISIS STATISTIKA TERAPAN</div>
                <h1 class="hero-title">Analisis faktor<br>risiko. Berbasis<br>data.</h1>
                <p class="hero-subtitle">Unggah dataset pasien untuk memulai analisis.</p>
                <p class="hero-desc">Sistem Analisis Empiris Faktor Risiko Serangan Jantung Berbasis Statistika Terapan (Non-Machine Learning).</p>
                """,
                unsafe_allow_html=True,
            )

        with col_card:
            # Floating info callout - anchored to the upload card (top-right
            # overlap, as in the reference) and auto-dismisses after ~14s.
            st.markdown(
                """
                <div class="info-callout">
                    <div class="info-icon">i</div>
                    <div class="info-text">
                        Silakan unggah dataset pasien (.csv/.xlsx) atau klik <b>Muat Dataset Pasien Jantung</b> untuk memulai.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(key="upload_card"):
                st.markdown(
                    """
                    <div class="dropzone-container">
                        <div class="upload-icon">
                            <svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                                <polyline points="17 8 12 3 7 8"></polyline>
                                <line x1="12" y1="3" x2="12" y2="15"></line>
                            </svg>
                        </div>
                        <div class="dropzone-title">Pilih file dataset</div>
                        <div class="dropzone-sub">Drag &amp; drop file di sini</div>
                        <div class="format-pills">
                            <span class="pill">CSV</span>
                            <span class="pill">XLSX</span>
                            <span class="pill">XLS</span>
                        </div>
                        <div class="dropzone-note">Maks. 200MB per file</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # The real Streamlit uploader is laid invisibly over the
                # custom dropzone above, so drag/drop and click still work.
                # Its key is versioned so a failed read can reset it cleanly.
                uploader_version = st.session_state.uploader_version
                uploaded_file = st.file_uploader(
                    "Unggah Dataset",
                    type=["csv", "xlsx", "xls"],
                    label_visibility="collapsed",
                    max_upload_size=200,
                    key=f"dataset_uploader_{uploader_version}",
                )

                load_default = st.button(
                    "Muat Dataset Pasien Jantung →",
                    type="primary",
                    use_container_width=True,
                    key="load_dataset_btn",
                )

    # Handling logic (same as before)
    if uploaded_file is not None:
        if st.session_state.dataset_name != f"upload:{uploaded_file.name}:{uploaded_file.size}":
            try:
                df, bp_parsed = load_dataset(uploaded_file, filename=uploaded_file.name)
                st.session_state.df = df
                st.session_state.dataset_name = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                st.session_state.bp_parsed = bp_parsed
                st.session_state.active_module = None
                st.session_state.analysis_result = None
                st.session_state.table_page = 1
                st.session_state.upload_error = None
                st.rerun()
            except Exception as exc:
                # The uploader widget is visually hidden, so reset it to
                # avoid leaving an invisible "selected file" behind.
                st.session_state.upload_error = f"Gagal membaca file: {exc}"
                st.session_state.uploader_version += 1
                st.rerun()

    if load_default:
        if not DEFAULT_DATASET_PATH.exists():
            st.error(f"Dataset bawaan tidak ditemukan di: `{DEFAULT_DATASET_PATH}`")
        else:
            try:
                df, bp_parsed = load_dataset(DEFAULT_DATASET_PATH)
                st.session_state.df = df
                st.session_state.dataset_name = "default:heart_attack_prediction_dataset.csv"
                st.session_state.bp_parsed = bp_parsed
                st.session_state.active_module = None
                st.session_state.analysis_result = None
                st.session_state.table_page = 1
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal memuat dataset bawaan: {exc}")

    render_team_section()


@st.cache_data(show_spinner=False)
def _photo_data_uri(path: str | None, max_width: int = 320) -> str | None:
    """Return a downsized base64 data URI for a local photo, or None if unavailable."""
    if not path:
        return None
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = Path(__file__).resolve().parent / file_path
    if not file_path.is_file():
        return None

    mime = mimetypes.guess_type(file_path.name)[0] or "image/jpeg"
    try:
        from io import BytesIO

        from PIL import Image

        image = Image.open(file_path)
        image = image.convert("RGB")
        ratio = max_width / float(image.width)
        if ratio < 1:
            image = image.resize((max_width, int(image.height * ratio)), Image.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=82, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"


def render_team_section() -> None:
    """'Tentang Kami' band: intro copy + team cards (photo + name + role).

    Setiap foto bisa diklik untuk membuka lightbox. Lightbox memakai trik
    CSS-only (checkbox tersembunyi + <label>), karena <script> tidak
    dieksekusi di dalam st.markdown.
    """
    # Thumbnail kecil untuk kartu, versi 900px hanya untuk lightbox.
    thumbs = [_photo_data_uri(member.get("photo"), max_width=180) for member in TEAM_MEMBERS]
    photos = [_photo_data_uri(member.get("photo"), max_width=900) for member in TEAM_MEMBERS]

    overlays: list[str] = []
    cards: list[str] = []

    for idx, (member, photo, thumb) in enumerate(zip(TEAM_MEMBERS, photos, thumbs), start=1):
        name = member["name"]
        role = member["role"]
        toggle_id = f"team-photo-{idx}"

        if photo:
            overlays.append(
                f"""
        <input type="checkbox" class="team-toggle" id="{toggle_id}" aria-label="Perbesar foto {name}">
        <div class="team-lightbox" role="dialog" aria-label="Foto {name}">
            <label class="team-lightbox-backdrop" for="{toggle_id}" aria-label="Tutup foto"></label>
            <figure class="team-lightbox-figure">
                <img src="{photo}" alt="Foto {name}">
                <figcaption class="team-lightbox-caption">{name} · {role}</figcaption>
            </figure>
            <label class="team-lightbox-close" for="{toggle_id}" aria-label="Tutup foto">✕</label>
        </div>
        """
            )
            photo_html = (
                f'<label class="team-photo" for="{toggle_id}" title="Klik untuk memperbesar">'
                f'<img src="{thumb or photo}" alt="Foto {name}">'
                '<span class="team-photo-zoom" aria-hidden="true">⤢</span>'
                "</label>"
            )
        else:
            photo_html = f'<div class="team-photo"><span class="team-initial">{name[0]}</span></div>'

        cards.append(
            f"""
        <div class="team-card">
            {photo_html}
            <div class="team-body">
                <div class="team-name">{name}</div>
                <div class="team-role">{role}</div>
            </div>
        </div>
        """
        )

    st.markdown(
        re.sub(
            r"\n\s*",
            "",
            f"""
        <div class="team-section">
            {''.join(overlays)}
            <div class="team-intro">
                <div class="team-heading">Tentang Kami</div>
                <p class="team-text">Kenali dosen pembimbing dan tim developer CardioStat yang berkomitmen menghadirkan solusi analisis data kesehatan yang inovatif.</p>
            </div>
            <div class="team-grid">{''.join(cards)}</div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )


def render_stage_2_preview(df: pd.DataFrame) -> None:
    st.divider()
    st.markdown('<span class="hero-badge">Tahap 2 — Pratinjau Tabel Dataset</span>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Pasien (Baris)", f"{len(df):,}")
    c2.metric("Jumlah Variabel (Kolom)", f"{df.shape[1]}")

    if "Heart Attack Risk" in df.columns:
        risk_rate = pd.to_numeric(df["Heart Attack Risk"], errors="coerce").mean() * 100
        c3.metric("Prevalensi Risiko (1)", f"{risk_rate:.2f}%")
    else:
        c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

    c4.metric(
        "Auto-Parse Blood Pressure",
        "Aktif" if st.session_state.bp_parsed else "Tidak Aktif",
        help="Kolom Blood Pressure otomatis dipisah menjadi Systolic_BP dan Diastolic_BP."
        if st.session_state.bp_parsed
        else "Kolom Blood Pressure tidak ditemukan pada dataset ini.",
        delta="Systolic & Diastolic" if st.session_state.bp_parsed else None,
        delta_color="off",
    )

    # Search & pagination controls
    f1, f2, f3 = st.columns([2.5, 1, 1], vertical_alignment="bottom")
    with f1:
        search_query = st.text_input(
            "Cari data pada tabel",
            placeholder="Ketik ID pasien, negara, benua, pola diet, dll...",
        )
    with f2:
        page_size = st.selectbox("Baris per halaman", [10, 25, 50, 100], index=0)

    filtered_df = df
    if search_query.strip():
        q = search_query.strip().lower()
        mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered_df = df[mask]

    total_rows = len(filtered_df)
    total_pages = max(1, int(np.ceil(total_rows / page_size)))
    with f3:
        page_num = st.number_input(
            f"Halaman (1 - {total_pages})",
            min_value=1,
            max_value=total_pages,
            value=min(st.session_state.table_page, total_pages),
            step=1,
        )
        st.session_state.table_page = int(page_num)

    start_idx = (st.session_state.table_page - 1) * page_size
    end_idx = start_idx + page_size
    st.caption(f"Menampilkan baris {start_idx + 1:,} - {min(end_idx, total_rows):,} dari {total_rows:,} hasil.")
    st.dataframe(filtered_df.iloc[start_idx:end_idx], use_container_width=True, hide_index=True)


def render_stage_3_navbar() -> None:
    st.divider()
    st.markdown('<span class="hero-badge">Tahap 3 — Bilah Pilihan Analisis Horizontal</span>', unsafe_allow_html=True)
    cols = st.columns(len(ANALYSIS_MODULES))
    for idx, (mod_key, mod_label) in enumerate(ANALYSIS_MODULES):
        is_active = st.session_state.active_module == mod_key
        with cols[idx]:
            with st.container(key=f"modnav_{mod_key}"):
                if st.button(
                    mod_label,
                    key=f"nav_{mod_key}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_module = mod_key
                    st.session_state.analysis_result = None
                    st.session_state.analysis_module_ran = None
                    st.rerun()


def render_stage_4_and_5(df: pd.DataFrame, col_meta: dict[str, list[str]]) -> None:
    mod = st.session_state.active_module
    if not mod:
        st.info("Pilih salah satu jenis analisis pada bilah navigasi di atas untuk mengonfigurasi variabel.")
        return

    st.divider()
    st.markdown('<span class="hero-badge">Tahap 4 — Konfigurasi Variabel Dinamis</span>', unsafe_allow_html=True)

    info = MODULE_INFO[mod]
    st.subheader(info["title"])
    with st.expander("Panduan Uji, Kriteria Keputusan & Referensi", expanded=True):
        st.markdown(
            f"- **Kegunaan:** {info['use']}\n"
            f"- **Kriteria Keputusan:** {info['criteria']}\n"
            f"- **Referensi:** *{info['ref']}*"
        )

    num_cols = col_meta["numeric"]
    cat_cols = col_meta["categorical"]
    two_cols = col_meta["two_group"]
    multi_cols = col_meta["multi_group"]

    with st.container(border=True, key="bordered_config"):
        if mod == "profil":
            c1, c2, c3 = st.columns([1.3, 1.5, 0.8])
            sel_num = c1.selectbox("Pilih Variabel Numerik", num_cols, index=num_cols.index("Cholesterol") if "Cholesterol" in num_cols else 0)
            sel_method = c2.selectbox(
                "Metode Kategorisasi Risiko",
                [
                    "PAK (Acuan Klinis Medis)",
                    "PAK (Skor Ideal Teoretis — Mi & SDi)",
                    "PAN (Mean ± SD Empiris)",
                ],
            )
            sel_k = c3.selectbox("Jumlah Kategori", [2, 3, 4, 5], index=1)

            ideal_min_val = None
            ideal_max_val = None
            if "Skor Ideal Teoretis" in sel_method:
                col_series = pd.to_numeric(df[sel_num], errors="coerce").dropna()
                def_min = float(col_series.min()) if not col_series.empty else 0.0
                def_max = float(col_series.max()) if not col_series.empty else 100.0
                m1, m2 = st.columns(2)
                ideal_min_val = m1.number_input("Skor Minimum Teoretis", value=def_min, step=1.0)
                ideal_max_val = m2.number_input("Skor Maksimum Teoretis", value=def_max, step=1.0)

            if st.button("Jalankan Analisis", type="primary"):
                try:
                    res = run_profile_and_risk(
                        df,
                        sel_num,
                        method=sel_method,
                        k_categories=int(sel_k),
                        ideal_min=ideal_min_val,
                        ideal_max=ideal_max_val,
                    )
                    res["col"] = sel_num
                    st.session_state.analysis_result = res
                    st.session_state.analysis_module_ran = mod
                except Exception as exc:
                    st.error(str(exc))

        elif mod == "asumsi":
            c1, c2 = st.columns(2)
            sel_num = c1.selectbox("Pilih Variabel Numerik", num_cols, index=num_cols.index("Cholesterol") if "Cholesterol" in num_cols else 0)
            group_options = ["(Tanpa Pengelompokan)"] + cat_cols
            sel_grp = c2.selectbox("Variabel Kelompok (untuk Levene's Test)", group_options, index=group_options.index("Heart Attack Risk") if "Heart Attack Risk" in group_options else 0)
            if st.button("Jalankan Analisis", type="primary"):
                try:
                    grp = None if sel_grp == "(Tanpa Pengelompokan)" else sel_grp
                    res = run_assumption_tests(df, sel_num, group_col=grp)
                    res["col"] = sel_num
                    res["group_col"] = grp
                    st.session_state.analysis_result = res
                    st.session_state.analysis_module_ran = mod
                except Exception as exc:
                    st.error(str(exc))

        elif mod == "komparasi_2":
            if not two_cols:
                st.warning("Tidak ditemukan kolom kategorik dengan tepat 2 kelompok pada dataset ini.")
                return
            c1, c2 = st.columns(2)
            sel_num = c1.selectbox("Variabel Numerik (Skor / Biomarker)", num_cols, index=num_cols.index("Cholesterol") if "Cholesterol" in num_cols else 0)
            sel_grp = c2.selectbox("Variabel Kelompok (Tepat 2 Kategori)", two_cols, index=two_cols.index("Heart Attack Risk") if "Heart Attack Risk" in two_cols else 0)
            if st.button("Jalankan Analisis", type="primary"):
                try:
                    res = run_two_group_comparison(df, sel_num, sel_grp)
                    res["col"] = sel_num
                    res["group_col"] = sel_grp
                    st.session_state.analysis_result = res
                    st.session_state.analysis_module_ran = mod
                except Exception as exc:
                    st.error(str(exc))

        elif mod == "komparasi_multi":
            if not multi_cols:
                st.warning("Tidak ditemukan kolom kategorik dengan minimal 3 kelompok pada dataset ini.")
                return
            c1, c2 = st.columns(2)
            sel_num = c1.selectbox("Variabel Numerik (Skor / Biomarker)", num_cols, index=num_cols.index("Cholesterol") if "Cholesterol" in num_cols else 0)
            sel_grp = c2.selectbox("Variabel Kelompok (>= 3 Kategori)", multi_cols, index=multi_cols.index("Diet") if "Diet" in multi_cols else 0)
            if st.button("Jalankan Analisis", type="primary"):
                try:
                    res = run_multi_group_comparison(df, sel_num, sel_grp)
                    res["col"] = sel_num
                    res["group_col"] = sel_grp
                    st.session_state.analysis_result = res
                    st.session_state.analysis_module_ran = mod
                except Exception as exc:
                    st.error(str(exc))

        elif mod == "asosiasi":
            if len(cat_cols) < 2:
                st.warning("Minimal dibutuhkan 2 variabel kategorik untuk uji Chi-Square.")
                return
            c1, c2 = st.columns(2)
            sel_r = c1.selectbox("Variabel Faktor Risiko (Baris)", cat_cols, index=cat_cols.index("Smoking") if "Smoking" in cat_cols else 0)
            sel_c = c2.selectbox("Variabel Target / Pasangan (Kolom)", cat_cols, index=cat_cols.index("Heart Attack Risk") if "Heart Attack Risk" in cat_cols else min(1, len(cat_cols) - 1))
            if st.button("Jalankan Analisis", type="primary"):
                try:
                    res = run_chi_square_association(df, sel_r, sel_c)
                    res["row_col"] = sel_r
                    res["col_col"] = sel_c
                    st.session_state.analysis_result = res
                    st.session_state.analysis_module_ran = mod
                except Exception as exc:
                    st.error(str(exc))

        elif mod == "korelasi_regresi":
            sub_mode = st.radio("Jenis Analisis", ["Korelasi (Pearson / Spearman)", "Regresi Linear Berganda"], horizontal=True)
            if sub_mode.startswith("Korelasi"):
                c1, c2 = st.columns([2.5, 1])
                default_corr = [c for c in ["Age", "Cholesterol", "Systolic_BP", "Diastolic_BP", "BMI", "Triglycerides"] if c in num_cols]
                if len(default_corr) < 2:
                    default_corr = num_cols[:4]
                sel_cols = c1.multiselect("Pilih Variabel Numerik (Minimal 2)", num_cols, default=default_corr)
                corr_method = c2.selectbox("Metode Korelasi", ["Pearson", "Spearman", "Kendall"])
                if st.button("Jalankan Analisis", type="primary"):
                    try:
                        res = run_correlation(df, sel_cols, method=corr_method)
                        res["sub_mode"] = "korelasi"
                        res["method"] = corr_method
                        st.session_state.analysis_result = res
                        st.session_state.analysis_module_ran = mod
                    except Exception as exc:
                        st.error(str(exc))
            else:
                c1, c2 = st.columns([1, 2.2])
                target_opts = num_cols + [c for c in two_cols if c not in num_cols]
                sel_target = c1.selectbox("Variabel Target (Y)", target_opts, index=target_opts.index("Systolic_BP") if "Systolic_BP" in target_opts else 0)
                pred_opts = [c for c in num_cols + two_cols if c != sel_target]
                default_preds = [c for c in ["Age", "Cholesterol", "BMI", "Exercise Hours Per Week", "Stress Level", "Sleep Hours Per Day"] if c in pred_opts]
                if not default_preds:
                    default_preds = pred_opts[:3]
                sel_preds = c2.multiselect("Variabel Prediktor (X)", pred_opts, default=default_preds)
                if st.button("Jalankan Analisis", type="primary"):
                    try:
                        res = run_multiple_regression(df, sel_target, sel_preds)
                        res["sub_mode"] = "regresi"
                        res["target"] = sel_target
                        st.session_state.analysis_result = res
                        st.session_state.analysis_module_ran = mod
                    except Exception as exc:
                        st.error(str(exc))

    # Stage 5: Render results if available for active module
    res = st.session_state.analysis_result
    if res is not None and st.session_state.analysis_module_ran == mod:
        render_stage_5_results(mod, res)


def render_stage_5_results(mod: str, res: dict[str, Any]) -> None:
    st.divider()
    st.markdown('<span class="hero-badge">Tahap 5 — Hasil Uji, Visualisasi & Penjelasan Klinis</span>', unsafe_allow_html=True)

    with st.container(key="clinical_box"):
        st.markdown(f"**Interpretasi Klinis Otomatis:**\n\n{res['narrative']}")

    export_sheets: dict[str, pd.DataFrame] = {
        "Narasi_Klinis": pd.DataFrame([{"Modul": mod, "Interpretasi Klinis": res["narrative"].replace("**", "").replace("*", "")}])
    }

    if mod == "profil":
        st.caption(res["cutoff_note"])
        t1, t2 = st.columns(2)
        with t1:
            st.subheader("Statistik Deskriptif")
            st.dataframe(res["stats_df"], use_container_width=True, hide_index=True)
        with t2:
            st.subheader("Distribusi Kategori Risiko")
            st.dataframe(res["risk_df"], use_container_width=True, hide_index=True)
            st.subheader("Tabel Distribusi Frekuensi")
            st.dataframe(res["freq_df"], use_container_width=True, hide_index=True)

        g1, g2 = st.columns(2)
        g3, g4 = st.columns(2)
        plot_df = pd.DataFrame({res["col"]: res["series"], "Kategori": res["categories"]})
        with g1:
            fig_hist = px.histogram(plot_df, x=res["col"], color="Kategori", nbins=30, title=f"Histogram {res['col']}")
            st.plotly_chart(fig_hist, use_container_width=True)
        with g2:
            risk_plot_df = res["risk_df"].copy()
            risk_plot_df["Label"] = risk_plot_df.apply(
                lambda r: f"{int(r['Frekuensi'])} ({r['Persentase (%)']:.2f}%)", axis=1
            )
            fig_cat_bar = px.bar(
                risk_plot_df,
                x="Kategori Risiko",
                y="Frekuensi",
                color="Kategori Risiko",
                text="Label",
                title=f"Distribusi {len(risk_plot_df)} Kategori — {res['col']}",
            )
            fig_cat_bar.update_traces(textposition="outside", showlegend=False)
            fig_cat_bar.update_yaxes(range=[0, float(risk_plot_df["Frekuensi"].max()) * 1.15])
            st.plotly_chart(fig_cat_bar, use_container_width=True)
        with g3:
            fig_box = px.box(plot_df, y=res["col"], title=f"Boxplot {res['col']}", color_discrete_sequence=["#991b1b"])
            st.plotly_chart(fig_box, use_container_width=True)
        with g4:
            fig_vio = px.violin(plot_df, y=res["col"], box=True, title=f"Violin Plot {res['col']}", color_discrete_sequence=["#b91c1c"])
            st.plotly_chart(fig_vio, use_container_width=True)

        with st.expander("Detail Kategorisasi per Pasien (500 Baris Pertama)"):
            st.dataframe(res["detail_df"].head(500), use_container_width=True, hide_index=True)

        export_sheets["Statistik_Deskriptif"] = res["stats_df"]
        export_sheets["Kategori_Risiko"] = res["risk_df"]
        export_sheets["Distribusi_Frekuensi"] = res["freq_df"]

    elif mod == "asumsi":
        st.subheader("Hasil Uji Normalitas & Homogenitas")
        st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

        qq_df = res["qq_df"]
        fig_qq = px.scatter(qq_df, x="Theoretical Quantiles", y="Sample Quantiles", title=f"Normal Q-Q Plot ({res['col']})", opacity=0.6)
        slope, intercept = np.polyfit(qq_df["Theoretical Quantiles"], qq_df["Sample Quantiles"], 1)
        line_x = np.array([qq_df["Theoretical Quantiles"].min(), qq_df["Theoretical Quantiles"].max()])
        fig_qq.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="Garis Normal", line=dict(color="#991b1b", width=2)))

        if res.get("group_col"):
            g_left, g_right = st.columns(2)
            with g_left:
                st.plotly_chart(fig_qq, use_container_width=True)
            with g_right:
                fig_hom = px.box(
                    res["clean_df"],
                    x=res["group_col"],
                    y=res["col"],
                    color=res["group_col"],
                    title=f"Sebaran {res['col']} per Kelompok ({res['group_col']})",
                )
                st.plotly_chart(fig_hom, use_container_width=True)
        else:
            st.plotly_chart(fig_qq, use_container_width=True)

        export_sheets["Uji_Asumsi"] = res["summary_df"]

    elif mod == "komparasi_2":
        c1, c2 = st.columns([1.1, 1.3])
        with c1:
            st.subheader("Ringkasan per Kelompok")
            st.dataframe(res["group_df"], use_container_width=True, hide_index=True)
            st.subheader("Hasil Uji Hipotesis")
            st.dataframe(res["test_df"], use_container_width=True, hide_index=True)
        with c2:
            fig_box = px.box(
                res["clean_df"],
                x=res["group_col"],
                y=res["col"],
                color=res["group_col"],
                title=f"Perbandingan {res['col']} menurut {res['group_col']}",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        export_sheets["Statistik_Kelompok"] = res["group_df"]
        export_sheets["Hasil_Uji_2_Kelompok"] = res["test_df"]

    elif mod == "komparasi_multi":
        c1, c2 = st.columns([1.1, 1.3])
        with c1:
            st.subheader("Ringkasan per Kelompok")
            st.dataframe(res["group_df"], use_container_width=True, hide_index=True)
            st.subheader("Hasil Uji ANOVA & Kruskal-Wallis")
            st.dataframe(res["test_df"], use_container_width=True, hide_index=True)
        with c2:
            fig_box = px.box(
                res["clean_df"],
                x=res["group_col"],
                y=res["col"],
                color=res["group_col"],
                title=f"Perbandingan {res['col']} antar {res['group_col']}",
            )
            st.plotly_chart(fig_box, use_container_width=True)

        st.subheader("Uji Lanjut Post-Hoc Tukey HSD")
        st.dataframe(res["tukey_df"], use_container_width=True, hide_index=True)

        export_sheets["Statistik_Kelompok"] = res["group_df"]
        export_sheets["Hasil_Uji_Omnibus"] = res["test_df"]
        export_sheets["Post_Hoc_Tukey_HSD"] = res["tukey_df"]

    elif mod == "asosiasi":
        c1, c2 = st.columns([1.1, 1.3])
        with c1:
            st.subheader("Hasil Uji Chi-Square & Cramér's V")
            st.dataframe(res["test_df"], use_container_width=True, hide_index=True)
            st.subheader("Tabel Kontingensi (Frekuensi)")
            st.dataframe(res["crosstab_df"], use_container_width=True, hide_index=True)
        with c2:
            ct_long = res["crosstab"].reset_index().melt(id_vars=res["row_col"], var_name=res["col_col"], value_name="Jumlah Pasien")
            fig_bar = px.bar(
                ct_long,
                x=res["row_col"],
                y="Jumlah Pasien",
                color=res["col_col"],
                barmode="group",
                title=f"Grafik Batang Berkelompok: {res['row_col']} vs {res['col_col']}",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        export_sheets["Hasil_Chi_Square"] = res["test_df"]
        export_sheets["Tabel_Kontingensi"] = res["crosstab_df"]

    elif mod == "korelasi_regresi":
        if res["sub_mode"] == "korelasi":
            c1, c2 = st.columns([1.1, 1.2])
            with c1:
                st.subheader(f"Tabel Pasangan Korelasi ({res['method']})")
                st.dataframe(res["pairs_df"], use_container_width=True, hide_index=True)
            with c2:
                fig_heat = px.imshow(
                    res["corr_matrix"],
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title=f"Heatmap Korelasi {res['method']}",
                )
                st.plotly_chart(fig_heat, use_container_width=True)

            export_sheets["Matriks_Korelasi"] = res["corr_matrix"].reset_index()
            export_sheets["Pasangan_Korelasi"] = res["pairs_df"]
        else:
            c1, c2 = st.columns([1, 1.5])
            with c1:
                st.subheader("Ringkasan Model Regresi")
                st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)
            with c2:
                fig_res = px.scatter(
                    x=res["fitted"],
                    y=res["residuals"],
                    labels={"x": f"Nilai Prediksi ({res['target']})", "y": "Residual"},
                    title="Plot Residual vs Nilai Prediksi",
                    opacity=0.5,
                )
                fig_res.add_hline(y=0, line_dash="dash", line_color="#991b1b")
                st.plotly_chart(fig_res, use_container_width=True)

            st.subheader("Koefisien Regresi Linear Berganda, Std. Beta & VIF")
            st.dataframe(res["coef_df"], use_container_width=True, hide_index=True)

            st.subheader("Statistik Residual")
            st.dataframe(res["resid_stats_df"], use_container_width=True, hide_index=True)

            export_sheets["Ringkasan_Regresi"] = res["summary_df"]
            export_sheets["Koefisien_Regresi"] = res["coef_df"]
            export_sheets["Statistik_Residual"] = res["resid_stats_df"]

    excel_bytes = export_results_to_excel(export_sheets)
    st.download_button(
        label="Unduh Laporan Hasil Analisis (.xlsx)",
        data=excel_bytes,
        file_name=f"CardioStat_Lab_{mod}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )


def render_dataset_bar(df: pd.DataFrame) -> None:
    """Compact toolbar shown after a dataset is loaded, keeping upload accessible."""
    name = st.session_state.dataset_name or "Dataset pasien"
    if name.startswith("upload:"):
        name = name.split(":", 2)[1]
    elif name.startswith("default:"):
        name = name.split(":", 1)[1]

    info_col, action_col = st.columns([4.2, 1], vertical_alignment="center")
    with info_col:
        safe_name = (
            str(name)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        st.markdown(
            f"""
            <div class="dataset-pill">
                <span class="dataset-dot"></span>
                <span><b>Dataset aktif:</b> {safe_name} &nbsp;·&nbsp; {len(df):,} pasien &nbsp;·&nbsp; {df.shape[1]} variabel</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button("Ganti Dataset", key="change_dataset_btn", use_container_width=True):
            st.session_state.df = None
            st.session_state.dataset_name = None
            st.session_state.bp_parsed = False
            st.session_state.active_module = None
            st.session_state.analysis_result = None
            st.session_state.analysis_module_ran = None
            st.session_state.table_page = 1
            st.rerun()


def main() -> None:
    init_session_state()
    render_header()

    df = st.session_state.df
    if df is None:
        render_stage_1_upload()
        return

    render_dataset_bar(df)

    tab_dash, tab_lab = st.tabs(["Dashboard Ringkasan Klinis", "Laboratorium Uji Statistik"])
    with tab_dash:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        render_dashboard(df)
    with tab_lab:
        render_stage_2_preview(df)
        render_stage_3_navbar()
        col_meta = classify_columns(df)
        render_stage_4_and_5(df, col_meta)


if __name__ == "__main__":
    main()
