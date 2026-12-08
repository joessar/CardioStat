"""CardioStat Lab — Sistem Analisis Empiris Faktor Risiko Serangan Jantung Berbasis Statistika Terapan."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import html
import importlib
import mimetypes
from datetime import datetime
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats as scipy_stats
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import stats_engine

importlib.reload(stats_engine)
from dashboard import ICONS, render_dashboard
from stats_engine import (
    CLINICAL_CUTOFFS,
    classify_columns,
    export_results_to_excel,
    format_p_value,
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
TEMPLATE_DATASET_PATH = Path(__file__).parent / "data" / "template_dataset_cardiostat.xlsx"
ASSETS_DIR = Path(__file__).parent / "assets"
# Favicon HD: logo.svg (vektor hasil tracing logo.png) dipakai lebih dulu,
# dengan logo-icon.png sebagai fallback raster untuk page_icon/apple-touch.
FAVICON_SVG = ASSETS_DIR / "logo.svg"
FAVICON_ICON = ASSETS_DIR / "logo-icon.png"
FAVICON_SOURCE = ASSETS_DIR / "logo.png"

ANALYSIS_MODULES = [
    ("profil", "1. Deskriptif & Risiko (PAN/PAK)"),
    ("asumsi", "2. Uji Asumsi (Shapiro-Wilk & Levene)"),
    ("komparasi_2", "3. Uji Beda 2 Kelompok (t-test / Mann-Whitney)"),
    ("komparasi_multi", "4. Uji Beda >2 Kelompok (ANOVA / Kruskal-Wallis)"),
    ("asosiasi", "5. Uji Asosiasi (Chi-Square & Cramér's V)"),
    ("korelasi_regresi", "6. Korelasi & Regresi Berganda"),
]

MAIN_TAB_DASHBOARD = "Dashboard Ringkasan Klinis"
MAIN_TAB_LAB = "Laboratorium Uji Statistik"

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

MODULE_FORMULAS: dict[str, list[dict[str, Any]]] = {
    "profil": [
        # [RUMUS 1.1] -> stats_engine.py (run_profile_and_risk)
        {
            "code_ref": "stats_engine.py · [RUMUS 1.1]",
            "name": "Rata-Rata (Mean) & Simpangan Baku Sampel (SD)",
            "latex": r"\begin{gathered} \bar{x} = \dfrac{1}{n}\displaystyle\sum_{i=1}^{n} x_i \\[20pt] s = \sqrt{\dfrac{\displaystyle\sum_{i=1}^{n}(x_i - \bar{x})^2}{n - 1}} \end{gathered}",
            "symbols": [
                ("x̄", "Rata-rata nilai biomarker sampel"),
                ("n", "Jumlah observasi pasien valid"),
                ("xᵢ", "Nilai biomarker pasien ke-i"),
                ("s", "Simpangan baku sampel (pembagi n − 1 / koreksi Bessel)"),
            ],
            "reason": "Mengukur pusat dan sebaran parameter klinis pasien (misalnya kolesterol atau tekanan darah). Pembagi n − 1 digunakan karena perhitungan berasal dari data sampel, bukan keseluruhan populasi, sehingga menghasilkan estimasi varians yang tidak bias.",
            "steps": [
                "Bersihkan data dari nilai kosong (`NaN`) pada kolom numerik sehingga tersisa `n` observasi valid.",
                "Jumlahkan seluruh nilai `xᵢ`, lalu bagi dengan `n` untuk memperoleh rata-rata sampel `x̄`.",
                "Hitung selisih kuadrat `(xᵢ − x̄)²` untuk setiap pasien, lalu jumlahkan seluruhnya.",
                "Bagi hasil penjumlahan kuadrat dengan `n − 1` (koreksi Bessel) lalu akarkan untuk memperoleh simpangan baku `s`.",
            ],
        },
        # [RUMUS 1.2] -> stats_engine.py (run_profile_and_risk)
        {
            "code_ref": "stats_engine.py · [RUMUS 1.2]",
            "name": "Standard Error (SE) & 95% Confidence Interval (CI)",
            "latex": r"\begin{gathered} SE = \dfrac{s}{\sqrt{n}} \\[20pt] CI_{95\%} = \bar{x} \pm t_{0.025,\, n-1} \cdot SE \end{gathered}",
            "symbols": [
                ("SE", "Galat baku rata-rata sampel"),
                ("t₀.₀₂₅, ₙ₋₁", "Nilai kritis distribusi-t Student pada α = 0.05 (dua arah) dengan derajat bebas n − 1"),
                ("CI₉₅%", "Interval kepercayaan 95% bagi rata-rata populasi"),
            ],
            "reason": "Rata-rata sampel saja belum menggambarkan ketidakpastian estimasi. SE dan CI 95% menunjukkan rentang nilai di mana rata-rata populasi pasien yang sebenarnya kemungkinan besar berada dengan tingkat kepercayaan 95%.",
            "steps": [
                "Ambil nilai simpangan baku sampel `s` dan jumlah data valid `n` dari tahap sebelumnya.",
                "Hitung galat baku `SE = s / √n`.",
                "Tentukan nilai kritis distribusi-t `t₀.₀₂₅, ₙ₋₁` dengan derajat bebas `df = n − 1` pada taraf signifikansi dua arah 5%.",
                "Hitung batas bawah `x̄ − t · SE` dan batas atas `x̄ + t · SE` untuk memperoleh rentang kepercayaan 95%.",
            ],
        },
        # [RUMUS 1.3] -> stats_engine.py (run_profile_and_risk & _build_frequency_table)
        {
            "code_ref": "stats_engine.py · [RUMUS 1.3]",
            "name": "Coefficient of Variation (CV%) & Aturan Sturges",
            "latex": r"\begin{gathered} CV(\%) = \dfrac{s}{\bar{x}} \times 100\% \\[20pt] k = \lceil \log_2(n) + 1 \rceil \end{gathered}",
            "symbols": [
                ("CV(%)", "Koefisien variasi relatif terhadap nilai rata-rata"),
                ("k", "Jumlah kelas interval pada tabel distribusi frekuensi"),
                ("n", "Jumlah observasi pasien valid"),
            ],
            "reason": "CV(%) berguna untuk membandingkan tingkat heterogenitas antar biomarker yang satuannya berbeda (misalnya Kolesterol dalam mg/dL vs BMI dalam kg/m²). Aturan Sturges menentukan jumlah kelas interval yang proporsional terhadap ukuran sampel n agar histogram dan tabel frekuensi tidak terlalu padat atau renggang.",
            "steps": [
                "Bagi simpangan baku `s` dengan rata-rata `x̄`, lalu kalikan `100%` untuk mendapatkan `CV(%)`.",
                "Hitung `log₂(n) + 1` dari jumlah observasi valid `n`.",
                "Bulatkan ke atas (`ceil`) untuk memperoleh jumlah kelas interval `k` (Aturan Sturges).",
                "Bagi rentang `(Xₘₐₓ − Xₘᵢₙ)` dengan `k` untuk membentuk lebar kelas interval histogram dan tabel frekuensi.",
            ],
        },
        # [RUMUS 1.4] -> stats_engine.py (CLINICAL_CUTOFFS, _pan_scheme & run_profile_and_risk)
        {
            "code_ref": "stats_engine.py · [RUMUS 1.4]",
            "name": "Kategorisasi Risiko: PAN Empiris & PAK Skor Ideal Teoretis",
            "latex": r"\begin{gathered} \text{PAN (3 Kategori): } \left[\bar{x} - s,\; \bar{x} + s\right] \\[20pt] \text{PAK Ideal: } M_i = \dfrac{X_{\min} + X_{\max}}{2}, \qquad SD_i = \dfrac{X_{\max} - X_{\min}}{6} \end{gathered}",
            "symbols": [
                ("Mᵢ", "Rata-rata teoretis ideal berdasarkan rentang skala instrumen"),
                ("SDᵢ", "Simpangan baku teoretis ideal (±3 SD mencakup ~99.7% sebaran normal)"),
                ("Xₘᵢₙ, Xₘₐₓ", "Skor minimum dan maksimum teoretis parameter"),
            ],
            "reason": "**PAK Acuan Klinis** dipakai untuk parameter berstandar medis baku (AHA/WHO/NCEP) karena ambang risikonya berlaku universal. **PAK Skor Ideal** (Mᵢ, SDᵢ) dipakai saat evaluasi mengacu pada batas skala instrumen teoretis. **PAN** (x̄ ± s) dipakai sebagai norma relatif kelompok saat belum ada ambang klinis tetap.",
            "steps": [
                "Jika memilih **PAK Acuan Klinis** dan kolom memiliki standar medis (AHA/WHO/NCEP), kelompokkan pasien langsung dengan ambang batas klinis tetap.",
                "Jika memilih **PAK Skor Ideal**, tentukan `Xₘᵢₙ` dan `Xₘₐₓ` teoretis, lalu hitung `Mᵢ = (Xₘᵢₙ + Xₘₐₓ)/2` dan `SDᵢ = (Xₘₐₓ − Xₘᵢₙ)/6`.",
                "Jika memakai **PAN Empiris** (3 kategori), tentukan batas bawah `x̄ − s` dan batas atas `x̄ + s` dari data sampel.",
                "Hitung frekuensi dan persentase pasien pada setiap kategori risiko (Rendah, Sedang, Tinggi).",
            ],
        },
    ],
    "asumsi": [
        # [RUMUS 2.1] -> stats_engine.py (run_assumption_tests)
        {
            "code_ref": "stats_engine.py · [RUMUS 2.1]",
            "name": "Uji Normalitas Shapiro–Wilk (W)",
            "latex": r"W = \dfrac{\left(\displaystyle\sum_{i=1}^{n} a_i x_{(i)}\right)^2}{\displaystyle\sum_{i=1}^{n}(x_i - \bar{x})^2}",
            "symbols": [
                ("x₍ᵢ₎", "Nilai pasien yang telah diurutkan dari terkecil hingga terbesar"),
                ("aᵢ", "Konstanta bobot teoretis dari nilai ekspektasi & matriks kovarians statistik urutan normal standar"),
                ("x̄", "Rata-rata sampel"),
            ],
            "reason": "Shapiro–Wilk dipilih karena memiliki daya uji (statistical power) paling tinggi dibanding uji Kolmogorov–Smirnov untuk mendeteksi penyimpangan distribusi normal. Jika jumlah baris melebihi 5.000, sistem otomatis mengambil 5.000 sampel acak karena batas keandalan komputasi p-value Shapiro–Wilk adalah n ≤ 5.000.",
            "steps": [
                "Jika total data valid `> 5.000`, ambil `5.000` sampel acak (`random_state=42`); jika tidak, gunakan seluruh data.",
                "Urutkan nilai sampel dari terkecil hingga terbesar menjadi statistik urutan `x₍₁₎ ≤ x₍₂₎ ≤ ... ≤ x₍ₙ₎`.",
                "Kalikan setiap `x₍ᵢ₎` dengan bobot teoretis normal `aᵢ`, jumlahkan dan kuadratkan sebagai pembilang, lalu bagi dengan jumlah kuadrat deviasi `Σ(xᵢ − x̄)²` untuk mendapat nilai `W`.",
                "Bandingkan `p-value` terhadap `α = 0.05`: jika `p ≥ 0.05`, data konsisten dengan distribusi normal; jika `p < 0.05`, data tidak normal.",
            ],
        },
        # [RUMUS 2.2] -> stats_engine.py (run_assumption_tests)
        {
            "code_ref": "stats_engine.py · [RUMUS 2.2]",
            "name": "Uji Homogenitas Varians Levene (Berbasis Median / Brown–Forsythe)",
            "latex": r"\begin{gathered} W_{\text{Levene}} = \dfrac{(N - k)}{(k - 1)} \cdot \dfrac{\displaystyle\sum_{i=1}^{k} n_i (\bar{Z}_{i\cdot} - \bar{Z}_{\cdot\cdot})^2}{\displaystyle\sum_{i=1}^{k}\displaystyle\sum_{j=1}^{n_i} (Z_{ij} - \bar{Z}_{i\cdot})^2} \\[20pt] Z_{ij} = \left|X_{ij} - \tilde{X}_i\right| \end{gathered}",
            "symbols": [
                ("Zᵢⱼ", "Selisih absolut nilai pasien terhadap median kelompoknya (X̃ᵢ)"),
                ("k", "Jumlah kelompok yang dibandingkan"),
                ("N", "Total observasi di seluruh kelompok"),
                ("nᵢ", "Jumlah pasien pada kelompok ke-i"),
            ],
            "reason": "Menguji apakah keragaman (varians) antar kelompok pasien setara sebelum menjalankan uji parametrik. Varian Levene berbasis **median** (Brown–Forsythe) digunakan sebagai standar karena jauh lebih tahan (robust) terhadap data klinis yang miring atau mengandung nilai ekstrem dibanding uji Bartlett maupun Levene berbasis mean.",
            "steps": [
                "Hitung median `X̃ᵢ` pada masing-masing kelompok pasien (`k` kelompok).",
                "Transformasi setiap nilai `Xᵢⱼ` menjadi jarak absolut terhadap median kelompoknya: `Zᵢⱼ = |Xᵢⱼ − X̃ᵢ|`.",
                "Hitung rata-rata jarak absolut per kelompok `Z̄ᵢ·` dan rata-rata global `Z̄··`, lalu terapkan rasio F antar/dalam kelompok pada nilai `Zᵢⱼ`.",
                "Periksa `p-value` (`df1 = k − 1`, `df2 = N − k`): jika `p ≥ 0.05`, varians homogen; jika `p < 0.05`, varians tidak homogen.",
            ],
        },
    ],
    "komparasi_2": [
        # [RUMUS 3.1] -> stats_engine.py (run_two_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 3.1]",
            "name": "Independent t-test (Student vs Welch)",
            "latex": r"\begin{gathered} t_{\text{Student}} = \dfrac{\bar{x}_1 - \bar{x}_2}{s_p\sqrt{\dfrac{1}{n_1} + \dfrac{1}{n_2}}}, \qquad s_p = \sqrt{\dfrac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}} \\[20pt] t_{\text{Welch}} = \dfrac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}} \end{gathered}",
            "symbols": [
                ("x̄₁, x̄₂", "Rata-rata biomarker kelompok 1 dan kelompok 2"),
                ("s₁, s₂", "Simpangan baku masing-masing kelompok"),
                ("sₚ", "Simpangan baku gabungan (pooled SD) untuk varians homogen"),
                ("n₁, n₂", "Jumlah pasien pada kelompok 1 dan kelompok 2"),
            ],
            "reason": "Digunakan untuk menguji perbedaan rata-rata dua kelompok pasien independen (mis. Berisiko vs Tidak Berisiko). Sistem memilih **Student t-test** jika uji Levene homogen (p ≥ 0.05), dan otomatis beralih ke **Welch t-test** jika varians tidak homogen agar tingkat kesalahan tipe I tetap terkendali.",
            "steps": [
                "Pisahkan data numerik menjadi dua kelompok (`n₁`, `x̄₁`, `s₁` dan `n₂`, `x̄₂`, `s₂`).",
                "Jalankan uji Levene berbasis median: jika `p ≥ 0.05` gunakan **Student t-test** (dengan `sₚ`), jika `p < 0.05` gunakan **Welch t-test**.",
                "Hitung selisih rata-rata `(x̄₁ − x̄₂)` dibagi standard error selisih rata-rata untuk mendapat nilai `t`.",
                "Evaluasi `p-value` terhadap `α = 0.05` serta rentang **95% CI** selisih rata-rata (signifikan jika `p < 0.05`).",
            ],
        },
        # [RUMUS 3.2] -> stats_engine.py (run_two_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 3.2]",
            "name": "Uji Mann–Whitney U (Alternatif Nonparametrik)",
            "latex": r"\begin{gathered} U_1 = R_1 - \dfrac{n_1(n_1 + 1)}{2} \\[20pt] U_2 = n_1 n_2 - U_1 \end{gathered}",
            "symbols": [
                ("R₁", "Jumlah peringkat (rank sum) kelompok 1 setelah seluruh data kedua kelompok digabung dan diurutkan"),
                ("n₁, n₂", "Ukuran sampel masing-masing kelompok"),
                ("U₁", "Statistik uji yang dikembalikan fungsi mannwhitneyu untuk kelompok 1 (U₁ + U₂ = n₁n₂)"),
            ],
            "reason": "Data biomarker klinis sering tidak berdistribusi normal atau memiliki pencilan (outlier). Karena bekerja pada **peringkat data** alih-alih nilai mentah, Mann–Whitney U memberikan hasil perbandingan yang valid dan tidak terdistorsi oleh pencilan.",
            "steps": [
                "Gabungkan seluruh observasi kelompok 1 dan kelompok 2 (`n₁ + n₂`), lalu urutkan dari nilai terkecil hingga terbesar.",
                "Beri peringkat `1` sampai `n₁ + n₂` pada seluruh data (nilai kembar mendapat rata-rata peringkat).",
                "Jumlahkan seluruh peringkat milik kelompok 1 untuk memperoleh `R₁`, lalu hitung `U₁ = R₁ − n₁(n₁ + 1)/2` dan `U₂ = n₁n₂ − U₁`.",
                "Uji signifikansi dua arah berdasarkan distribusi `U` (pendekatan normal pada sampel besar) terhadap `α = 0.05`.",
            ],
        },
        # [RUMUS 3.3] -> stats_engine.py (run_two_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 3.3]",
            "name": "Effect Size: Cohen's d & Rank-Biserial Correlation",
            "latex": r"\begin{gathered} d = \dfrac{\bar{x}_1 - \bar{x}_2}{s_p} \\[20pt] r_{rb} = 1 - \dfrac{2 U_1}{n_1 n_2} \end{gathered}",
            "symbols": [
                ("d", "Besaran efek terstandar untuk t-test (< 0.2 sangat kecil, 0.2–0.5 kecil, 0.5–0.8 sedang, ≥ 0.8 besar)"),
                ("r_rb", "Korelasi rank-biserial yang dihitung langsung dari U₁ Mann–Whitney"),
                ("sₚ", "Simpangan baku gabungan kedua kelompok"),
            ],
            "reason": "Pada dataset klinis berjumlah ribuan pasien, perbedaan yang sangat kecil sekalipun bisa menghasilkan p < 0.05. **Cohen's d** dan **r_rb** mengukur seberapa besar perbedaan tersebut secara klinis/praktis, bukan sekadar signifikan secara statistik.",
            "steps": [
                "Untuk **Cohen's d**, bagi selisih rata-rata `(x̄₁ − x̄₂)` dengan simpangan baku gabungan `sₚ`.",
                "Interpretasikan `|d|`: `< 0.2` sangat kecil, `0.2–0.5` kecil, `0.5–0.8` sedang, `≥ 0.8` besar.",
                "Untuk **Rank-Biserial (`r_rb`)**, substitusikan nilai `U₁` dari Mann–Whitney U ke rumus `1 − 2U₁ / (n₁n₂)`.",
                "Gunakan besar efek ini untuk menilai apakah perbedaan antar kelompok bermakna secara klinis.",
            ],
        },
    ],
    "komparasi_multi": [
        # [RUMUS 4.1] -> stats_engine.py (run_multi_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 4.1]",
            "name": "One-Way ANOVA (F) & Eta-Squared (η²)",
            "latex": r"\begin{gathered} F = \dfrac{MS_{\text{between}}}{MS_{\text{within}}} = \dfrac{SS_{\text{between}} / (k - 1)}{SS_{\text{within}} / (N - k)} \\[20pt] \eta^2 = \dfrac{SS_{\text{between}}}{SS_{\text{total}}} \end{gathered}",
            "symbols": [
                ("SS_between", "Jumlah kuadrat variasi antar kelompok"),
                ("SS_within", "Jumlah kuadrat variasi di dalam masing-masing kelompok"),
                ("k, N", "Jumlah kelompok (≥ 3) dan total pasien"),
                ("η²", "Proporsi variasi total yang dijelaskan oleh perbedaan kelompok"),
            ],
            "reason": "Membandingkan lebih dari 2 kelompok dengan banyak uji-t berulang akan melipatgandakan peluang error positif palsu (Type I error). **One-Way ANOVA** menguji seluruh kelompok secara serentak dalam satu uji omnibus, sedangkan **η²** mengukur besar kontribusi perbedaan kelompok terhadap variasi klinis.",
            "steps": [
                "Hitung rata-rata global (`grand mean`) dan rata-rata setiap kelompok (`k` kelompok, total `N` pasien).",
                "Hitung variasi antar kelompok `SS_between = Σ nᵢ(x̄ᵢ − x̄_global)²` dan variasi total `SS_total`, lalu `SS_within = SS_total − SS_between`.",
                "Bagi masing-masing dengan derajat bebas (`df1 = k − 1`, `df2 = N − k`) untuk mendapat `MS_between` dan `MS_within`, lalu hitung `F = MS_between / MS_within`.",
                "Hitung ukuran efek `η² = SS_between / SS_total` (`< 0.06` kecil, `0.06–0.14` sedang, `≥ 0.14` besar) dan cek `p < 0.05`.",
            ],
        },
        # [RUMUS 4.2] -> stats_engine.py (run_multi_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 4.2]",
            "name": "Kruskal–Wallis (H) & Epsilon-Squared (ε²)",
            "latex": r"\begin{gathered} H = \dfrac{12}{N(N+1)}\displaystyle\sum_{i=1}^{k}\dfrac{R_i^2}{n_i} - 3(N+1) \\[20pt] \varepsilon^2 = \max\!\left(0,\; \dfrac{H - k + 1}{N - k}\right) \end{gathered}",
            "symbols": [
                ("Rᵢ", "Jumlah peringkat pada kelompok ke-i"),
                ("nᵢ", "Jumlah pasien pada kelompok ke-i"),
                ("ε²", "Estimasi besaran efek nonparametrik (dibatasi minimum 0)"),
            ],
            "reason": "Merupakan padanan nonparametrik dari One-Way ANOVA ketika asumsi normalitas atau homogenitas varians tidak terpenuhi. ε² melengkapi nilai H dan p-value agar besar perbedaan antar kelompok tetap terukur.",
            "steps": [
                "Gabungkan seluruh data dari `k` kelompok (`N` pasien), urutkan, dan beri peringkat `1..N` (dengan rata-rata peringkat untuk nilai kembar).",
                "Hitung jumlah peringkat `Rᵢ` di masing-masing kelompok, lalu substitusikan `Rᵢ² / nᵢ` ke rumus statistik `H`.",
                "Hitung `p-value` terhadap distribusi Chi-Square berderajat bebas `df = k − 1` (signifikan jika `p < 0.05`).",
                "Hitung besaran efek nonparametrik `ε² = max(0, (H − k + 1) / (N − k))`.",
            ],
        },
        # [RUMUS 4.3] -> stats_engine.py (run_multi_group_comparison)
        {
            "code_ref": "stats_engine.py · [RUMUS 4.3]",
            "name": "Uji Lanjut Post-Hoc Tukey HSD",
            "latex": r"HSD = q_{\alpha,\, k,\, N-k} \cdot \sqrt{\dfrac{MS_{\text{within}}}{2}\left(\dfrac{1}{n_i} + \dfrac{1}{n_j}\right)}",
            "symbols": [
                ("q_α,k,N−k", "Nilai kritis distribusi Studentized Range pada taraf α = 0.05"),
                ("MS_within", "Mean square error di dalam kelompok"),
                ("nᵢ, nⱼ", "Jumlah pasien pada pasangan kelompok ke-i dan ke-j"),
            ],
            "reason": "Uji omnibus ANOVA hanya memberi tahu bahwa *minimal ada satu pasang* kelompok yang berbeda, bukan pasangan mana yang berbeda. **Tukey HSD** menguji seluruh pasangan kelompok sekaligus sambil mengontrol Family-Wise Error Rate (FWER) agar tingkat signifikansi tetap terjaga pada α = 0.05.",
            "steps": [
                "Ambil nilai `MS_within` dari tabel ANOVA dan nilai kritis Studentized Range `q_α,k,N−k` pada `α = 0.05`.",
                "Untuk setiap pasangan kelompok `(i, j)`, hitung selisih rata-rata `|x̄ᵢ − x̄ⱼ|` dan ambang batas `HSD` (atau versi Tukey-Kramer bila `nᵢ ≠ nⱼ`).",
                "Pasangan kelompok dinyatakan berbeda signifikan (`reject = True`) bila `|x̄ᵢ − x̄ⱼ| > HSD` (ekuivalen `p-adj < 0.05`).",
            ],
        },
    ],
    "asosiasi": [
        # [RUMUS 5.1] -> stats_engine.py (run_chi_square_association)
        {
            "code_ref": "stats_engine.py · [RUMUS 5.1]",
            "name": "Uji Chi-Square Independensi (χ²)",
            "latex": r"\begin{gathered} \chi^2 = \displaystyle\sum_{i=1}^{r}\displaystyle\sum_{j=1}^{c} \dfrac{(O_{ij} - E_{ij})^2}{E_{ij}} \\[20pt] E_{ij} = \dfrac{R_i \cdot C_j}{N}, \qquad df = (r-1)(c-1) \end{gathered}",
            "symbols": [
                ("Oᵢⱼ", "Frekuensi observasi pada baris ke-i dan kolom ke-j"),
                ("Eᵢⱼ", "Frekuensi harapan jika kedua variabel saling bebas"),
                ("Rᵢ, Cⱼ", "Total frekuensi baris ke-i dan kolom ke-j"),
                ("df", "Derajat bebas tabel kontingensi r × c (pada 2 × 2, chi2_contingency otomatis memakai koreksi Yates)"),
            ],
            "reason": "Mengukur apakah distribusi proporsi suatu faktor risiko kategorik (mis. Merokok atau Diabetes) berbeda nyata terhadap status risiko serangan jantung dibanding ekspektasi acak. Pemeriksaan syarat **minimum expected count (Eᵢⱼ ≥ 5)** diperlukan agar pendekatan distribusi χ² tetap akurat.",
            "steps": [
                "Susun tabel kontingensi frekuensi observasi `Oᵢⱼ` berukuran `r × c` serta total baris `Rᵢ`, total kolom `Cⱼ`, dan total sampel `N`.",
                "Hitung frekuensi harapan setiap sel jika kedua variabel independen: `Eᵢⱼ = (Rᵢ · Cⱼ) / N` (cek apakah `min Eᵢⱼ ≥ 5`).",
                "Hitung kontribusi `(Oᵢⱼ − Eᵢⱼ)² / Eᵢⱼ` di tiap sel lalu jumlahkan (pada tabel 2×2 fungsi `chi2_contingency` menerapkan koreksi Yates).",
                "Bandingkan nilai `χ²` pada derajat bebas `df = (r − 1)(c − 1)` untuk memperoleh `p-value` (signifikan bila `p < 0.05`).",
            ],
        },
        # [RUMUS 5.2] -> stats_engine.py (run_chi_square_association)
        {
            "code_ref": "stats_engine.py · [RUMUS 5.2]",
            "name": "Cramér's V (Kekuatan Asosiasi Kategorik)",
            "latex": r"V = \sqrt{\dfrac{\chi^2}{N \cdot \min(r - 1,\; c - 1)}}",
            "symbols": [
                ("N", "Total observasi pasien pada tabel kontingensi"),
                ("r, c", "Jumlah kategori baris dan jumlah kategori kolom"),
                ("V", "Indeks kekuatan asosiasi pada rentang 0 (tidak ada asosiasi) hingga 1 (asosiasi sempurna)"),
            ],
            "reason": "Nilai statistik χ² membesar secara otomatis seiring bertambahnya ukuran sampel N dan jumlah sel tabel. **Cramér's V** menormalkan nilai χ² ke skala 0–1 sehingga kekuatan hubungan antar faktor risiko dapat dibandingkan secara adil lintas variabel dan ukuran sampel.",
            "steps": [
                "Ambil statistik `χ²`, total observasi `N`, jumlah baris `r`, dan jumlah kolom `c`.",
                "Tentukan dimensi minimum dikurangi satu: `min(r − 1, c − 1)`.",
                "Bagi `χ²` dengan `N · min(r − 1, c − 1)`, lalu tarik akar kuadrat untuk memperoleh `V`.",
                "Klasifikasikan kekuatan asosiasi: `< 0.1` lemah, `0.1–0.3` sedang, `≥ 0.3` kuat.",
            ],
        },
    ],
    "korelasi_regresi": [
        # [RUMUS 6.1] -> stats_engine.py (run_correlation)
        {
            "code_ref": "stats_engine.py · [RUMUS 6.1]",
            "name": "Korelasi Pearson (r), Spearman (ρ), & Kendall (τ_b)",
            "latex": r"\begin{gathered} r = \dfrac{\displaystyle\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\displaystyle\sum (x_i - \bar{x})^2 \displaystyle\sum (y_i - \bar{y})^2}} \\[20pt] \rho = \text{corr}(\text{rank}(X), \text{rank}(Y)), \qquad \tau_b = \dfrac{C - D}{\sqrt{(n_0 - n_1)(n_0 - n_2)}} \end{gathered}",
            "symbols": [
                ("r", "Koefisien korelasi linear Pearson"),
                ("ρ", "Koefisien korelasi peringkat monoton Spearman"),
                ("τ_b", "Kendall's tau-b dengan penyesuaian nilai kembar/ties (n₀ = n(n − 1)/2)"),
                ("C, D", "Jumlah pasangan observasi konkordan dan diskordan"),
            ],
            "reason": "**Pearson (r)** dipilih untuk hubungan linear pada data normal; **Spearman (ρ)** dipakai untuk hubungan monoton yang tahan terhadap pencilan atau data tidak normal; **Kendall (τ_b)** lebih stabil pada sampel kecil atau data dengan banyak nilai kembar (ties).",
            "steps": [
                "Saring baris agar pasangan variabel `(X, Y)` sama-sama terisi lengkap (*pairwise complete*).",
                "Untuk **Pearson (`r`)**, hitung jumlah perkalian deviasi `Σ(xᵢ − x̄)(yᵢ − ȳ)` lalu bagi dengan akar hasil kali `Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²`.",
                "Untuk **Spearman (`ρ`)**, konversi `X` dan `Y` ke peringkat lebih dulu lalu hitung korelasi Pearson atas peringkatnya; untuk **Kendall (`τ_b`)**, hitung rasio selisih pasangan konkordan vs diskordan `(C − D)`.",
                "Tentukan arah hubungan (`+` searah / `−` berlawanan), kekuatan `|r|`, serta `p-value` (`< 0.05` menandakan korelasi bermakna).",
            ],
        },
        # [RUMUS 6.2] -> stats_engine.py (run_multiple_regression)
        {
            "code_ref": "stats_engine.py · [RUMUS 6.2]",
            "name": "Model Regresi Linear Berganda (OLS) & R² / Adjusted R²",
            "latex": r"\begin{gathered} \hat{Y} = \beta_0 + \displaystyle\sum_{j=1}^{p} \beta_j X_j \\[20pt] R^2 = 1 - \dfrac{SS_{\text{res}}}{SS_{\text{tot}}}, \qquad R^2_{\text{adj}} = 1 - \dfrac{(1 - R^2)(n - 1)}{n - p - 1} \end{gathered}",
            "symbols": [
                ("Ŷ", "Nilai prediksi variabel target (Y)"),
                ("β₀, βⱼ", "Intersep model dan koefisien regresi parsial prediktor ke-j"),
                ("p", "Jumlah variabel prediktor (X) di dalam model"),
                ("SS_res, SS_tot", "Jumlah kuadrat residual dan jumlah kuadrat total"),
            ],
            "reason": "Berbeda dengan korelasi bivariat, regresi OLS memodelkan pengaruh **simultan** beberapa variabel sekaligus sehingga efek masing-masing prediktor (βⱼ) dikontrol terhadap prediktor lain. **Adjusted R²** menghukum penambahan prediktor yang tidak informatif agar evaluasi model tidak mengalami *overfitting*.",
            "steps": [
                "Bersihkan data secara listwise pada target `Y` dan `p` prediktor `X₁..Xₚ` hingga tersisa `n` observasi lengkap.",
                "Estimasi koefisien `β₀, β₁, ..., βₚ` dengan **Ordinary Least Squares (OLS)** yang meminimalkan jumlah kuadrat residual `SS_res = Σ(Yᵢ − Ŷᵢ)²`.",
                "Hitung `R² = 1 − (SS_res / SS_tot)` untuk mengetahui proporsi variasi `Y` yang dijelaskan oleh model.",
                "Koreksi dengan jumlah prediktor `p` untuk mendapatkan `Adjusted R² = 1 − (1 − R²)(n − 1) / (n − p − 1)`.",
            ],
        },
        # [RUMUS 6.3] -> stats_engine.py (run_multiple_regression)
        {
            "code_ref": "stats_engine.py · [RUMUS 6.3]",
            "name": "Uji Simultan (F), Standardized Beta (β*), RMSE & VIF",
            "latex": r"\begin{gathered} F = \dfrac{R^2 / p}{(1 - R^2)/(n - p - 1)}, \qquad \beta_j^* = \beta_j \dfrac{s_{X_j}}{s_Y} \\[20pt] \text{RMSE} = \sqrt{\dfrac{1}{n}\displaystyle\sum_{i=1}^{n} e_i^2}, \qquad \text{VIF}_j = \dfrac{1}{1 - R_j^2} \end{gathered}",
            "symbols": [
                ("βⱼ*", "Koefisien terstandar (dihitung ekuivalen lewat regresi OLS pada z-score)"),
                ("eᵢ", "Residual pasien ke-i (Yᵢ − Ŷᵢ)"),
                ("Rⱼ²", "Koefisien determinasi saat Xⱼ diregresikan terhadap prediktor lain"),
            ],
            "reason": "**Uji F** memastikan apakah seluruh prediktor bermakna secara simultan. **Std. Beta (β*)** menyamakan satuan prediktor (mis. tahun vs mg/dL) agar kontribusi relatifnya dapat diperingkat. **RMSE** mengukur rata-rata galat prediksi dalam satuan asli target, sementara **VIF** mendeteksi multikolinearitas (VIF ≥ 5–10 menandakan redundansi tinggi).",
            "steps": [
                "Hitung rasio `F` dari `R²` dan derajat bebas `(p, n − p − 1)` untuk menguji apakah minimal ada satu prediktor yang berpengaruh signifikan (`p < 0.05`).",
                "Ubah koefisien parsial `βⱼ` ke skala terstandar `βⱼ* = βⱼ · (s_Xj / s_Y)` agar dampak antar prediktor dapat dibandingkan.",
                "Hitung `RMSE = √(mean(eᵢ²))` sebagai rata-rata kesalahan prediksi dalam satuan asli `Y`.",
                "Regresikan tiap `Xⱼ` terhadap prediktor lain untuk memperoleh `Rⱼ²`, lalu hitung `VIFⱼ = 1 / (1 − Rⱼ²)` (`< 5–10` aman dari multikolinearitas).",
            ],
        },
    ],
}


def _favicon_raster_path() -> Path | None:
    """Raster untuk page_icon: logo-icon.png, lalu logo.png sebagai fallback."""
    return next(
        (path for path in (FAVICON_ICON, FAVICON_SOURCE) if path.exists()),
        None,
    )


def _page_icon() -> Any:
    """Pakai ikon logo CardioStat bila tersedia, dengan fallback emoji."""
    favicon = _favicon_raster_path()
    if favicon is None:
        return "🫀"
    try:
        with Image.open(favicon) as image:
            return image.copy()
    except Exception:
        return "🫀"


def _favicon_data_uri(path: Path) -> str:
    """Ubah berkas favicon menjadi data URI agar tidak bergantung path statis."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _inject_favicon() -> None:
    """Pasang favicon SVG HD + fallback PNG untuk tab browser dan iOS."""
    links: list[str] = []

    if FAVICON_SVG.exists():
        links.append(
            '<link rel="icon" type="image/svg+xml" sizes="any" '
            f'href="{_favicon_data_uri(FAVICON_SVG)}">'
        )

    raster = _favicon_raster_path()
    if raster is not None:
        raster_uri = _favicon_data_uri(raster)
        raster_mime = mimetypes.guess_type(raster.name)[0] or "image/png"
        links.extend(
            [
                f'<link rel="icon" type="{raster_mime}" sizes="32x32" href="{raster_uri}">',
                f'<link rel="icon" type="{raster_mime}" sizes="192x192" href="{raster_uri}">',
                f'<link rel="apple-touch-icon" sizes="180x180" href="{raster_uri}">',
            ]
        )

    if links:
        links.append('<meta name="theme-color" content="#FFD928">')
        st.markdown("\n".join(links), unsafe_allow_html=True)


st.set_page_config(
    page_title="CardioStat Lab — Analisis Statistika Kardiovaskular",
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

_inject_favicon()

st.markdown(
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap">',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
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

/* Keep the zero-height scroll helper iframe invisible and out of layout flow. */
[data-testid="stElementContainer"]:has(iframe[height="0"]) {
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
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

/* App footer ------------------------------------------------------ */
.app-footer {
    margin-top: 48px;
    border-top: 3px solid var(--ink);
    padding-top: 22px;
    display: grid;
    grid-template-columns: 1.1fr 1.4fr 1fr;
    gap: 24px;
    font-family: var(--font-display);
    font-size: 12px;
    line-height: 1.55;
    color: var(--muted);
}

.app-footer .f-brand {
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: var(--ink);
}

.app-footer .f-label {
    margin-top: 6px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink);
}

.app-footer .f-label:first-child {
    margin-top: 0;
}

.app-footer .f-right {
    text-align: right;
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
[data-testid="stMarkdownContainer"] span:not(.pill):not([data-testid="stIconMaterial"]),
[data-testid="stWidgetLabel"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    font-family: var(--font-body) !important;
}

/* Eliminate Streamlit's 33%-opacity stale dimming flash on clicks/reruns */
[data-testid="stAppViewContainer"] [data-stale="true"],
[data-testid="stMain"] [data-stale="true"],
[data-testid="stElementContainer"][data-stale="true"],
[data-testid="stVerticalBlock"][data-stale="true"] {
    opacity: 1 !important;
    transition: none !important;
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

.full-width-header-wrapper::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: -3px;
    height: 4px;
    background: linear-gradient(90deg, var(--yellow) 0%, var(--orange) 45%, var(--yellow) 90%);
    background-size: 200% 100%;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s ease 0s;
}

body:not(.cs-transitioning):not(:has(#cs-instant-loader)):not(:has(.cs-scroll-mask)):not(:has(.cs-loader-backdrop)):has([data-stale="true"]) .full-width-header-wrapper::after {
    opacity: 1;
    transition: opacity 0.18s ease 0.45s;
    animation: cs-bar-slide 1.1s linear infinite;
}

@keyframes cs-bar-slide {
    from { background-position: 200% 0; }
    to { background-position: 0% 0; }
}

/* Branded CardioStat ECG loading overlay -------------------------- */
[data-testid="stElementContainer"]:has(.cs-loader-backdrop) {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 100000 !important;
    pointer-events: all !important;
}

.cs-loader-backdrop {
    position: fixed;
    inset: 0;
    background-color: rgba(248, 248, 238, 0.84);
    backdrop-filter: blur(2.5px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    animation: cs-overlay-in 0.15s ease-out both;
}

.cs-loader-card {
    background-color: var(--card);
    border: 3px solid var(--ink);
    border-radius: 12px;
    box-shadow: 6px 6px 0 var(--ink);
    padding: 24px 32px;
    min-width: 300px;
    max-width: 90vw;
    text-align: center;
}

.cs-loader-ecg {
    width: 156px;
    margin: 0 auto 14px;
    padding: 8px 16px;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    border-radius: 8px;
    box-shadow: 3px 3px 0 var(--ink);
}

.cs-loader-ecg svg {
    display: block;
    width: 100%;
    height: 36px;
}

.cs-ecg-track {
    fill: none;
    stroke: rgba(17, 17, 17, 0.18);
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
}

.cs-ecg-pulse {
    fill: none;
    stroke: var(--ink);
    stroke-width: 2.8;
    stroke-linecap: round;
    stroke-linejoin: round;
    stroke-dasharray: 56 140;
    animation: cs-ecg-sweep 1.05s linear infinite;
}

.cs-loader-title {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1rem;
    line-height: 1.35;
    color: var(--ink);
    margin: 0 0 12px 0;
}

.cs-loader-bar {
    height: 10px;
    width: 100%;
    background-color: var(--drop-bg);
    border: 2px solid var(--ink);
    border-radius: 999px;
    overflow: hidden;
}

.cs-loader-bar-fill {
    height: 100%;
    width: 48%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--yellow), var(--orange), var(--yellow));
    animation: cs-progress-glide 0.9s ease-in-out infinite;
}

@keyframes cs-overlay-in {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes cs-ecg-sweep {
    from { stroke-dashoffset: 196; }
    to { stroke-dashoffset: 0; }
}

@keyframes cs-progress-glide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(220%); }
}

/* Client-side 0ms instant loader + unified scroll mask --------------- */
.cs-instant-loader {
    position: fixed;
    inset: 0;
    z-index: 100001;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    background-color: rgba(248, 248, 238, 0.90);
    backdrop-filter: blur(2.5px);
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.12s ease-out;
}

.cs-instant-loader.is-opaque {
    background-color: var(--bg);
    backdrop-filter: none;
}

.cs-instant-loader.is-visible {
    opacity: 1;
}

.cs-instant-loader.is-hiding {
    opacity: 0 !important;
    transition: opacity 0.22s ease !important;
}

/* Mask that hides the scroll jump when transitioning views ---------- */
[data-testid="stElementContainer"]:has(.cs-scroll-mask) {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 99998 !important;
    /* Never trap clicks if the reveal script fails to run. */
    pointer-events: none !important;
}

.cs-scroll-mask {
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    background-color: var(--bg);
    opacity: 1;
    /* Safety net: fade out on its own if JS never reveals it. */
    animation: cs-mask-auto-hide 0.25s ease 3.5s forwards;
}

body:has(#cs-instant-loader) .cs-scroll-mask .cs-loader-card {
    visibility: hidden;
}

@keyframes cs-mask-auto-hide {
    to { opacity: 0; }
}

/* Smooth view & card entrance ------------------------------------- */
@keyframes cs-fade-up {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
}

.formula-hero-card,
[class*="st-key-fsheet_"],
[class*="st-key-clinical_box"],
[class*="st-key-labpanel_"] {
    animation: cs-fade-up 0.18s cubic-bezier(0.22, 1, 0.36, 1) both;
}

[class*="st-key-modnav_"] button {
    transition: background-color 0.16s ease, color 0.16s ease, box-shadow 0.14s ease, transform 0.12s ease !important;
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
    display: flex;
    align-items: center;
    gap: 0.6rem;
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

.brand-mark {
    display: block;
    width: 38px;
    height: 38px;
    flex: 0 0 auto;
    object-fit: contain;
    user-select: none;
    -webkit-user-drag: none;
}

.brand-text {
    white-space: nowrap;
}

.stage-indicator {
    display: flex;
    align-items: center;
    gap: 10px;
    background-color: var(--card);
    border: 3px solid var(--ink);
    padding: 6px 8px;
    box-shadow: 5px 5px 0 var(--ink);
    border-radius: 8px;
}

.stage-summary {
    display: flex;
    align-items: baseline;
    gap: 4px;
    flex: 0 0 auto;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    border-radius: 5px;
    padding: 0.42rem 0.6rem;
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 0.68rem;
    line-height: 1;
    letter-spacing: 0.08em;
    color: var(--ink);
    white-space: nowrap;
}

.stage-summary strong {
    font-size: 1rem;
    letter-spacing: 0;
}

.stage-track {
    display: flex;
    align-items: center;
    gap: 3px;
    margin: 0;
    padding: 0;
    list-style: none;
}

.stage-step {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 4px 7px;
    border: 2px solid transparent;
    border-radius: 5px;
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 0.68rem;
    line-height: 1;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
    opacity: 0.55;
    white-space: nowrap;
}

.stage-dot {
    display: grid;
    place-items: center;
    width: 20px;
    height: 20px;
    border: 2px solid #B8B8AC;
    border-radius: 4px;
    font-size: 0.64rem;
    font-weight: 900;
    line-height: 1;
    background-color: transparent;
    color: inherit;
}

.stage-step.is-done {
    opacity: 1;
    color: var(--ink);
}

.stage-step.is-done .stage-dot {
    background-color: var(--yellow);
    border-color: var(--ink);
}

.stage-step.is-active {
    opacity: 1;
    color: var(--ink);
    background-color: var(--yellow);
    border-color: var(--ink);
    box-shadow: 2px 2px 0 var(--ink);
}

.stage-step.is-active .stage-dot {
    background-color: var(--ink);
    border-color: var(--ink);
    color: var(--yellow);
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
    gap: 1rem !important;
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
    gap: 1rem !important;
}

.st-key-upload_card [data-testid="stElementContainer"] {
    margin: 0 !important;
}

.st-key-upload_card [data-testid="stMarkdown"],
.st-key-upload_card [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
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
    margin-top: 2px !important;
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

.st-key-upload_card .st-key-load_dataset_btn button p {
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

.st-key-upload_card .st-key-download_template_btn button {
    width: 100% !important;
    min-height: 48px !important;
    height: 48px !important;
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
    border: 3px solid var(--ink) !important;
    border-radius: 8px !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
    font-family: var(--font-heavy) !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    letter-spacing: -0.01em !important;
    transition: transform 0.06s ease, box-shadow 0.06s ease !important;
}

.st-key-upload_card .st-key-download_template_btn button p {
    font-family: var(--font-heavy) !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    color: var(--ink) !important;
    margin: 0 !important;
}

.st-key-upload_card .st-key-download_template_btn button:hover {
    transform: translate(-2px, -2px) !important;
    box-shadow: 6px 6px 0 var(--ink) !important;
    background-color: var(--bg) !important;
}

.st-key-upload_card .st-key-download_template_btn button:active {
    transform: translate(2px, 2px) !important;
    box-shadow: 1px 1px 0 var(--ink) !important;
}

.st-key-upload_card .st-key-download_template_btn button:focus:not(:active) {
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
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
    align-items: stretch !important;
}

[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[data-testid="stElementContainer"]:has([data-testid="stMetric"]) {
    height: 100% !important;
}

[data-testid="stMetric"] {
    background-color: var(--card) !important;
    border: 3px solid var(--ink) !important;
    padding: 14px 16px !important;
    box-shadow: 4px 4px 0 var(--ink) !important;
    border-radius: 10px !important;
    min-height: 126px !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: flex-start !important;
    box-sizing: border-box !important;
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

/* Dedicated Formula Reference Page (neo-brutalist editorial sheet) */
.formula-hero-card {
    background-color: var(--card);
    border: 3px solid var(--ink);
    border-radius: 12px;
    box-shadow: 6px 6px 0 var(--ink);
    padding: 22px 26px 18px;
    margin: 14px 0 28px 0;
}

.formula-hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
}

.formula-hero-badge {
    display: inline-block;
    background-color: var(--orange);
    color: var(--ink);
    border: 2px solid var(--ink);
    border-radius: 5px;
    box-shadow: 3px 3px 0 var(--ink);
    padding: 0.38rem 0.9rem;
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 0.78rem;
    line-height: 1;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.formula-count-pill {
    display: inline-block;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    box-shadow: 3px 3px 0 var(--ink);
    border-radius: 5px;
    padding: 0.36rem 0.85rem;
    font-family: var(--font-heavy);
    font-weight: 800;
    font-size: 0.78rem;
    line-height: 1;
    letter-spacing: 0.04em;
    color: var(--ink);
}

.formula-page-title {
    font-family: var(--font-display) !important;
    font-weight: 900 !important;
    font-size: 1.85rem !important;
    line-height: 1.18 !important;
    letter-spacing: -0.03em !important;
    color: var(--ink) !important;
    margin: 0 0 8px 0 !important;
}

.formula-page-sub {
    font-family: var(--font-body) !important;
    font-size: 0.95rem !important;
    line-height: 1.62 !important;
    color: var(--muted) !important;
    max-width: 860px;
    margin: 0 !important;
}

.formula-hero-ref {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1.5px solid #DEDCD0;
    font-family: var(--font-body);
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--muted);
}

.formula-hero-ref b {
    color: var(--ink);
}

[class*="st-key-fsheet_"] {
    background-color: #FFFFFF !important;
    border: 3px solid var(--ink) !important;
    border-radius: 12px !important;
    box-shadow: 6px 6px 0 var(--ink) !important;
    overflow: hidden !important;
    padding: 0 !important;
    gap: 0 !important;
    margin-bottom: 28px !important;
}

[class*="st-key-fsheet_"] > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}

[class*="st-key-fsheet_"] [data-testid="stElementContainer"] {
    margin: 0 !important;
}

[class*="st-key-fsheet_"] [data-testid="stMarkdown"],
[class*="st-key-fsheet_"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
    overflow: visible !important;
}

.fsheet-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    background-color: var(--yellow);
    border-bottom: 3px solid var(--ink);
    padding: 12px 20px;
}

.fsheet-head-left {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
}

.fsheet-num {
    background-color: var(--ink);
    color: var(--yellow);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-weight: 800;
    font-size: 0.85rem;
    padding: 4px 10px;
    border-radius: 5px;
    flex: 0 0 auto;
}

.fsheet-title {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1.04rem;
    line-height: 1.25;
    color: var(--ink);
}

.fsheet-code-ref {
    background-color: var(--card);
    border: 2px solid var(--ink);
    border-radius: 5px;
    padding: 3px 10px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
}

[class*="st-key-fsheet_"] [data-testid="stElementContainer"]:has(.katex-display) {
    background-color: #FFFFFF !important;
    border-bottom: 2px solid var(--ink) !important;
    padding: 26px 28px !important;
}

[data-testid="stMarkdownContainer"]:has(.katex-display) {
    overflow: visible !important;
    margin-bottom: 0 !important;
    padding: 4px 0 !important;
}

.katex-display {
    overflow-x: auto !important;
    overflow-y: hidden !important;
    padding: 14px 12px !important;
    margin: 0 !important;
    font-size: 1.18rem !important;
    line-height: 1.8 !important;
}

.katex-display > .katex {
    display: inline-block !important;
    padding: 4px 2px !important;
    overflow: visible !important;
    line-height: 1.8 !important;
}

.katex-display .katex-html {
    overflow: visible !important;
}

.fsheet-body {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr);
}

.fsheet-col-symbols {
    padding: 20px 24px;
    background-color: var(--card);
    border-right: 2px solid var(--ink);
}

.fsheet-col-reason {
    padding: 20px 24px;
    background-color: var(--card);
}

.fsheet-kicker {
    font-family: var(--font-heavy);
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 12px 0;
}

.fsheet-sym-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.fsheet-sym-row {
    display: grid;
    grid-template-columns: 120px minmax(0, 1fr);
    gap: 12px;
    align-items: start;
}

.fsheet-sym-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    box-sizing: border-box;
    background-color: #FFFFFF;
    border: 1.5px solid var(--ink);
    border-radius: 5px;
    padding: 3px 6px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--ink);
    text-align: center;
    word-break: break-word;
}

.fsheet-sym-desc {
    font-family: var(--font-body);
    font-size: 0.89rem;
    line-height: 1.55;
    color: var(--ink);
}

.fsheet-reason-text {
    font-family: var(--font-body);
    font-size: 0.93rem;
    line-height: 1.72;
    color: var(--ink);
    margin: 0;
}

.fsheet-calc {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr);
    border-top: 2px solid var(--ink);
}

.fsheet-calc-steps {
    padding: 20px 24px;
    background-color: #FFFFFF;
    border-right: 2px solid var(--ink);
}

.fsheet-calc-example {
    padding: 20px 24px;
    background-color: #FAF9F0;
}

.fsheet-step-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.fsheet-step-item {
    display: grid;
    grid-template-columns: 26px minmax(0, 1fr);
    gap: 10px;
    align-items: start;
}

.fsheet-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    background-color: var(--yellow);
    border: 1.8px solid var(--ink);
    border-radius: 5px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.76rem;
    font-weight: 800;
    color: var(--ink);
    margin-top: 1px;
}

.fsheet-step-txt {
    font-family: var(--font-body);
    font-size: 0.89rem;
    line-height: 1.58;
    color: var(--ink);
}

.fsheet-step-txt code {
    background-color: var(--drop-bg);
    border: 1px solid #D5D2C3;
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 0.82rem;
    font-weight: 600;
}

.fsheet-example-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 12px;
}

.fsheet-example-head .fsheet-kicker {
    margin: 0;
}

.fsheet-example-tag {
    background-color: var(--yellow);
    border: 1.8px solid var(--ink);
    border-radius: 5px;
    padding: 2px 9px;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--ink);
}

.fsheet-example-box {
    background-color: #FFFFFF;
    border: 2px solid var(--ink);
    border-radius: 8px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.fsheet-ex-line {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.82rem;
    line-height: 1.55;
    color: var(--ink);
    overflow-wrap: anywhere;
}

.fsheet-ex-result {
    margin-top: 6px;
    padding-top: 9px;
    border-top: 1.5px dashed #C7C3B0;
    font-family: var(--font-body);
    font-size: 0.88rem;
    font-weight: 700;
    line-height: 1.5;
    color: var(--ink);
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
[data-testid="stAlert"] [data-testid="stAlertContainer"] span:not([data-testid="stIconMaterial"]) {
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

/* Multiselect box & tags (Streamlit 1.67 [data-tag] + legacy [data-baseweb="tag"]) */
[data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]) {
    border: 2px solid var(--ink) !important;
    border-radius: 6px !important;
    background-color: #FFFFFF !important;
}

[data-testid="stMultiSelect"] [data-tag],
[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background-color: var(--yellow) !important;
    color: var(--ink) !important;
    border: 1.5px solid var(--ink) !important;
    border-radius: 5px !important;
    font-family: var(--font-body) !important;
    font-weight: 700 !important;
}

[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button,
[data-testid="stMultiSelect"] [data-tag] svg,
[data-testid="stMultiSelect"] [data-baseweb="tag"] span,
[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {
    color: var(--ink) !important;
    font-family: var(--font-body) !important;
    font-weight: 700 !important;
}

/* Plotly figures -------------------------------------------------- */
.js-plotly-plot {
    background: transparent;
    max-width: 100%;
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
    padding: 16px 22px 24px !important;
    gap: 0.4rem !important;
}

.st-key-dash_filter_box [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

.st-key-dash_filter_box [data-testid="stSlider"] {
    padding: 0 10px 10px 10px !important;
}

.st-key-dash_filter_box [data-testid="stSliderTickBar"] {
    padding-top: 4px !important;
    padding-bottom: 2px !important;
    line-height: 1.25 !important;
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

[class*="st-key-dashpanel_"],
[class*="st-key-labpanel_"] {
    border: 3px solid var(--ink) !important;
    border-radius: 10px !important;
    box-shadow: 5px 5px 0 var(--ink) !important;
    overflow: hidden !important;
    background-color: #FFFFFF !important;
    padding: 0 !important;
    gap: 0 !important;
    margin-bottom: 18px !important;
}

[class*="st-key-dashpanel_"] > [data-testid="stVerticalBlock"],
[class*="st-key-labpanel_"] > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}

[class*="st-key-dashpanel_"] [data-testid="stElementContainer"],
[class*="st-key-labpanel_"] [data-testid="stElementContainer"] {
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

[class*="st-key-dashpanel_"] [data-testid="stMarkdown"],
[class*="st-key-dashpanel_"] [data-testid="stMarkdownContainer"],
[class*="st-key-labpanel_"] [data-testid="stMarkdown"],
[class*="st-key-labpanel_"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

[class*="st-key-dashpanel_"] [data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]),
[class*="st-key-labpanel_"] [data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"]) {
    padding: 10px 12px 12px !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}

[class*="st-key-dashpanel_"] [data-testid="stPlotlyChart"],
[class*="st-key-labpanel_"] [data-testid="stPlotlyChart"] {
    padding: 0 !important;
    margin: 0 !important;
    overflow: hidden !important;
    max-width: 100% !important;
}

[class*="st-key-dashpanel_"] .js-plotly-plot,
[class*="st-key-dashpanel_"] .js-plotly-plot .plot-container,
[class*="st-key-dashpanel_"] .js-plotly-plot .svg-container,
[class*="st-key-labpanel_"] .js-plotly-plot,
[class*="st-key-labpanel_"] .js-plotly-plot .plot-container,
[class*="st-key-labpanel_"] .js-plotly-plot .svg-container {
    max-width: 100% !important;
    overflow: hidden !important;
}

[class*="st-key-dashpanel_"] [data-testid="stAlert"],
[class*="st-key-labpanel_"] [data-testid="stAlert"] {
    margin: 12px !important;
}

/* Plotly figures di dalam panel tidak perlu bingkai ganda */
[class*="st-key-dashpanel_"] .js-plotly-plot,
[class*="st-key-labpanel_"] .js-plotly-plot {
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
    background: transparent !important;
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

    .full-width-header-wrapper::after,
    .cs-instant-loader,
    .cs-scroll-mask,
    .cs-loader-backdrop,
    .cs-ecg-pulse,
    .cs-loader-bar-fill,
    .formula-hero-card,
    [class*="st-key-fsheet_"],
    [class*="st-key-clinical_box"],
    [class*="st-key-labpanel_"] {
        animation: none !important;
        transition: none !important;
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

/* =================================================================
   LAB RESULT — compact report layout (Profil & Risiko)
   ================================================================= */
/* Container pembungkus hasil Modul 1: rapatkan gap antar elemen. */
[class*="st-key-profil_results"] {
    margin-top: 0.15rem !important;
}

[class*="st-key-profil_results"] > [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

[class*="st-key-profil_results"] [data-testid="stElementContainer"] {
    margin: 0 !important;
}

[class*="st-key-profil_results"] [data-testid="stMarkdown"],
[class*="st-key-profil_results"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

/* Grid 2 kolom: tinggi kolom mengikuti kolom tertinggi. */
.profil-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    align-items: stretch;
    gap: 16px;
    margin: 0 0 6px 0;
}

.profil-col {
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
    height: 100%;
}

/* Kartu neo-brutalist yang seragam dengan panel dashboard. */
.lab-card {
    display: flex;
    flex-direction: column;
    min-width: 0;
    background-color: #FFFFFF;
    border: 3px solid var(--ink);
    border-radius: 10px;
    box-shadow: 5px 5px 0 var(--ink);
    overflow: hidden;
}

.profil-col > .lab-card:last-child {
    flex: 1 1 auto;
}

.lab-card-head {
    display: flex;
    align-items: center;
    gap: 8px;
    background-color: var(--yellow);
    border-bottom: 3px solid var(--ink);
    padding: 7px 12px;
    margin: 0;
}

.lab-card-title {
    font-family: var(--font-heavy);
    font-weight: 900;
    font-size: 0.9rem;
    letter-spacing: -0.01em;
    line-height: 1.2;
    color: var(--ink);
}

.lab-card-body {
    flex: 1 1 auto;
    min-width: 0;
}

/* Wrapper responsif: kolom kanan (Frekuensi Kumulatif) tidak terpotong. */
.lab-table-wrap {
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    overflow-y: hidden;
    -webkit-overflow-scrolling: touch;
}

.lab-table {
    width: 100%;
    border-collapse: collapse;
    background-color: #FFFFFF;
    font-family: var(--font-body);
    font-size: 0.81rem;
    line-height: 1.25;
    color: var(--ink);
}

.lab-table--wide {
    min-width: 480px;
}

.lab-table--stats {
    min-width: 340px;
}

.lab-table thead th {
    padding: 6px 9px;
    background-color: var(--drop-bg);
    border-bottom: 2px solid var(--ink);
    font-family: var(--font-body);
    font-weight: 800;
    font-size: 0.68rem;
    letter-spacing: 0.045em;
    line-height: 1.2;
    text-transform: uppercase;
    white-space: nowrap;
    color: var(--ink);
}

.lab-table tbody td {
    padding: 4px 9px;
    border-bottom: 1px solid #E3E1D2;
    vertical-align: middle;
}

.lab-table tbody tr:nth-child(even) {
    background-color: #FCFBF2;
}

.lab-table tbody tr:last-child td {
    border-bottom: 0;
}

.lab-table .lbl {
    text-align: left;
    white-space: nowrap;
}

.lab-table .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Kartu ringkasan / insight di bawah tabel statistik. */
.lab-insight-body {
    padding: 9px 12px 11px;
    background-color: var(--card);
}

.lab-insight-list {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.lab-insight-item {
    display: grid;
    grid-template-columns: 9px minmax(0, 1fr);
    gap: 8px;
    align-items: start;
    font-size: 0.8rem;
    line-height: 1.42;
    color: var(--ink);
}

.lab-insight-dot {
    width: 9px;
    height: 9px;
    margin-top: 4px;
    background-color: var(--yellow);
    border: 2px solid var(--ink);
    box-sizing: border-box;
}

.lab-insight-item strong {
    font-weight: 800;
}

.lab-insight-em {
    font-weight: 800;
    white-space: nowrap;
}

/* Area grafik: rapat ke tabel di atas, tanpa jarak kosong besar. */
[class*="st-key-profil_charts"] {
    margin-top: 0 !important;
}

[class*="st-key-profil_charts"] > [data-testid="stVerticalBlock"] {
    gap: 10px !important;
}

[class*="st-key-profil_charts"] [data-testid="stElementContainer"] {
    margin: 0 !important;
}

[class*="st-key-profil_charts"] [data-testid="stHorizontalBlock"] {
    gap: 14px !important;
    align-items: stretch;
}

[class*="st-key-profil_charts"] [data-testid="stColumn"] {
    min-width: 0;
}

[class*="st-key-profil_charts"] [class*="st-key-labpanel_"] {
    margin-bottom: 0 !important;
}

/* Responsive ------------------------------------------------------ */
@media (max-width: 980px) {
    .profil-grid {
        grid-template-columns: minmax(0, 1fr);
        gap: 14px;
    }
}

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

    .brand-mark {
        width: 32px;
        height: 32px;
    }

    .stage-indicator {
        gap: 8px;
        padding: 5px 7px;
        box-shadow: 4px 4px 0 var(--ink);
    }

    .stage-summary {
        font-size: 0.62rem;
        padding: 0.36rem 0.5rem;
    }

    .stage-step {
        padding: 3px 5px;
    }

    .stage-name {
        display: none;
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
        padding: 14px 16px 22px !important;
    }

    .section-banner {
        font-size: 0.95rem;
        padding: 0.45rem 0.85rem;
    }
}

@media (max-width: 820px) {
    .formula-hero-card {
        padding: 18px 18px 16px;
    }

    .fsheet-body,
    .fsheet-calc {
        grid-template-columns: 1fr;
    }

    .fsheet-col-symbols,
    .fsheet-calc-steps {
        border-right: 0;
        border-bottom: 2px solid var(--ink);
    }

    .fsheet-sym-row {
        grid-template-columns: 104px minmax(0, 1fr);
    }

    .formula-page-title {
        font-size: 1.5rem !important;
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

    .brand-mark {
        width: 26px;
        height: 26px;
    }

    .stage-indicator {
        gap: 3px;
        padding: 4px;
        border-width: 2px;
        box-shadow: 3px 3px 0 var(--ink);
    }

    .stage-summary {
        display: none;
    }

    .stage-track {
        gap: 1px;
    }

    .stage-step {
        padding: 3px;
        border-width: 2px;
    }

    .stage-step.is-active {
        box-shadow: 1px 1px 0 var(--ink);
    }

    .stage-dot {
        width: 18px;
        height: 18px;
        font-size: 0.6rem;
    }

    [data-testid="stMainBlockContainer"] {
        padding: 96px 16px 100px !important;
    }

    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        padding-top: 0 !important;
    }

    .app-footer {
        grid-template-columns: 1fr;
        gap: 16px;
    }

    .app-footer .f-right {
        text-align: left;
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

    .st-key-upload_card .st-key-load_dataset_btn button p {
        font-size: 0.95rem !important;
        white-space: nowrap !important;
    }

    .st-key-upload_card .st-key-download_template_btn button {
        height: 46px !important;
        min-height: 46px !important;
        font-size: 0.9rem !important;
        white-space: nowrap !important;
    }

    .st-key-upload_card .st-key-download_template_btn button p {
        font-size: 0.9rem !important;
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

/* Very small screens: keep the compact "TAHAP n / 5" badge and drop the
   five-step track so the header never overflows the viewport. */
@media (max-width: 480px) {
    .stage-track {
        display: none;
    }

    .stage-summary {
        display: flex;
        font-size: 0.6rem;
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
        "formula_view_module": None,
        "default_tab": MAIN_TAB_DASHBOARD,
        "tabs_version": 0,
        "scroll_target": None,
        "scroll_nonce": 0,
        "transition_label": None,
        "loader_done_nonce": 0,
        "loader_dismissed_nonce": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


TOTAL_STAGES = 5

# Label ringkas untuk indikator tahapan di header. Urutan mengikuti
# _current_stage(): unggah → pratinjau → pilih uji → konfigurasi → hasil.
STAGE_STEPS: tuple[tuple[str, str], ...] = (
    ("Unggah", "Unggah dataset pasien"),
    ("Pratinjau", "Pratinjau tabel dataset"),
    ("Pilih Uji", "Pilih jenis analisis statistik"),
    ("Konfigurasi", "Konfigurasi variabel analisis"),
    ("Hasil", "Hasil uji, visualisasi & penjelasan klinis"),
)


def _current_stage() -> int:
    """Tentukan tahap aktif dari state alur kerja.

    1 = unggah dataset
    2 = pratinjau dataset
    3 = pilih jenis analisis
    4 = konfigurasi variabel
    5 = hasil uji, visualisasi & penjelasan klinis
    """
    if st.session_state.get("df") is None:
        return 1
    # Tab Dashboard = tahap pratinjau (2). Tahap analisis (3–5) baru aktif
    # ketika pengguna membuka tab Laboratorium Uji Statistik. Tab aktif dibaca
    # dari state widget tabs (key berversi) dan fallback ke tab default.
    tabs_key = f"main_tabs_{st.session_state.get('tabs_version', 0)}"
    active_tab = st.session_state.get(
        tabs_key, st.session_state.get("default_tab", MAIN_TAB_DASHBOARD)
    )
    if active_tab != MAIN_TAB_LAB:
        return 2
    if not st.session_state.get("active_module"):
        return 3
    if (
        st.session_state.get("analysis_result") is not None
        and st.session_state.get("analysis_module_ran") == st.session_state.get("active_module")
    ):
        return 5
    return 4


def render_header(target: Any | None = None) -> None:
    """Render header tetap; ``target`` dipakai untuk refresh badge di akhir run."""
    stage = max(1, min(_current_stage(), TOTAL_STAGES))
    active_label = STAGE_STEPS[stage - 1][1]
    renderer = target if target is not None else st
    brand_mark = (
        f'<img class="brand-mark" src="{_favicon_data_uri(FAVICON_SVG)}" '
        'width="38" height="38" '
        'style="max-width:38px;max-height:38px;object-fit:contain;" '
        'alt="Logo CardioStat">'
        if FAVICON_SVG.exists()
        else ""
    )

    steps_html = []
    for number, (short_label, long_label) in enumerate(STAGE_STEPS, start=1):
        if number < stage:
            state_class = " is-done"
        elif number == stage:
            state_class = " is-active"
        else:
            state_class = ""
        current = ' aria-current="step"' if number == stage else ""
        steps_html.append(
            f'<li class="stage-step{state_class}"{current} title="{number}. {html.escape(long_label)}">'
            f'<span class="stage-dot">{number}</span>'
            f'<span class="stage-name">{html.escape(short_label)}</span>'
            "</li>"
        )

    renderer.markdown(
        f"""
        <div class="full-width-header-wrapper">
            <div class="main-header-container">
                <div class="brand-logo">
                    {brand_mark}
                    <span class="brand-text">CARDIOSTAT</span>
                </div>
                <div class="stage-indicator" role="group" aria-label="Tahap {stage} dari {TOTAL_STAGES}: {html.escape(active_label)}">
                    <span class="stage-summary" aria-hidden="true">TAHAP <strong>{stage}</strong> / {TOTAL_STAGES}</span>
                    <ol class="stage-track">
                        {''.join(steps_html)}
                    </ol>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Footer global: identitas, kredit tim, dan meta aplikasi."""
    year = datetime.now().year
    st.markdown(
        re.sub(
            r"\n\s*",
            "",
            f"""
        <div class="app-footer">
            <div>
                <div class="f-brand">CARDIOSTAT LAB</div>
                <div>Sistem Analisis Empiris Faktor Risiko Serangan Jantung</div>
                <div>Universitas Pendidikan Indonesia · Software Engineering</div>
            </div>
            <div>
                <div class="f-label">Dosen Pembimbing</div>
                <div>Dr. Muh. Asriadi AM, S.Pd., M.Pd.</div>
                <div class="f-label">Developer</div>
                <div>Adzril Ilham Ramadhan · Muhammad Ihsan Ansori · Moch. Yussar Rizky</div>
            </div>
            <div class="f-right">
                <div>© {year} CardioStat Lab</div>
                <div>Statistika terapan · bukan machine learning</div>
                <div>Data: Kaggle — Heart Attack Prediction Dataset</div>
            </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )


def _dismiss_upload_error() -> None:
    st.session_state.upload_error = None


def _load_default_dataset() -> None:
    """Callback single-rerun untuk tombol Muat Dataset Pasien Jantung."""
    if not DEFAULT_DATASET_PATH.exists():
        st.session_state.upload_error = f"Dataset bawaan tidak ditemukan di: `{DEFAULT_DATASET_PATH}`"
        st.session_state.loader_done_nonce += 1
        return
    try:
        df, bp_parsed = load_dataset(DEFAULT_DATASET_PATH)
        st.session_state.df = df
        st.session_state.dataset_name = "default:heart_attack_prediction_dataset.csv"
        st.session_state.bp_parsed = bp_parsed
        st.session_state.active_module = None
        st.session_state.analysis_result = None
        st.session_state.analysis_module_ran = None
        st.session_state.table_page = 1
        st.session_state.default_tab = MAIN_TAB_DASHBOARD
        st.session_state.upload_error = None
        st.session_state.scroll_target = "dashboard_top"
        st.session_state.scroll_nonce += 1
        st.session_state.transition_label = "Memuat dataset pasien jantung..."
    except Exception as exc:
        st.session_state.upload_error = f"Gagal memuat dataset bawaan: {exc}"
        st.session_state.loader_done_nonce += 1


@st.cache_data(show_spinner=False)
def _load_template_bytes(path: str) -> bytes:
    return Path(path).read_bytes()


def render_stage_1_upload() -> None:
    st.markdown('<div class="bg-deco-circle" aria-hidden="true"></div>', unsafe_allow_html=True)

    # Surface any upload error from the previous run (the uploader widget
    # itself is visually hidden, so errors must be shown outside it).
    if st.session_state.upload_error:
        err_col, dismiss_col = st.columns([6, 1], vertical_alignment="center")
        with err_col:
            st.error(st.session_state.upload_error)
        with dismiss_col:
            st.button(
                "Tutup",
                key="dismiss_upload_error",
                use_container_width=True,
                on_click=_dismiss_upload_error,
            )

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
                            <svg width="62" height="62" viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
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

                st.button(
                    "Muat Dataset Pasien Jantung →",
                    type="primary",
                    width="stretch",
                    key="load_dataset_btn",
                    on_click=_load_default_dataset,
                )

                if TEMPLATE_DATASET_PATH.is_file():
                    st.download_button(
                        label="Unduh Template Dataset (.xlsx)",
                        data=_load_template_bytes(str(TEMPLATE_DATASET_PATH)),
                        file_name="template_dataset_cardiostat.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="secondary",
                        icon=":material/download:",
                        on_click="ignore",
                        width="stretch",
                        key="download_template_btn",
                    )

    # Handling logic for uploaded file (drag/drop or file picker)
    if uploaded_file is not None:
        if st.session_state.dataset_name != f"upload:{uploaded_file.name}:{uploaded_file.size}":
            try:
                with _cardio_loader("Membaca & memproses dataset pasien...", min_seconds=0.35):
                    df, bp_parsed = load_dataset(uploaded_file, filename=uploaded_file.name)
                st.session_state.df = df
                st.session_state.dataset_name = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                st.session_state.bp_parsed = bp_parsed
                st.session_state.active_module = None
                st.session_state.analysis_result = None
                st.session_state.table_page = 1
                st.session_state.default_tab = MAIN_TAB_DASHBOARD
                st.session_state.upload_error = None
                st.session_state.scroll_target = "dashboard_top"
                st.session_state.scroll_nonce += 1
                st.session_state.transition_label = "Membuka ringkasan dataset..."
                st.rerun()
            except Exception as exc:
                # The uploader widget is visually hidden, so reset it to
                # avoid leaving an invisible "selected file" behind.
                st.session_state.upload_error = f"Gagal membaca file: {exc}"
                st.session_state.uploader_version += 1
                st.rerun()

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
                <img src="{photo}" loading="lazy" alt="Foto {name}">
                <figcaption class="team-lightbox-caption">{name} · {role}</figcaption>
            </figure>
            <label class="team-lightbox-close" for="{toggle_id}" aria-label="Tutup foto">✕</label>
        </div>
        """
            )
            photo_html = (
                f'<label class="team-photo" for="{toggle_id}" title="Klik untuk memperbesar">'
                f'<img src="{thumb or photo}" width="72" height="72" alt="Foto {name}">'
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


def _select_module(mod_key: str) -> None:
    """Callback single-rerun saat berpindah modul analisis di Tahap 3."""
    if st.session_state.active_module == mod_key:
        return
    st.session_state.active_module = mod_key
    st.session_state.analysis_result = None
    st.session_state.analysis_module_ran = None


def render_stage_3_navbar() -> None:
    st.divider()
    st.markdown('<span class="hero-badge">Tahap 3 — Bilah Pilihan Analisis Horizontal</span>', unsafe_allow_html=True)
    cols = st.columns(len(ANALYSIS_MODULES))
    for idx, (mod_key, mod_label) in enumerate(ANALYSIS_MODULES):
        is_active = st.session_state.active_module == mod_key
        with cols[idx]:
            with st.container(key=f"modnav_{mod_key}"):
                st.button(
                    mod_label,
                    key=f"nav_{mod_key}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                    on_click=_select_module,
                    args=(mod_key,),
                )


def _format_formula_html(text: str) -> str:
    """Convert inline markdown bold/italic/code markers safely into HTML for formula cards."""
    codes: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(codes)
        codes.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    stashed = re.sub(r"`([^`]+)`", _stash_code, text)
    esc = html.escape(stashed)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc)
    esc = re.sub(r"\*(.+?)\*", r"<i>\1</i>", esc)
    for idx, code_html in enumerate(codes):
        esc = esc.replace(f"\x00CODE{idx}\x00", code_html)
    return esc


def _clean_narrative_for_excel(text: str) -> str:
    """Strip Markdown/LaTeX markup from narrative text for clean Excel export."""
    cleaned = text.replace("$\\eta^2$", "η²").replace("$\\varepsilon^2$", "ε²").replace("$\\chi^2$", "χ²")
    cleaned = cleaned.replace("**", "").replace("*", "")
    return cleaned


def _active_dataset_label() -> str:
    """Return clean display name of the currently loaded dataset."""
    name = st.session_state.get("dataset_name") or "Dataset pasien"
    if name.startswith("upload:"):
        return name.split(":", 2)[1]
    if name.startswith("default:"):
        return name.split(":", 1)[1]
    return str(name)


def _loader_card_html(message: str) -> str:
    """Return shared CardioStat ECG loading card HTML markup."""
    safe_msg = html.escape(message)
    return (
        '<div class="cs-loader-card">'
        '<div class="cs-loader-ecg" aria-hidden="true">'
        '<svg width="124" height="36" viewBox="0 0 124 36">'
        '<polyline class="cs-ecg-track" points="2,20 26,20 34,20 40,8 47,30 55,4 63,26 69,20 96,20 103,14 110,20 122,20"></polyline>'
        '<polyline class="cs-ecg-pulse" points="2,20 26,20 34,20 40,8 47,30 55,4 63,26 69,20 96,20 103,14 110,20 122,20"></polyline>'
        "</svg>"
        "</div>"
        f'<div class="cs-loader-title">{safe_msg}</div>'
        '<div class="cs-loader-bar"><div class="cs-loader-bar-fill"></div></div>'
        "</div>"
    )


@contextmanager
def _cardio_loader(message: str, min_seconds: float = 0.30):
    """Show a temporary CardioStat-themed ECG loading overlay during file uploads."""
    slot = st.empty()
    slot.markdown(
        f'<div class="cs-loader-backdrop" role="status" aria-live="polite">{_loader_card_html(message)}</div>',
        unsafe_allow_html=True,
    )
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        slot.empty()
        raise
    else:
        remaining = min_seconds - (time.perf_counter() - started)
        if remaining > 0:
            time.sleep(remaining)
        slot.empty()


def _render_scroll_mask(target: Any | None = None, message: str = "Memuat halaman...") -> None:
    """Render a full-screen mask + CardioStat ECG card inside a fixed slot."""
    renderer = target if target is not None else st
    renderer.markdown(
        f'<div class="cs-scroll-mask" role="status" aria-live="polite">{_loader_card_html(message)}</div>',
        unsafe_allow_html=True,
    )


def _install_transition_bridge(target: Any | None = None, view_mode: str = "main") -> None:
    """Install 0ms client-side loader overlay & scroll saver on parent document clicks."""
    bridge_nonce = f"{view_mode}_{st.session_state.get('tabs_version', 0)}_{st.session_state.get('scroll_nonce', 0)}"
    html_code = f"""
        <script>
        /* bridge-nonce: {bridge_nonce} */
        (function() {{
            var p = window.parent;
            if (!p || !p.document) return;
            var doc = p.document;

            var now = function() {{
                return p.performance ? p.performance.now() : Date.now();
            }};

            var findActiveScroller = function() {{
                var candidates = [
                    doc.querySelector('section[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.scrollingElement,
                    doc.documentElement,
                    doc.body,
                ].filter(Boolean);
                return candidates.find(function(el) {{
                    return el.scrollHeight > el.clientHeight + 5;
                }}) || candidates[0] || null;
            }};

            var saveScrollOffset = function() {{
                var sc = findActiveScroller();
                if (!sc) return;
                try {{
                    p.sessionStorage.setItem('cs_return_scroll', String(Math.round(sc.scrollTop)));
                    p.__csScrollSavedAt = now();
                }} catch (err) {{}}
            }};

            p.__csHideLoader = function() {{
                if (p.__csLoaderFailsafe) {{
                    clearTimeout(p.__csLoaderFailsafe);
                    p.__csLoaderFailsafe = null;
                }}
                p.__csLoaderActive = false;
                if (doc.body) {{
                    doc.body.classList.remove('cs-transitioning');
                }}
                var el = doc.getElementById('cs-instant-loader');
                if (!el) return;
                el.classList.remove('is-visible');
                el.classList.add('is-hiding');
                setTimeout(function() {{
                    if (el.parentNode) el.parentNode.removeChild(el);
                }}, 240);
            }};

            p.__csShowLoader = function(message, opaque) {{
                if (!doc.body) return;
                if (p.__csLoaderFailsafe) {{
                    clearTimeout(p.__csLoaderFailsafe);
                    p.__csLoaderFailsafe = null;
                }}
                var oldEl = doc.getElementById('cs-instant-loader');
                if (oldEl && oldEl.parentNode) {{
                    oldEl.parentNode.removeChild(oldEl);
                }}

                var overlay = doc.createElement('div');
                overlay.id = 'cs-instant-loader';
                overlay.className = 'cs-instant-loader' + (opaque ? ' is-opaque' : '');
                overlay.setAttribute('role', 'status');
                overlay.setAttribute('aria-live', 'polite');
                overlay.innerHTML =
                    '<div class="cs-loader-card">' +
                    '  <div class="cs-loader-ecg" aria-hidden="true">' +
                    '    <svg width="124" height="36" viewBox="0 0 124 36">' +
                    '      <polyline class="cs-ecg-track" points="2,20 26,20 34,20 40,8 47,30 55,4 63,26 69,20 96,20 103,14 110,20 122,20"></polyline>' +
                    '      <polyline class="cs-ecg-pulse" points="2,20 26,20 34,20 40,8 47,30 55,4 63,26 69,20 96,20 103,14 110,20 122,20"></polyline>' +
                    '    </svg>' +
                    '  </div>' +
                    '  <div class="cs-loader-title"></div>' +
                    '  <div class="cs-loader-bar"><div class="cs-loader-bar-fill"></div></div>' +
                    '</div>';
                var titleNode = overlay.querySelector('.cs-loader-title');
                if (titleNode) {{
                    titleNode.textContent = message || 'Memuat...';
                }}

                doc.body.classList.add('cs-transitioning');
                doc.body.appendChild(overlay);
                void overlay.offsetWidth;
                overlay.classList.add('is-visible');

                p.__csLoaderActive = true;
                p.__csLoaderShownAt = now();
                p.__csLoaderFailsafe = setTimeout(function() {{
                    if (typeof p.__csHideLoader === 'function') p.__csHideLoader();
                }}, 5500);
            }};

            if (p.__csPointerHandler) {{
                try {{
                    doc.removeEventListener('pointerdown', p.__csPointerHandler, true);
                }} catch (err) {{}}
            }}
            if (p.__csClickHandler) {{
                try {{
                    doc.removeEventListener('click', p.__csClickHandler, false);
                }} catch (err) {{}}
            }}

            var pointerHandler = function(e) {{
                var btn = e.target && e.target.closest ? e.target.closest('button') : null;
                if (!btn || btn.disabled || btn.getAttribute('aria-disabled') === 'true') return;
                var label = btn.innerText || btn.textContent || '';
                if (label.indexOf('Lihat Detail Rumus') !== -1) {{
                    saveScrollOffset();
                }}
            }};

            var clickHandler = function(e) {{
                var btn = e.target && e.target.closest ? e.target.closest('button') : null;
                if (!btn || btn.disabled || btn.getAttribute('aria-disabled') === 'true') return;
                var label = btn.innerText || btn.textContent || '';
                if (label.indexOf('Lihat Detail Rumus') !== -1) {{
                    if (!p.__csScrollSavedAt || (now() - p.__csScrollSavedAt) > 500) {{
                        saveScrollOffset();
                    }}
                    p.__csShowLoader('Membuka referensi rumus...', true);
                }} else if (label.indexOf('Kembali ke Halaman Sebelumnya') !== -1) {{
                    p.__csShowLoader('Kembali ke halaman sebelumnya...', true);
                }} else if (label.indexOf('Jalankan Analisis') !== -1) {{
                    p.__csShowLoader('Menjalankan analisis statistik...', false);
                }} else if (label.indexOf('Muat Dataset Pasien Jantung') !== -1) {{
                    p.__csShowLoader('Memuat dataset pasien jantung...', true);
                }} else if (label.indexOf('Ganti Dataset') !== -1) {{
                    p.__csShowLoader('Kembali ke halaman unggah...', true);
                }}
            }};

            p.__csPointerHandler = pointerHandler;
            p.__csClickHandler = clickHandler;
            doc.addEventListener('pointerdown', pointerHandler, true);
            doc.addEventListener('click', clickHandler, false);
        }})();
        </script>
        """
    if target is not None:
        with target:
            components.html(html_code, height=0)
    else:
        components.html(html_code, height=0)


def _dismiss_instant_loader(container: Any | None = None) -> None:
    """Dismiss the client-side loader overlay smoothly after rerun paints Stage 5/errors."""
    nonce = int(st.session_state.get("loader_done_nonce", 0))
    html_code = f"""
        <script>
        /* dismiss-nonce: {nonce} */
        (function() {{
            var p = window.parent;
            if (!p || !p.document) return;
            var doc = p.document;
            var now = function() {{
                return p.performance ? p.performance.now() : Date.now();
            }};
            var shownAt = (p.__csLoaderActive && typeof p.__csLoaderShownAt === 'number')
                ? p.__csLoaderShownAt
                : now();
            var minDelay = p.__csLoaderActive ? Math.max(0, 340 - (now() - shownAt)) : 0;

            var finish = function() {{
                var finishPaint = function() {{
                    if (typeof p.__csHideLoader === 'function') p.__csHideLoader();
                    var mask = doc.querySelector('.cs-scroll-mask');
                    if (mask) {{
                        mask.style.animation = 'none';
                        mask.style.transition = 'opacity 0.22s ease';
                        mask.style.opacity = '0';
                        mask.style.pointerEvents = 'none';
                        setTimeout(function() {{
                            mask.style.visibility = 'hidden';
                        }}, 240);
                    }}
                }};
                if (p.requestAnimationFrame) {{
                    p.requestAnimationFrame(function() {{
                        p.requestAnimationFrame(finishPaint);
                    }});
                }} else {{
                    setTimeout(finishPaint, 32);
                }}
            }};

            if (minDelay > 0) {{
                setTimeout(finish, minDelay);
            }} else {{
                finish();
            }}
        }})();
        </script>
        """
    if container is not None:
        with container:
            components.html(html_code, height=0)
    else:
        components.html(html_code, height=0)


def _trigger_scroll(target: str, container: Any | None = None) -> None:
    """Scroll the parent Streamlit viewport to the top or saved Stage 4 offset, then reveal."""
    nonce = int(st.session_state.get("scroll_nonce", 0))
    html_code = f"""
        <script>
        /* nonce: {nonce} */
        (function() {{
            const target = "{target}";
            const parentWin = window.parent;
            if (!parentWin || !parentWin.document) return;
            const doc = parentWin.document;

            const getScrollers = () => {{
                const candidates = [
                    doc.querySelector('section[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.scrollingElement,
                    doc.documentElement,
                    doc.body,
                ].filter(Boolean);
                return [...new Set(candidates)];
            }};

            const mask = doc.querySelector('.cs-scroll-mask');
            const reveal = () => {{
                if (typeof parentWin.__csHideLoader === 'function') {{
                    parentWin.__csHideLoader();
                }}
                if (!mask) return;
                mask.style.animation = 'none';
                mask.style.transition = 'opacity 0.22s ease';
                mask.style.opacity = '0';
                mask.style.pointerEvents = 'none';
                setTimeout(() => {{
                    mask.style.visibility = 'hidden';
                }}, 240);
            }};

            const timers = [];
            let cancelled = false;
            const cancel = () => {{
                if (cancelled) return;
                cancelled = true;
                while (timers.length) clearTimeout(timers.pop());
                parentWin.removeEventListener("wheel", cancel, true);
                parentWin.removeEventListener("touchstart", cancel, true);
                parentWin.removeEventListener("keydown", cancel, true);
                reveal();
            }};

            const getActiveScroller = () => {{
                const scrollers = getScrollers();
                return scrollers.find((el) => el.scrollHeight > el.clientHeight + 5) || scrollers[0] || null;
            }};

            let savedTop = NaN;
            if (target === "stage4_anchor") {{
                try {{
                    const raw = parentWin.sessionStorage.getItem("cs_return_scroll");
                    if (raw !== null) {{
                        savedTop = parseFloat(raw);
                        parentWin.sessionStorage.removeItem("cs_return_scroll");
                    }}
                }} catch (err) {{
                    savedTop = NaN;
                }}
            }}

            const desiredTop = () => {{
                if (target === "stage4_anchor") {{
                    if (!isNaN(savedTop)) return savedTop;
                    const anchor = doc.getElementById("stage4-formula-anchor")
                        || doc.getElementById("stage4-config-anchor");
                    if (!anchor || anchor.offsetParent === null) return NaN;
                    const sc = getActiveScroller();
                    if (!sc) return NaN;
                    const rect = anchor.getBoundingClientRect();
                    return Math.max(0, sc.scrollTop + rect.top - 112);
                }}
                return 0;
            }};

            const now = () => (parentWin.performance ? parentWin.performance.now() : Date.now());
            const startedAt = now();
            const shownAt = (parentWin.__csLoaderActive && typeof parentWin.__csLoaderShownAt === 'number')
                ? parentWin.__csLoaderShownAt
                : startedAt;
            const minBeatMs = (target === "stage4_anchor") ? 400 : 360;
            const minStable = (target === "stage4_anchor") ? 5 : 4;

            const applyScroll = () => {{
                if (cancelled) return false;
                if (target !== "stage4_anchor") {{
                    getScrollers().forEach((el) => {{ el.scrollTop = 0; }});
                    parentWin.scrollTo(0, 0);
                    return true;
                }}
                const top = desiredTop();
                if (isNaN(top)) return false;
                const sc = getActiveScroller();
                if (sc) {{
                    const maxScroll = Math.max(0, sc.scrollHeight - sc.clientHeight);
                    const clampedTop = Math.min(top, maxScroll);
                    const targetNow = (now() - startedAt > 500) ? clampedTop : top;
                    if (Math.abs(sc.scrollTop - targetNow) > 1) sc.scrollTop = targetNow;
                    return Math.abs(sc.scrollTop - targetNow) < 2;
                }}
                parentWin.scrollTo(0, top);
                return true;
            }};

            const raf = (fn) => {{
                if (parentWin.requestAnimationFrame) {{
                    parentWin.requestAnimationFrame(fn);
                }} else {{
                    timers.push(setTimeout(fn, 16));
                }}
            }};

            let lastTop = NaN;
            let stable = 0;
            const tick = () => {{
                if (cancelled) return;
                const ok = applyScroll();
                const sc = getActiveScroller();
                const top = sc ? sc.scrollTop : 0;
                if (ok && Math.abs(top - lastTop) < 2) {{
                    stable += 1;
                }} else {{
                    stable = 0;
                }}
                lastTop = top;
                if ((stable >= minStable && (now() - shownAt) >= minBeatMs) || (now() - startedAt) > 2500) {{
                    cancel();
                    return;
                }}
                raf(tick);
            }};

            parentWin.addEventListener("wheel", cancel, {{ once: true, passive: true, capture: true }});
            parentWin.addEventListener("touchstart", cancel, {{ once: true, passive: true, capture: true }});
            parentWin.addEventListener("keydown", cancel, {{ once: true, passive: true, capture: true }});

            applyScroll();
            raf(tick);
            timers.push(setTimeout(() => {{ cancel(); }}, 2800));
        }})();
        </script>
        """
    if container is not None:
        with container:
            components.html(html_code, height=0)
    else:
        components.html(html_code, height=0)


def _pick_col(candidates: list[str], preferred: list[str]) -> str | None:
    """Return the first preferred column present in candidates, else the first candidate."""
    for col in preferred:
        if col and col in candidates:
            return col
    return candidates[0] if candidates else None


@st.cache_data(show_spinner=False)
def _compute_formula_examples(
    _df: pd.DataFrame | None,
    mod: str,
    dataset_key: str,
    col_hint: tuple[str, ...] = (),
) -> dict[int, dict[str, Any]]:
    """Compute live worked numeric examples from the active dataset for each formula card."""
    if _df is None or _df.empty:
        return {}

    meta = classify_columns(_df)
    num_cols = meta["numeric"]
    cat_cols = meta["categorical"]
    two_cols = meta["two_group"]
    multi_cols = meta["multi_group"]
    hints = [h for h in col_hint if h]

    def _fallback(msg: str) -> dict[str, Any]:
        return {"tag": "Dataset Aktif", "lines": [msg], "result": "Unggah dataset yang memenuhi syarat kolom uji."}

    try:
        if mod == "profil":
            col = _pick_col(num_cols, hints[:1] + ["Cholesterol", "Age", "Systolic_BP"])
            if not col:
                return {i: _fallback("Tidak ada kolom numerik pada dataset.") for i in range(4)}
            s = pd.to_numeric(_df[col], errors="coerce").dropna()
            n = len(s)
            if n < 2:
                return {i: _fallback(f"Kolom '{col}' memiliki data valid < 2 baris.") for i in range(4)}
            arr = s.to_numpy(dtype=float)
            total_x = float(arr.sum())
            mean_v = float(arr.mean())
            ss_dev = float(((arr - mean_v) ** 2).sum())
            sd_v = float(np.sqrt(ss_dev / (n - 1)))
            se_v = sd_v / float(np.sqrt(n))
            t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
            ci_lo, ci_hi = mean_v - t_crit * se_v, mean_v + t_crit * se_v
            cv_v = (sd_v / mean_v * 100.0) if abs(mean_v) > 1e-12 else float("nan")
            sturg_raw = float(np.log2(n) + 1.0)
            k_bins = max(1, int(np.ceil(sturg_raw)))
            xmin, xmax = float(arr.min()), float(arr.max())
            pan_lo, pan_hi = mean_v - sd_v, mean_v + sd_v
            mi, sdi = (xmin + xmax) / 2.0, (xmax - xmin) / 6.0

            pak_line = "Kolom ini memakai PAN (mean ± SD) jika tanpa standar klinis."
            if col in CLINICAL_CUTOFFS:
                bins = CLINICAL_CUTOFFS[col]["bins"]
                labels = CLINICAL_CUTOFFS[col]["labels"]
                counts = pd.cut(s, bins=bins, labels=labels, right=False).value_counts()
                pak_line = "PAK Klinis: " + ", ".join(f"{lb}: {int(counts.get(lb, 0)):,}" for lb in labels)

            tag = f"{col} · n = {n:,}"
            return {
                0: {
                    "tag": tag,
                    "lines": [
                        f"n = {n:,},  Σxᵢ = {total_x:,.2f}",
                        f"x̄ = {total_x:,.2f} / {n:,} = {mean_v:.3f}",
                        f"Σ(xᵢ − x̄)² = {ss_dev:,.2f}",
                        f"s = √({ss_dev:,.2f} / {n - 1:,}) = {sd_v:.3f}",
                    ],
                    "result": f"Hasil pada {col}: x̄ = {mean_v:.3f}, SD = {sd_v:.3f}.",
                },
                1: {
                    "tag": tag,
                    "lines": [
                        f"SE = {sd_v:.3f} / √{n:,} = {se_v:.4f}",
                        f"t₀.₀₂₅, df={n - 1:,} = {t_crit:.4f}",
                        f"Margin = {t_crit:.4f} × {se_v:.4f} = {t_crit * se_v:.3f}",
                        f"CI₉₅% = {mean_v:.3f} ± {t_crit * se_v:.3f} = [{ci_lo:.3f}, {ci_hi:.3f}]",
                    ],
                    "result": f"Dengan kepercayaan 95%, rata-rata populasi {col} berada di [{ci_lo:.3f}, {ci_hi:.3f}].",
                },
                2: {
                    "tag": tag,
                    "lines": [
                        f"CV(%) = ({sd_v:.3f} / {mean_v:.3f}) × 100% = {cv_v:.2f}%" if not np.isnan(cv_v) else "CV(%) = N/A (mean = 0)",
                        f"log₂({n:,}) + 1 = {sturg_raw:.3f}",
                        f"k = ⌈{sturg_raw:.3f}⌉ = {k_bins} kelas interval",
                        f"Rentang = {xmin:.2f} s/d {xmax:.2f} (lebar ≈ {(xmax - xmin) / k_bins:.2f})",
                    ],
                    "result": f"Keragaman {col} = {cv_v:.2f}% dan distribusi dibagi ke {k_bins} kelas interval." if not np.isnan(cv_v) else f"Distribusi dibagi ke {k_bins} kelas.",
                },
                3: {
                    "tag": tag,
                    "lines": [
                        f"Xₘᵢₙ = {xmin:.2f},  Xₘₐₓ = {xmax:.2f}",
                        f"PAN (x̄ ± s) = [{pan_lo:.2f}, {pan_hi:.2f}] (Sedang)",
                        f"PAK Ideal: Mᵢ = ({xmin:.2f}+{xmax:.2f})/2 = {mi:.2f}, SDᵢ = {sdi:.2f}",
                        pak_line,
                    ],
                    "result": f"Batas risiko empiris PAN: Rendah < {pan_lo:.2f}, Sedang {pan_lo:.2f}–{pan_hi:.2f}, Tinggi > {pan_hi:.2f}.",
                },
            }

        if mod == "asumsi":
            col = _pick_col(num_cols, hints[:1] + ["Cholesterol", "Age"])
            grp_col = _pick_col(cat_cols, hints[1:2] + ["Heart Attack Risk", "Sex", "Diet"])
            if not col:
                return {i: _fallback("Tidak ada kolom numerik pada dataset.") for i in range(2)}
            s = pd.to_numeric(_df[col], errors="coerce").dropna()
            total_n = len(s)
            sampled = total_n > 5000
            sw_s = s.sample(n=5000, random_state=42) if sampled else s
            sw_stat, sw_p = scipy_stats.shapiro(sw_s)
            sw_arr = np.sort(sw_s.to_numpy(dtype=float))
            ss_tot = float(((sw_arr - sw_arr.mean()) ** 2).sum())
            sw_ok = sw_p >= 0.05

            out: dict[int, dict[str, Any]] = {
                0: {
                    "tag": f"{col} · n_uji = {len(sw_s):,}",
                    "lines": [
                        f"Sampel uji: {'5.000 acak dari ' + f'{total_n:,}' if sampled else f'{total_n:,}'} observasi",
                        f"Rentang urutan: x₍₁₎ = {sw_arr[0]:.2f} ... x₍ₙ₎ = {sw_arr[-1]:.2f}",
                        f"Σ(xᵢ − x̄)² = {ss_tot:,.2f}",
                        f"W = {float(sw_stat):.4f},  p-value = {format_p_value(float(sw_p))}",
                    ],
                    "result": f"Keputusan (α=0.05): Data {'berdistribusi NORMAL' if sw_ok else 'TIDAK normal'} (p = {format_p_value(float(sw_p))}).",
                }
            }
            if grp_col:
                cdf = _df[[col, grp_col]].dropna().copy()
                cdf[col] = pd.to_numeric(cdf[col], errors="coerce")
                cdf = cdf.dropna(subset=[col])
                cdf[grp_col] = cdf[grp_col].astype(str)
                grps = [(name, g[col].to_numpy(dtype=float)) for name, g in cdf.groupby(grp_col) if len(g) >= 2]
                if len(grps) >= 2:
                    lev_stat, lev_p = scipy_stats.levene(*[g for _, g in grps], center="median")
                    z_summary = ", ".join(
                        f"{name}: X̃={np.median(g):.1f} (Z̄={np.mean(np.abs(g - np.median(g))):.2f})"
                        for name, g in grps[:4]
                    )
                    lev_ok = lev_p >= 0.05
                    out[1] = {
                        "tag": f"{col} ~ {grp_col} (k={len(grps)})",
                        "lines": [
                            f"N = {sum(len(g) for _, g in grps):,},  k = {len(grps)} kelompok",
                            z_summary,
                            f"df1 = {len(grps) - 1},  df2 = {sum(len(g) for _, g in grps) - len(grps):,}",
                            f"W_Levene (F) = {float(lev_stat):.4f},  p-value = {format_p_value(float(lev_p))}",
                        ],
                        "result": f"Keputusan (α=0.05): Varians antar kelompok {'HOMOGEN' if lev_ok else 'TIDAK homogen'} (p = {format_p_value(float(lev_p))}).",
                    }
                    return out
            out[1] = _fallback("Pilih variabel kelompok (≥2 kategori) untuk contoh Levene's Test.")
            return out

        if mod == "komparasi_2":
            col = _pick_col(num_cols, hints[:1] + ["Cholesterol", "Age"])
            grp_col = _pick_col(two_cols, hints[1:2] + ["Heart Attack Risk", "Sex"])
            if not col or not grp_col:
                return {i: _fallback("Butuh minimal 1 kolom numerik & 1 kolom kategorik 2 kelompok.") for i in range(3)}
            cdf = _df[[col, grp_col]].dropna().copy()
            cdf[col] = pd.to_numeric(cdf[col], errors="coerce")
            cdf = cdf.dropna(subset=[col])
            cdf[grp_col] = cdf[grp_col].astype(str)
            ug = sorted(cdf[grp_col].unique())
            if len(ug) != 2:
                return {i: _fallback(f"Kolom '{grp_col}' tidak memiliki tepat 2 kelompok.") for i in range(3)}
            g1 = cdf.loc[cdf[grp_col] == ug[0], col].to_numpy(dtype=float)
            g2 = cdf.loc[cdf[grp_col] == ug[1], col].to_numpy(dtype=float)
            n1, n2 = len(g1), len(g2)
            m1, m2 = float(g1.mean()), float(g2.mean())
            s1, s2 = float(np.std(g1, ddof=1)), float(np.std(g2, ddof=1))
            sp = float(np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)))
            _, lev_p = scipy_stats.levene(g1, g2, center="median")
            eq_var = bool(lev_p >= 0.05)
            res_t = scipy_stats.ttest_ind(g1, g2, equal_var=eq_var)
            t_val, t_p, t_df = float(res_t.statistic), float(res_t.pvalue), float(res_t.df)
            u1, u_p = scipy_stats.mannwhitneyu(g1, g2, alternative="two-sided")
            u1_f = float(u1)
            u2_f = float(n1 * n2 - u1_f)
            r1 = u1_f + n1 * (n1 + 1) / 2.0
            d_val = (m1 - m2) / sp if sp > 0 else 0.0
            r_rb = 1.0 - (2.0 * u1_f) / (n1 * n2)
            tag = f"{col} vs {grp_col} ({ug[0]} vs {ug[1]})"
            return {
                0: {
                    "tag": tag,
                    "lines": [
                        f"Klp {ug[0]}: n₁={n1:,}, x̄₁={m1:.3f}, s₁={s1:.3f}",
                        f"Klp {ug[1]}: n₂={n2:,}, x̄₂={m2:.3f}, s₂={s2:.3f}",
                        f"Levene p = {format_p_value(float(lev_p))} → {'Student' if eq_var else 'Welch'} t-test (sₚ = {sp:.3f})",
                        f"t = ({m1:.3f} − {m2:.3f}) / SE = {t_val:.4f} (df={t_df:.1f}), p = {format_p_value(t_p)}",
                    ],
                    "result": f"Uji t: selisih mean = {m1 - m2:.3f}, {'SIGNIFIKAN' if t_p < 0.05 else 'tidak signifikan'} (α = 0.05).",
                },
                1: {
                    "tag": tag,
                    "lines": [
                        f"Total pasangan n₁ × n₂ = {n1:,} × {n2:,} = {n1 * n2:,}",
                        f"Rank sum kelompok {ug[0]}: R₁ = {r1:,.1f}",
                        f"U₁ = {r1:,.1f} − {n1:,}({n1 + 1:,})/2 = {u1_f:,.1f}",
                        f"U₂ = {n1 * n2:,} − {u1_f:,.1f} = {u2_f:,.1f},  p = {format_p_value(float(u_p))}",
                    ],
                    "result": f"Uji Mann–Whitney U: U₁ = {u1_f:,.1f}, {'SIGNIFIKAN' if u_p < 0.05 else 'tidak signifikan'} (p = {format_p_value(float(u_p))}).",
                },
                2: {
                    "tag": tag,
                    "lines": [
                        f"Cohen's d = ({m1:.3f} − {m2:.3f}) / {sp:.3f} = {d_val:.4f}",
                        f"r_rb = 1 − (2 × {u1_f:,.1f}) / {n1 * n2:,} = {r_rb:.4f}",
                    ],
                    "result": f"Besar efek praktis: |d| = {abs(d_val):.4f}, |r_rb| = {abs(r_rb):.4f}.",
                },
            }

        if mod == "komparasi_multi":
            col = _pick_col(num_cols, hints[:1] + ["Cholesterol", "Age"])
            grp_col = _pick_col(multi_cols, hints[1:2] + ["Diet", "Continent"])
            if not col or not grp_col:
                return {i: _fallback("Butuh 1 kolom numerik & 1 kolom kategorik ≥3 kelompok.") for i in range(3)}
            res = run_multi_group_comparison(_df, col, grp_col)
            cdf = res["clean_df"]
            gdf = res["group_df"]
            tdf = res["test_df"]
            tk = res["tukey_df"]
            k = len(gdf)
            n_tot = int(gdf["N"].sum())
            grand_m = float(cdf[col].mean())
            ss_b = float(sum(len(g[col]) * (float(g[col].mean()) - grand_m) ** 2 for _, g in cdf.groupby(grp_col)))
            ss_t = float(((cdf[col] - grand_m) ** 2).sum())
            ss_w = max(0.0, ss_t - ss_b)
            ms_b = ss_b / max(1, k - 1)
            ms_w = ss_w / max(1, n_tot - k)
            eta_sq = ss_b / ss_t if ss_t > 0 else 0.0

            cdf = cdf.copy()
            cdf["_rk"] = scipy_stats.rankdata(cdf[col].to_numpy(dtype=float))
            rk_summary = ", ".join(f"{name}: R={g['_rk'].sum():,.0f}" for name, g in list(cdf.groupby(grp_col))[:4])
            h_row = tdf.iloc[1]
            h_val = float(str(h_row["Statistik"]).split("=")[1].strip())
            eps_sq = max(0.0, (h_val - k + 1) / (n_tot - k)) if n_tot > k else 0.0

            tk_top = tk.iloc[tk["meandiff"].astype(float).abs().argmax()]
            sig_cnt = int((tk["reject"] == True).sum())  # noqa: E712
            grp_line = ", ".join(f"{r['Kelompok']} (n={int(r['N']):,}, x̄={r['Mean']:.1f})" for _, r in gdf.head(4).iterrows())
            tag = f"{col} ~ {grp_col} (k={k}, N={n_tot:,})"
            return {
                0: {
                    "tag": tag,
                    "lines": [
                        grp_line,
                        f"SS_between = {ss_b:,.1f},  SS_within = {ss_w:,.1f}",
                        f"MS_between = {ms_b:,.2f},  MS_within = {ms_w:,.2f}",
                        f"{tdf.iloc[0]['Statistik']} ({tdf.iloc[0]['df']}), p = {tdf.iloc[0]['p-value']}, η² = {eta_sq:.4f}",
                    ],
                    "result": f"One-Way ANOVA: {tdf.iloc[0]['Signifikansi (alpha = 0.05)']} (η² = {eta_sq:.4f}).",
                },
                1: {
                    "tag": tag,
                    "lines": [
                        f"Total observasi N = {n_tot:,}, k = {k} kelompok",
                        f"Jumlah peringkat: {rk_summary}",
                        f"H = {h_val:.4f} (df = {k - 1}),  p = {h_row['p-value']}",
                        f"ε² = max(0, ({h_val:.3f} − {k} + 1) / ({n_tot:,} − {k})) = {eps_sq:.4f}",
                    ],
                    "result": f"Kruskal–Wallis: {h_row['Signifikansi (alpha = 0.05)']} (ε² = {eps_sq:.4f}).",
                },
                2: {
                    "tag": tag,
                    "lines": [
                        f"MS_within = {ms_w:,.2f}, total {len(tk)} perbandingan pasangan",
                        f"Selisih terbesar: {tk_top['group1']} vs {tk_top['group2']} (|Δ| = {abs(float(tk_top['meandiff'])):.3f})",
                        f"p-adj pasangan tersebut = {float(tk_top['p-adj']):.4f} (reject = {tk_top['reject']})",
                    ],
                    "result": f"Post-Hoc Tukey HSD menemukan {sig_cnt} dari {len(tk)} pasangan berbeda signifikan.",
                },
            }

        if mod == "asosiasi":
            r_col = _pick_col(cat_cols, hints[:1] + ["Smoking", "Diabetes", "Sex"])
            c_opts = [c for c in cat_cols if c != r_col]
            c_col = _pick_col(c_opts, hints[1:2] + ["Heart Attack Risk", "Diet"])
            if not r_col or not c_col:
                return {i: _fallback("Butuh minimal 2 kolom kategorik berbeda.") for i in range(2)}
            cdf = _df[[r_col, c_col]].dropna().astype(str)
            ct = pd.crosstab(cdf[r_col], cdf[c_col])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                return {i: _fallback("Kedua kolom kategorik butuh minimal 2 kategori.") for i in range(2)}
            chi2_v, p_v, dof, exp = scipy_stats.chi2_contingency(ct)
            n_tot = int(ct.values.sum())
            r_cnt, c_cnt = ct.shape
            o11 = int(ct.iloc[0, 0])
            r1 = int(ct.iloc[0, :].sum())
            c1 = int(ct.iloc[:, 0].sum())
            e11 = (r1 * c1) / n_tot
            min_e = float(exp.min())
            min_dim = min(r_cnt - 1, c_cnt - 1)
            v_val = float(np.sqrt(chi2_v / (n_tot * min_dim))) if n_tot * min_dim > 0 else 0.0
            v_lbl = "lemah" if v_val < 0.1 else ("sedang" if v_val < 0.3 else "kuat")
            tag = f"{r_col} × {c_col} ({r_cnt}×{c_cnt}, N={n_tot:,})"
            return {
                0: {
                    "tag": tag,
                    "lines": [
                        f"Sel [0,0] ({ct.index[0]} & {ct.columns[0]}): O₁₁ = {o11:,}, R₁ = {r1:,}, C₁ = {c1:,}",
                        f"E₁₁ = ({r1:,} × {c1:,}) / {n_tot:,} = {e11:.2f} (nilai di chi2_contingency = {float(exp[0, 0]):.2f})",
                        f"Minimum Expected Count = {min_e:.2f},  df = ({r_cnt}−1)({c_cnt}−1) = {dof}",
                        f"χ² = {float(chi2_v):.4f},  p-value = {format_p_value(float(p_v))}",
                    ],
                    "result": f"Keputusan (α=0.05): {'Terdapat asosiasi SIGNIFIKAN' if p_v < 0.05 else 'Tidak ada asosiasi signifikan'} (p = {format_p_value(float(p_v))}).",
                },
                1: {
                    "tag": tag,
                    "lines": [
                        f"χ² = {float(chi2_v):.4f},  N = {n_tot:,},  min(r−1, c−1) = {min_dim}",
                        f"V = √({float(chi2_v):.4f} / ({n_tot:,} × {min_dim})) = {v_val:.4f}",
                    ],
                    "result": f"Kekuatan asosiasi Cramér's V = {v_val:.4f} (kategori {v_lbl}).",
                },
            }

        if mod == "korelasi_regresi":
            if len(num_cols) < 2:
                return {i: _fallback("Butuh minimal 2 kolom numerik pada dataset.") for i in range(3)}
            x_col = _pick_col(num_cols, hints[:1] + ["Age", "BMI"])
            y_opts = [c for c in num_cols if c != x_col]
            y_col = _pick_col(y_opts, hints[1:2] + ["Cholesterol", "Systolic_BP"])
            pair_df = _df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
            r_p, p_p = scipy_stats.pearsonr(pair_df[x_col], pair_df[y_col])
            rho_s, p_s = scipy_stats.spearmanr(pair_df[x_col], pair_df[y_col])
            tau_k, p_k = scipy_stats.kendalltau(pair_df[x_col], pair_df[y_col])

            reg_target = _pick_col(num_cols + two_cols, hints[:1] if "Systolic_BP" in hints or len(hints) >= 2 else ["Systolic_BP", "Cholesterol"])
            if hints and len(hints) >= 2 and hints[0] in (num_cols + two_cols):
                reg_target = hints[0]
            else:
                reg_target = _pick_col(num_cols, ["Systolic_BP", "Cholesterol"])
            pred_pool = [c for c in num_cols + two_cols if c != reg_target]
            reg_preds = [c for c in (hints[1:] if len(hints) >= 2 else ["Age", "Cholesterol", "BMI", "Triglycerides"]) if c in pred_pool][:4]
            if not reg_preds:
                reg_preds = pred_pool[:3]
            reg_res = run_multiple_regression(_df, reg_target, reg_preds)
            coef_df = reg_res["coef_df"]
            sum_df = reg_res["summary_df"]
            resids = reg_res["residuals"].to_numpy(dtype=float)
            fitted_v = reg_res["fitted"].to_numpy(dtype=float)
            y_act = fitted_v + resids
            n_obs = len(resids)
            p_cnt = len(reg_preds)
            ss_res = float(np.sum(resids**2))
            ss_tot = float(np.sum((y_act - y_act.mean()) ** 2))
            r2 = (1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
            r2_adj = 1.0 - ((1.0 - r2) * (n_obs - 1) / max(1, n_obs - p_cnt - 1))
            rmse_v = float(np.sqrt(np.mean(resids**2)))
            f_stat_str = str(sum_df.iloc[3]["Nilai"])
            f_pval_str = str(sum_df.iloc[4]["Nilai"])

            eq_terms = " + ".join(
                f"({float(r['Koefisien (B)']):+.3f})·{r['Variabel']}"
                for _, r in coef_df.iloc[1:4].iterrows()
            )
            first_pred = coef_df.iloc[1]
            max_vif_row = coef_df.iloc[1:]
            return {
                0: {
                    "tag": f"{x_col} vs {y_col} (n={len(pair_df):,})",
                    "lines": [
                        f"x̄ ({x_col}) = {pair_df[x_col].mean():.2f},  ȳ ({y_col}) = {pair_df[y_col].mean():.2f}",
                        f"Pearson r = {float(r_p):+.4f} (p = {format_p_value(float(p_p))})",
                        f"Spearman ρ = {float(rho_s):+.4f} (p = {format_p_value(float(p_s))})",
                        f"Kendall τ_b = {float(tau_k):+.4f} (p = {format_p_value(float(p_k))})",
                    ],
                    "result": f"Korelasi Pearson {x_col}–{y_col}: r = {float(r_p):+.4f} ({'signifikan' if p_p < 0.05 else 'tidak signifikan'}).",
                },
                1: {
                    "tag": f"Y: {reg_target} ~ {', '.join(reg_preds)} (n={n_obs:,})",
                    "lines": [
                        f"Ŷ = {float(coef_df.iloc[0]['Koefisien (B)']):.3f} + {eq_terms}",
                        f"SS_res = {ss_res:,.1f},  SS_tot = {ss_tot:,.1f}",
                        f"R² = 1 − ({ss_res:,.1f} / {ss_tot:,.1f}) = {r2:.4f} ({r2 * 100:.2f}%)",
                        f"Adjusted R² = {r2_adj:.4f} (p = {p_cnt} prediktor)",
                    ],
                    "result": f"Model OLS menjelaskan {r2 * 100:.2f}% variasi {reg_target} (Adjusted R² = {r2_adj:.4f}).",
                },
                2: {
                    "tag": f"Y: {reg_target} (n={n_obs:,}, p={p_cnt})",
                    "lines": [
                        f"Uji Simultan F = {f_stat_str},  p = {f_pval_str}",
                        f"Contoh Std. Beta ({first_pred['Variabel']}): β* = {first_pred['Std. Beta']} (B = {first_pred['Koefisien (B)']})",
                        f"RMSE = √(mean(eᵢ²)) = {rmse_v:.4f}",
                        "VIF prediktor: " + ", ".join(f"{r['Variabel']}={r['VIF']}" for _, r in max_vif_row.iterrows()),
                    ],
                    "result": f"Uji F {'SIGNIFIKAN' if (f_pval_str.startswith('<') or float(f_pval_str) < 0.05) else 'tidak signifikan'}; rata-rata galat RMSE = {rmse_v:.4f}.",
                },
            }
    except Exception as exc:
        n_cards = len(MODULE_FORMULAS.get(mod, []))
        return {i: _fallback(f"Contoh otomatis belum tersedia: {exc}") for i in range(n_cards)}

    return {}


def _open_formula_page(mod_key: str) -> None:
    """Callback single-rerun untuk membuka halaman referensi rumus."""
    st.session_state.formula_view_module = mod_key
    st.session_state.default_tab = MAIN_TAB_LAB
    st.session_state.scroll_target = "formula_top"
    st.session_state.scroll_nonce += 1
    st.session_state.transition_label = "Membuka referensi rumus..."


def _return_from_formula_page() -> None:
    """Callback single-rerun untuk kembali ke modul aktif di Tahap 4."""
    # Transisi ditangani oleh loader + mask di main(): cukup set state.
    # Mask & loader akan menutupi lompatan scroll sampai posisi Stage 4 tercapai.
    st.session_state.formula_view_module = None
    st.session_state.default_tab = MAIN_TAB_LAB
    st.session_state.tabs_version += 1
    st.session_state.scroll_target = "stage4_anchor"
    st.session_state.scroll_nonce += 1
    st.session_state.transition_label = "Kembali ke halaman sebelumnya..."


def _formula_col_hint(mod: str) -> tuple[str, ...]:
    """Extract active column hints from Stage 5 result if the current module was executed."""
    res = st.session_state.get("analysis_result")
    if not res or st.session_state.get("analysis_module_ran") != mod:
        return ()
    if mod == "profil":
        return (str(res.get("col", "")),)
    if mod in ("asumsi", "komparasi_2", "komparasi_multi"):
        cols = [res.get("col"), res.get("group_col")]
        return tuple(str(c) for c in cols if c)
    if mod == "asosiasi":
        cols = [res.get("row_col"), res.get("col_col")]
        return tuple(str(c) for c in cols if c)
    if mod == "korelasi_regresi":
        if res.get("sub_mode") == "korelasi" and "corr_matrix" in res:
            return tuple(str(c) for c in list(res["corr_matrix"].columns)[:2])
        if res.get("sub_mode") == "regresi" and "coef_df" in res:
            preds = [str(v) for v in res["coef_df"]["Variabel"].tolist() if v != "Intercept (Konstanta)"]
            return tuple([str(res.get("target", ""))] + preds[:4])
    return ()


def render_formula_page(mod: str) -> None:
    """Render dedicated neo-brutalist formula reference page for the selected module."""
    info = MODULE_INFO[mod]
    formulas = MODULE_FORMULAS.get(mod, [])
    mod_keys = [key for key, _ in ANALYSIS_MODULES]
    mod_num = mod_keys.index(mod) + 1 if mod in mod_keys else 1
    examples = _compute_formula_examples(
        st.session_state.get("df"),
        mod,
        str(st.session_state.get("dataset_name") or "active"),
        _formula_col_hint(mod),
    )

    st.button(
        "← Kembali ke Halaman Sebelumnya",
        key="formula_back_top",
        type="primary",
        on_click=_return_from_formula_page,
    )

    st.markdown(
        f"""
        <div class="formula-hero-card">
            <div class="formula-hero-top">
                <span class="formula-hero-badge">REFERENSI RUMUS STATISTIK</span>
                <span class="formula-count-pill">MODUL {mod_num} / {len(mod_keys)} &nbsp;·&nbsp; {len(formulas)} RUMUS</span>
            </div>
            <h2 class="formula-page-title">{html.escape(info['title'])}</h2>
            <p class="formula-page-sub">{html.escape(info['use'])}</p>
            <div class="formula-hero-ref"><b>Referensi Akademik:</b> <i>{html.escape(info['ref'])}</i></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for idx, item in enumerate(formulas):
        num_str = f"{idx + 1:02d}"
        sym_rows = "".join(
            f'<div class="fsheet-sym-row">'
            f'<span class="fsheet-sym-badge">{html.escape(sym)}</span>'
            f'<span class="fsheet-sym-desc">{html.escape(desc)}</span>'
            f"</div>"
            for sym, desc in item["symbols"]
        )
        step_rows = "".join(
            f'<div class="fsheet-step-item">'
            f'<span class="fsheet-step-num">{s_idx}</span>'
            f'<div class="fsheet-step-txt">{_format_formula_html(step)}</div>'
            f"</div>"
            for s_idx, step in enumerate(item.get("steps", []), start=1)
        )
        ex = examples.get(idx)
        if ex:
            ex_lines = "".join(f'<div class="fsheet-ex-line">{html.escape(line)}</div>' for line in ex["lines"])
            ex_html = (
                f'<div class="fsheet-calc-example">'
                f'<div class="fsheet-example-head">'
                f'<div class="fsheet-kicker">Contoh Hitung pada Dataset Aktif</div>'
                f'<span class="fsheet-example-tag">{html.escape(ex["tag"])}</span>'
                f"</div>"
                f'<div class="fsheet-example-box">'
                f"{ex_lines}"
                f'<div class="fsheet-ex-result">{html.escape(ex["result"])}</div>'
                f"</div>"
                f"</div>"
            )
        else:
            ex_html = ""

        with st.container(key=f"fsheet_{mod}_{idx}"):
            st.markdown(
                f'<div class="fsheet-head">'
                f'<div class="fsheet-head-left">'
                f'<span class="fsheet-num">{num_str}</span>'
                f'<span class="fsheet-title">{html.escape(item["name"])}</span>'
                f"</div>"
                f'<span class="fsheet-code-ref">{html.escape(item["code_ref"])}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.latex(item["latex"])
            st.markdown(
                f'<div class="fsheet-body">'
                f'<div class="fsheet-col-symbols">'
                f'<div class="fsheet-kicker">Notasi &amp; Simbol</div>'
                f'<div class="fsheet-sym-list">{sym_rows}</div>'
                f"</div>"
                f'<div class="fsheet-col-reason">'
                f'<div class="fsheet-kicker">Fungsi &amp; Alasan Penggunaan</div>'
                f'<p class="fsheet-reason-text">{_format_formula_html(item["reason"])}</p>'
                f"</div>"
                f"</div>"
                f'<div class="fsheet-calc">'
                f'<div class="fsheet-calc-steps">'
                f'<div class="fsheet-kicker">Cara Menghitung Data (Langkah demi Langkah)</div>'
                f'<div class="fsheet-step-list">{step_rows}</div>'
                f"</div>"
                f"{ex_html}"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_stage_4_and_5(df: pd.DataFrame, col_meta: dict[str, list[str]]) -> None:
    mod = st.session_state.active_module
    if not mod:
        st.info("Pilih salah satu jenis analisis pada bilah navigasi di atas untuk mengonfigurasi variabel.")
        return

    st.divider()
    st.markdown('<div id="stage4-config-anchor" style="height: 1px; width: 100%; scroll-margin-top: 112px;"></div>', unsafe_allow_html=True)
    st.markdown('<span class="hero-badge">Tahap 4 — Konfigurasi Variabel Dinamis</span>', unsafe_allow_html=True)

    info = MODULE_INFO[mod]
    st.subheader(info["title"])
    with st.expander("Panduan Uji, Kriteria Keputusan & Referensi", expanded=True):
        st.markdown(
            f"- **Kegunaan:** {info['use']}\n"
            f"- **Kriteria Keputusan:** {info['criteria']}\n"
            f"- **Referensi:** *{info['ref']}*"
        )

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div id="stage4-formula-anchor" style="height: 1px; width: 100%; scroll-margin-top: 112px;"></div>',
        unsafe_allow_html=True,
    )
    st.button(
        "Lihat Detail Rumus & Alasan Penggunaan →",
        key=f"open_formulas_{mod}",
        type="primary",
        on_click=_open_formula_page,
        args=(mod,),
    )
    st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

    num_cols = col_meta["numeric"]
    cat_cols = col_meta["categorical"]
    two_cols = col_meta["two_group"]
    multi_cols = col_meta["multi_group"]

    # Cegah selectbox kosong / KeyError ketika dataset tidak punya variabel
    # yang dibutuhkan oleh modul (mis. unggahan berisi kolom teks saja).
    if mod in {"profil", "asumsi", "komparasi_2", "komparasi_multi"} and not num_cols:
        st.warning(
            "Dataset ini tidak memiliki kolom numerik yang valid. "
            "Unggah dataset dengan minimal satu variabel numerik untuk menjalankan uji ini."
        )
        return
    if mod == "korelasi_regresi" and not num_cols and not two_cols:
        st.warning(
            "Dataset ini tidak memiliki kolom numerik atau biner yang dapat dianalisis. "
            "Unggah dataset dengan variabel numerik untuk korelasi/regresi."
        )
        return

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
                finally:
                    st.session_state.loader_done_nonce += 1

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
                finally:
                    st.session_state.loader_done_nonce += 1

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
                finally:
                    st.session_state.loader_done_nonce += 1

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
                finally:
                    st.session_state.loader_done_nonce += 1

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
                finally:
                    st.session_state.loader_done_nonce += 1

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
                    finally:
                        st.session_state.loader_done_nonce += 1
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
                    finally:
                        st.session_state.loader_done_nonce += 1

    # Stage 5: Render results if available for active module
    res = st.session_state.analysis_result
    if res is not None and st.session_state.analysis_module_ran == mod:
        render_stage_5_results(mod, res)


def _render_lab_chart(
    fig: go.Figure,
    key: str,
    title: str,
    *,
    height: int = 360,
    bottom_legend: bool = True,
    margin_override: dict[str, int] | None = None,
) -> None:
    """Render a Stage 5 Plotly figure inside a neo-brutalist panel without overflow or clipping."""
    layout_kwargs: dict[str, Any] = {
        "title": None,
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(family="Inter, sans-serif", size=12, color="#111111"),
        "margin": margin_override or dict(l=16, r=16, t=16, b=58 if bottom_legend else 20),
    }
    if bottom_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.18,
            yanchor="top",
            title=None,
            font=dict(size=11),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)

    with st.container(key=f"labpanel_{key}"):
        st.markdown(
            (
                '<div class="dash-panel-head">'
                f'<span class="dash-panel-icon">{ICONS["bars"]}</span>'
                f'<span class="dash-panel-title">{html.escape(title)}</span>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------
# Helper tabel HTML ringkas untuk halaman hasil "Profil & Risiko"
# ---------------------------------------------------------------------
_RISK_UNITS = {
    "Cholesterol": "mg/dL",
    "Triglycerides": "mg/dL",
    "Systolic_BP": "mmHg",
    "Diastolic_BP": "mmHg",
    "BMI": "kg/m²",
    "Heart Rate": "bpm",
}


def _lab_fmt(value: Any) -> str:
    """Format satu sel tabel: angka rata kanan, teks di-escape."""
    if value is None:
        return "–"
    try:
        if pd.isna(value):
            return "–"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return html.escape(str(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.2f}"
    return html.escape(str(value))


def _lab_table_html(
    frame: pd.DataFrame,
    numeric_cols: set[str],
    *,
    extra_class: str = "",
) -> str:
    """Bangun tabel HTML dengan padding rapat, perataan per kolom, dan wrapper scroll."""
    if frame.empty:
        return '<div class="lab-table-wrap"><p style="margin:0;padding:10px 12px;">Tidak ada data.</p></div>'

    head_cells = "".join(
        f'<th class="{"num" if col in numeric_cols else "lbl"}">{html.escape(str(col))}</th>'
        for col in frame.columns
    )
    body_rows: list[str] = []
    for _, row in frame.iterrows():
        cells = "".join(
            f'<td class="{"num" if col in numeric_cols else "lbl"}">{_lab_fmt(row[col])}</td>'
            for col in frame.columns
        )
        body_rows.append(f"<tr>{cells}</tr>")

    table_class = f"lab-table {extra_class}".strip()
    return (
        '<div class="lab-table-wrap">'
        f'<table class="{table_class}">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _lab_card(title: str, body_html: str, icon: str = "bars", extra_class: str = "") -> str:
    """Kartu neo-brutalist dengan header kuning, seragam dengan panel dashboard."""
    icon_html = ICONS.get(icon, "")
    return (
        f'<section class="lab-card {extra_class}">'
        '<div class="lab-card-head">'
        f'<span class="dash-panel-icon">{icon_html}</span>'
        f'<span class="lab-card-title">{html.escape(title)}</span>'
        "</div>"
        f'<div class="lab-card-body">{body_html}</div>'
        "</section>"
    )


def _normalise_risk_rule(rule: str) -> str:
    """Rapikan notasi interval: >=240 -> ≥ 240, 200-239 -> 200–239."""
    out = rule.strip().replace(">=", "≥").replace("<=", "≤")
    out = re.sub(r"([<>≥≤])\s*", r"\1 ", out)
    out = re.sub(r"(\d)\s*-\s*(\d)", r"\1–\2", out)
    return out.strip()


def _risk_display_frame(risk_df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Pisahkan label kategori dan kriteria agar tidak ada isi yang identik.

    Contoh label klinis ``"Tinggi (>=240)"`` diubah menjadi kategori
    ``"Tinggi"`` + kriteria ``"≥ 240 mg/dL"``. Untuk metode PAN yang sudah
    memisahkan kategori dan kriteria, tabel dibiarkan apa adanya.
    """
    display = risk_df.copy()
    categories: list[str] = []
    criteria: list[str] = []
    unit = _RISK_UNITS.get(column, "")

    for _, row in display.iterrows():
        label = str(row.get("Kategori Risiko", ""))
        current_rule = str(row.get("Kriteria", ""))
        match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", label)
        if match:
            categories.append(match.group(1).strip().rstrip("/").strip())
            rule = _normalise_risk_rule(match.group(2))
            criteria.append(f"{rule} {unit}".strip())
        else:
            categories.append(label)
            criteria.append(current_rule)

    display["Kategori Risiko"] = categories
    if criteria and all(
        str(a).strip() == str(b).strip() for a, b in zip(categories, criteria)
    ):
        # Kriteria benar-benar duplikat: cukup tampilkan satu kolom.
        display = display.drop(columns=["Kriteria"])
    else:
        display["Kriteria"] = criteria
    return display


def _profil_insight_html(res: dict[str, Any]) -> str:
    """Tiga insight singkat: proporsi risiko tinggi, mean vs median, kelengkapan data."""
    risk_df = res.get("risk_df", pd.DataFrame())
    series = pd.to_numeric(res.get("series", pd.Series(dtype=float)), errors="coerce").dropna()
    n_valid = int(len(series))
    mean_val = float(series.mean()) if n_valid else float("nan")
    median_val = float(series.median()) if n_valid else float("nan")

    n_missing = 0
    stats_df = res.get("stats_df", pd.DataFrame())
    if {"Metrik", "Nilai"}.issubset(stats_df.columns):
        missing_rows = stats_df.loc[stats_df["Metrik"].astype(str).str.strip() == "Missing", "Nilai"]
        if not missing_rows.empty:
            try:
                n_missing = int(str(missing_rows.iloc[0]).replace(",", "").strip())
            except ValueError:
                n_missing = 0
    total_rows = n_valid + n_missing
    completeness = (n_valid / total_rows * 100) if total_rows else 100.0

    # Cari kategori "Tinggi" (bukan "Sangat Tinggi") agar insight sesuai konteks klinis.
    high_row = None
    if not risk_df.empty:
        labels = risk_df["Kategori Risiko"].astype(str)
        exact = risk_df[labels.str.strip().str.lower().eq("tinggi")]
        if not exact.empty:
            high_row = exact.iloc[0]
        else:
            starts = risk_df[labels.str.strip().str.lower().str.startswith("tinggi")]
            if not starts.empty:
                high_row = starts.iloc[0]
            else:
                high_row = risk_df.sort_values("Frekuensi", ascending=False).iloc[0]

    high_header = "Proporsi risiko tinggi"
    if high_row is not None:
        high_label = re.sub(r"\s*\(.*\)\s*$", "", str(high_row["Kategori Risiko"])).strip()
        high_pct = float(high_row["Persentase (%)"])
        high_count = int(high_row["Frekuensi"])
        if "tinggi" not in high_label.lower():
            high_header = "Kategori dominan"
        high_text = (
            f"<strong>{high_pct:.2f}%</strong> pasien berada pada kategori "
            f"<strong>{html.escape(high_label)}</strong> "
            f"({high_count:,} dari {n_valid:,} pasien)."
        )
    else:
        high_text = "<strong>Proporsi kategori risiko belum tersedia.</strong>"

    if abs(mean_val - median_val) < 1e-9:
        compare_text = "Mean dan median hampir identik, sehingga sebaran mendekati simetris."
    elif mean_val > median_val:
        compare_text = (
            "Mean lebih besar dari median, artinya nilai ekstrem tinggi "
            "menarik rata-rata ke atas (right-skewed)."
        )
    else:
        compare_text = (
            "Mean lebih kecil dari median, artinya nilai ekstrem rendah "
            "menarik rata-rata ke bawah (left-skewed)."
        )

    items = [
        (
            f"<strong>{high_header}</strong> — {high_text}"
        ),
        (
            f"<strong>Mean vs Median</strong> — Mean {mean_val:.2f} vs median {median_val:.2f}. "
            f"{compare_text}"
        ),
        (
            f"<strong>Kelengkapan data: {completeness:.2f}%</strong> — "
            f"{n_valid:,} nilai valid dan {n_missing:,} nilai kosong."
        ),
    ]
    list_html = "".join(
        '<li class="lab-insight-item"><span class="lab-insight-dot"></span>'
        f"<span>{item}</span></li>"
        for item in items
    )
    return f'<div class="lab-insight-body"><ul class="lab-insight-list">{list_html}</ul></div>'


def render_stage_5_results(mod: str, res: dict[str, Any]) -> None:
    st.divider()
    st.markdown('<span class="hero-badge">Tahap 5 — Hasil Uji, Visualisasi & Penjelasan Klinis</span>', unsafe_allow_html=True)

    with st.container(key="clinical_box"):
        st.markdown(f"**Interpretasi Klinis Otomatis:**\n\n{res['narrative']}")

    export_sheets: dict[str, pd.DataFrame] = {
        "Narasi_Klinis": pd.DataFrame(
            [{"Modul": mod, "Interpretasi Klinis": _clean_narrative_for_excel(res["narrative"])}]
        )
    }

    if mod == "profil":
        with st.container(key="profil_results"):
            st.caption(res["cutoff_note"])

            # Tabel HTML memungkinkan padding rapat, perataan kolom, dan
            # wrapper overflow-x yang tidak bisa diatur lewat st.dataframe.
            stats_html = _lab_table_html(
                res["stats_df"],
                {"Nilai"},
                extra_class="lab-table--stats",
            )
            risk_view = _risk_display_frame(res["risk_df"], res["col"])
            risk_html = _lab_table_html(
                risk_view,
                {"Frekuensi", "Persentase (%)"},
                extra_class="lab-table--risk",
            )
            freq_html = _lab_table_html(
                res["freq_df"],
                {"Batas Bawah", "Batas Atas", "Frekuensi", "Persen (%)", "Frekuensi Kumulatif"},
                extra_class="lab-table--wide",
            )

            top_html = (
                '<div class="profil-grid">'
                '<div class="profil-col">'
                + _lab_card("Statistik Deskriptif", stats_html, "bars")
                + _lab_card("Ringkasan Insight", _profil_insight_html(res), "line")
                + "</div>"
                '<div class="profil-col">'
                + _lab_card("Distribusi Kategori Risiko", risk_html, "funnel")
                + _lab_card("Tabel Distribusi Frekuensi", freq_html, "bars")
                + "</div>"
                "</div>"
            )
            st.markdown(top_html, unsafe_allow_html=True)

            with st.container(key="profil_charts"):
                g1, g2 = st.columns(2)
                g3, g4 = st.columns(2)
                plot_df = pd.DataFrame({res["col"]: res["series"], "Kategori": res["categories"]})

                with g1:
                    fig_hist = px.histogram(plot_df, x=res["col"], color="Kategori", nbins=30)
                    _render_lab_chart(fig_hist, "profil_hist", f"Histogram {res['col']}", bottom_legend=True)
                with g2:
                    risk_plot_df = _risk_display_frame(res["risk_df"], res["col"]).copy()
                    risk_plot_df["Label"] = risk_plot_df.apply(
                        lambda r: f"{int(r['Frekuensi'])} ({r['Persentase (%)']:.2f}%)", axis=1
                    )
                    fig_cat_bar = px.bar(
                        risk_plot_df,
                        x="Kategori Risiko",
                        y="Frekuensi",
                        color="Kategori Risiko",
                        text="Label",
                    )
                    fig_cat_bar.update_traces(textposition="outside", showlegend=False)
                    fig_cat_bar.update_yaxes(range=[0, float(risk_plot_df["Frekuensi"].max()) * 1.22])
                    _render_lab_chart(
                        fig_cat_bar,
                        "profil_cat_bar",
                        f"Distribusi {len(risk_plot_df)} Kategori — {res['col']}",
                        bottom_legend=False,
                    )
                with g3:
                    fig_box = px.box(plot_df, y=res["col"], color_discrete_sequence=["#991b1b"])
                    _render_lab_chart(fig_box, "profil_box", f"Boxplot {res['col']}", bottom_legend=False)
                with g4:
                    fig_vio = px.violin(plot_df, y=res["col"], box=True, color_discrete_sequence=["#b91c1c"])
                    _render_lab_chart(fig_vio, "profil_vio", f"Violin Plot {res['col']}", bottom_legend=False)

            with st.expander("Detail Kategorisasi per Pasien (500 Baris Pertama)"):
                st.dataframe(res["detail_df"].head(500), use_container_width=True, hide_index=True)

        export_sheets["Statistik_Deskriptif"] = res["stats_df"]
        export_sheets["Kategori_Risiko"] = res["risk_df"]
        export_sheets["Distribusi_Frekuensi"] = res["freq_df"]

    elif mod == "asumsi":
        st.subheader("Hasil Uji Normalitas & Homogenitas")
        st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

        qq_df = res["qq_df"]
        fig_qq = px.scatter(qq_df, x="Theoretical Quantiles", y="Sample Quantiles", opacity=0.6)
        slope, intercept = np.polyfit(qq_df["Theoretical Quantiles"], qq_df["Sample Quantiles"], 1)
        line_x = np.array([qq_df["Theoretical Quantiles"].min(), qq_df["Theoretical Quantiles"].max()])
        fig_qq.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="Garis Normal", line=dict(color="#991b1b", width=2)))

        if res.get("group_col"):
            g_left, g_right = st.columns(2)
            with g_left:
                _render_lab_chart(fig_qq, "asumsi_qq", f"Normal Q-Q Plot ({res['col']})", bottom_legend=True)
            with g_right:
                fig_hom = px.box(
                    res["clean_df"],
                    x=res["group_col"],
                    y=res["col"],
                    color=res["group_col"],
                )
                _render_lab_chart(
                    fig_hom,
                    "asumsi_hom",
                    f"Sebaran {res['col']} per Kelompok ({res['group_col']})",
                    bottom_legend=True,
                )
        else:
            _render_lab_chart(fig_qq, "asumsi_qq", f"Normal Q-Q Plot ({res['col']})", bottom_legend=True)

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
            )
            _render_lab_chart(
                fig_box,
                "komparasi2_box",
                f"Perbandingan {res['col']} menurut {res['group_col']}",
                bottom_legend=True,
            )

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
            )
            _render_lab_chart(
                fig_box,
                "komparasimulti_box",
                f"Perbandingan {res['col']} antar {res['group_col']}",
                bottom_legend=True,
            )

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
            )
            _render_lab_chart(
                fig_bar,
                "asosiasi_bar",
                f"Grafik Batang Berkelompok: {res['row_col']} vs {res['col_col']}",
                bottom_legend=True,
            )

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
                )
                fig_heat.update_xaxes(tickangle=-35)
                _render_lab_chart(
                    fig_heat,
                    "korelasi_heat",
                    f"Heatmap Korelasi {res['method']}",
                    height=410,
                    bottom_legend=False,
                    margin_override=dict(l=16, r=24, t=16, b=24),
                )

            export_sheets["Matriks_Korelasi"] = res["corr_matrix"].reset_index().rename(columns={"index": "Variabel"})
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
                    opacity=0.5,
                )
                fig_res.add_hline(y=0, line_dash="dash", line_color="#991b1b")
                _render_lab_chart(
                    fig_res,
                    "regresi_res",
                    "Plot Residual vs Nilai Prediksi",
                    bottom_legend=False,
                )

            st.subheader("Koefisien Regresi Linear Berganda, Std. Beta & VIF")
            st.dataframe(res["coef_df"], use_container_width=True, hide_index=True)

            st.subheader("Statistik Residual")
            st.dataframe(res["resid_stats_df"], use_container_width=True, hide_index=True)

            export_sheets["Ringkasan_Regresi"] = res["summary_df"]
            export_sheets["Koefisien_Regresi"] = res["coef_df"]
            export_sheets["Statistik_Residual"] = res["resid_stats_df"]

    excel_bytes = export_results_to_excel(
        export_sheets,
        module_title=MODULE_INFO[mod]["title"],
        dataset_name=_active_dataset_label(),
    )
    st.download_button(
        label="Unduh Laporan Hasil Analisis (.xlsx)",
        data=excel_bytes,
        file_name=f"CardioStat_Lab_{mod}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )


def _reset_dataset() -> None:
    """Callback single-rerun untuk kembali ke halaman unggah dataset."""
    st.session_state.df = None
    st.session_state.dataset_name = None
    st.session_state.bp_parsed = False
    st.session_state.active_module = None
    st.session_state.analysis_result = None
    st.session_state.analysis_module_ran = None
    st.session_state.table_page = 1
    st.session_state.formula_view_module = None
    st.session_state.default_tab = MAIN_TAB_DASHBOARD
    st.session_state.scroll_target = "upload_top"
    st.session_state.scroll_nonce += 1
    st.session_state.transition_label = "Kembali ke halaman unggah..."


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
        st.button(
            "Ganti Dataset",
            key="change_dataset_btn",
            use_container_width=True,
            on_click=_reset_dataset,
        )


def main() -> None:
    init_session_state()
    # Keep header_slot, mask_slot, and bridge_slot at permanent fixed
    # indices [0], [1], and [2] so Streamlit/React never shift or hide the
    # header or remount st.tabs across reruns.
    header_slot = st.empty()
    mask_slot = st.empty()
    bridge_slot = st.empty()

    scroll_target = st.session_state.get("scroll_target")
    if scroll_target in ("formula_top", "stage4_anchor", "upload_top", "dashboard_top"):
        _render_scroll_mask(
            mask_slot,
            message=st.session_state.get("transition_label") or "Memuat halaman...",
        )

    initial_stage = _current_stage()
    render_header(header_slot)

    df = st.session_state.df
    if df is None:
        view_mode = "upload"
    elif st.session_state.formula_view_module:
        view_mode = "formula"
    else:
        view_mode = "main"

    _install_transition_bridge(bridge_slot, view_mode=view_mode)

    if view_mode == "upload":
        render_stage_1_upload()
    elif view_mode == "formula":
        render_formula_page(st.session_state.formula_view_module)
    else:
        render_dataset_bar(df)
        tab_dash, tab_lab = st.tabs(
            [MAIN_TAB_DASHBOARD, MAIN_TAB_LAB],
            default=st.session_state.default_tab,
            key=f"main_tabs_{st.session_state.tabs_version}",
            on_change="rerun",
        )
        with tab_dash:
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            render_dashboard(df)
        with tab_lab:
            render_stage_2_preview(df)
            render_stage_3_navbar()
            col_meta = classify_columns(df)
            render_stage_4_and_5(df, col_meta)

    scroll_slot = st.empty()
    if scroll_target in ("formula_top", "stage4_anchor", "upload_top", "dashboard_top"):
        st.session_state.scroll_target = None
        st.session_state.transition_label = None
        st.session_state.loader_dismissed_nonce = st.session_state.loader_done_nonce
        _trigger_scroll(scroll_target, container=scroll_slot)
    elif st.session_state.loader_done_nonce != st.session_state.loader_dismissed_nonce:
        st.session_state.loader_dismissed_nonce = st.session_state.loader_done_nonce
        _dismiss_instant_loader(container=scroll_slot)

    # Update header only when a widget rendered mid-script (e.g. Jalankan
    # Analisis) changed the active stage, avoiding redundant double-renders.
    if _current_stage() != initial_stage:
        render_header(header_slot)
    render_footer()


if __name__ == "__main__":
    main()
