# CardioStat Lab

**Sistem Analisis Empiris Faktor Risiko Serangan Jantung Berbasis Statistika Terapan (Non-Machine Learning)**

CardioStat Lab adalah aplikasi web interaktif berbasis **Python + Streamlit** untuk mengolah dan menguji dataset klinis faktor risiko serangan jantung secara deskriptif, uji asumsi klasik, hingga statistika inferensial—lengkap dengan visualisasi interaktif (`Plotly`), narasi interpretasi klinis otomatis dalam bahasa Indonesia, dan ekspor laporan Excel (`.xlsx`) multi-sheet.

Pendekatan aplikasi ini murni statistika terapan, **bukan machine learning**: pengguna mengunggah data pasien, memilih variabel, lalu sistem menghitung uji statistik yang relevan beserta interpretasinya, sehingga hasil dapat ditelusuri dan dipertanggungjawabkan secara metodologis.

---

## Tampilan Dashboard

![Dashboard Ringkasan Klinis CardioStat Lab](assets/dashboard.png)

**Dashboard Ringkasan Klinis** merangkum kondisi populasi dataset dalam satu layar: filter populasi (benua, jenis kelamin, pola diet, rentang usia), kartu KPI, proporsi risiko, profil biomarker, prevalensi risiko per benua, sebaran kolesterol per status risiko, prevalensi faktor gaya hidup, serta heatmap korelasi antar variabel numerik.

---

## Fitur Utama

### 1. Dashboard Ringkasan Klinis

Panel interaktif berbingkai neo-brutalist (header kuning) yang menyajikan:

- Filter populasi global (benua, jenis kelamin, pola diet, rentang usia).
- Lima kartu KPI ringkasan pasien.
- Donut proporsi risiko dan profil kategori klinis biomarker.
- Prevalensi risiko per benua dan sebaran kolesterol per status risiko.
- Prevalensi per faktor gaya hidup serta heatmap korelasi.

### 2. Laboratorium Uji Statistik

Alur kerja analisis bertahap di dalam satu halaman:

- **Panel Unggah Data** — menerima file `.csv`, `.xlsx`, atau `.xls`, atau memuat langsung dataset bawaan (`heart_attack_prediction_dataset.csv`). Kolom `Blood Pressure` berformat `"Sistolik/Diastolik"` (mis. `"158/88"`) otomatis dipecah menjadi kolom numerik `Systolic_BP` dan `Diastolic_BP`.
- **Pratinjau Tabel Dataset** — kartu ringkasan jumlah pasien, jumlah variabel, prevalensi risiko, status *auto-parse* tekanan darah, serta tabel interaktif dengan pencarian dan paginasi.
- **Konfigurasi Variabel Dinamis** — panduan uji (*Kegunaan*, *Kriteria Keputusan*, *Referensi*) dan dropdown kolom yang otomatis memfilter variabel numerik/kategorik yang valid.
- **Hasil Uji, Visualisasi & Ekspor** — narasi klinis otomatis, tabel statistik lengkap, grafik interaktif `Plotly`, dan unduhan laporan `.xlsx` multi-sheet.

---

## 6 Modul Analisis Statistik

| No | Modul | Metode & Output Utama |
|---|---|---|
| 1 | **Deskriptif & Risiko (PAN/PAK)** | Mean, Median, Mode, SD, Variance, SE, 95% CI, CV%, Min, P10/Q1/Q3/P90, Max, Range, IQR, Skewness, Excess Kurtosis; Tabel Distribusi Frekuensi; Kategorisasi 2–5 tingkat (**PAK Acuan Klinis Medis**, **PAK Skor Ideal Teoretis $M_i$ & $SD_i$**, dan **PAN Mean ± SD Empiris**); Histogram, Bar Chart Kategori, Boxplot, Violin Plot. |
| 2 | **Uji Asumsi (Shapiro-Wilk & Levene)** | Uji normalitas *Shapiro-Wilk* (maks. 5.000 sampel acak bila $N > 5.000$) + *Normal Q-Q Plot*, serta uji homogenitas varians *Levene's Test* + Boxplot per kelompok. |
| 3 | **Uji Beda 2 Kelompok** | *Independent t-test* (Student/Welch otomatis berdasar Levene, $t$, $df$, $p$, 95% CI beda mean, *Cohen's d*) & *Mann-Whitney U* ($U$, $p$, *Rank-Biserial r*) + Boxplot perbandingan. |
| 4 | **Uji Beda >2 Kelompok** | *One-Way ANOVA* ($F$, $df_1$, $df_2$, $p$, $\eta^2$), *Kruskal-Wallis* ($H$, $df$, $p$, $\varepsilon^2$), dan uji lanjut *Post-Hoc Tukey HSD* + Boxplot perbandingan. |
| 5 | **Uji Asosiasi (Chi-Square & Cramér's V)** | *Chi-Square Test of Independence* ($\chi^2$, $df$, $p$), *Cramér's V*, *Minimum Expected Count*, Tabel Kontingensi, dan Grafik Batang Berkelompok. |
| 6 | **Korelasi & Regresi Berganda** | Korelasi *Pearson*, *Spearman*, dan *Kendall* (matriks heatmap & $p$-value berpasangan) serta Regresi Linear Berganda OLS ($R^2$, Adjusted $R^2$, uji simultan $F$, RMSE, koefisien $B$, *Std. Beta*, 95% CI, VIF, statistik residual, dan plot residual). |

---

## Dataset

- **Dataset bawaan:** `data/heart_attack_prediction_dataset.csv` — 8.763 pasien dengan 26 variabel asli (demografi, biomarker, gaya hidup, dan status risiko serangan jantung).
- **Data sendiri:** mendukung unggahan `.csv`, `.xlsx`, dan `.xls`; kolom tekanan darah bergabung (`Sistolik/Diastolik`) dideteksi dan dipisah otomatis.

---

## Struktur Proyek

```text
CardioStat/
├── app.py                                  # Antarmuka Streamlit, gaya neo-brutalist & visualisasi Plotly
├── dashboard.py                            # Tab Dashboard Ringkasan Klinis (filter, KPI, 6 panel chart)
├── stats_engine.py                         # Mesin perhitungan statistik, narasi klinis & ekspor Excel
├── assets/
│   └── dashboard.png                       # Tangkapan layar Dashboard Ringkasan Klinis
├── data/
│   ├── heart_attack_prediction_dataset.csv # Dataset bawaan (8.763 pasien, 26 variabel asli)
│   └── *.png                               # Foto dosen pembimbing & tim developer ("Tentang Kami")
└── .gitignore
```
