"""CardioStat Lab — modul Dashboard Ringkasan Klinis.

Seluruh tampilan dashboard (panel berbingkai hitam bergaya neo-brutalist,
header panel kuning, kartu KPI, dan chart Plotly) dibangun di sini agar
``app.py`` tetap ringkas dan fokus pada alur analisis statistik.
"""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stats_engine import CLINICAL_CUTOFFS

# Palet warna sesuai mock-up -------------------------------------------
C_RENDAH = "#2FA84F"
C_SEDANG = "#F6C309"
C_TINGGI = "#B92B27"

RISK_BLUE = "#2E7DDB"
RISK_ORANGE = "#F2743B"

RISK_LABEL = {0: "Tidak Berisiko (0)", 1: "Berisiko (1)"}
RISK_COLOR = {RISK_LABEL[0]: RISK_BLUE, RISK_LABEL[1]: RISK_ORANGE}

CONTINENT_COLORS = {
    "North America": "#8C2C0E",
    "Africa": "#D8402C",
    "South America": "#F2653C",
    "Asia": "#F59C7B",
    "Europe": "#F7BE9F",
    "Australia": "#FBDCCB",
}

# Kategori klinis -> label ringkas + warna (urutan Rendah -> Tinggi)
CAT_COLOR = {"Rendah": C_RENDAH, "Sedang": C_SEDANG, "Tinggi": C_TINGGI}
CAT_ORDER = ["Rendah", "Sedang", "Tinggi"]

PARAM_LABEL = {
    "Cholesterol": "Kolesterol",
    "Systolic_BP": "Tekanan Darah",
    "Diastolic_BP": "Tekanan Darah",
    "BMI": "BMI",
}

CATEGORICAL_CANDIDATES = ["Continent", "Sex", "Diet", "Country", "Hemisphere"]
AGE_CANDIDATES = ["Age"]

FILTER_LABELS = {
    "Continent": "Benua (Continent):",
    "Sex": "Jenis Kelamin (Sex):",
    "Diet": "Pola Diet (Diet):",
    "Country": "Negara (Country):",
    "Hemisphere": "Belahan Bumi (Hemisphere):",
}

# Ikon garis hitam untuk header panel (senada mock-up).
_SVG_BARS = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="4" y1="20" x2="20" y2="20"></line>'
    '<rect x="5" y="11" width="4" height="6"></rect>'
    '<rect x="10" y="7" width="4" height="10"></rect>'
    '<rect x="15" y="4" width="4" height="13"></rect>'
    "</svg>"
)
_SVG_LINE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="3 17 9 10 13 14 21 5"></polyline>'
    "</svg>"
)
_SVG_DNA = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 4c0 6 14 4 14 10M19 4c0 6-14 4-14 10"></path>'
    '<path d="M8 7h3M13 10h3M8 13h3M13 16h3"></path>'
    "</svg>"
)
_SVG_FUNNEL = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3 5h18l-7 8v6l-4 2v-8z"></path>'
    "</svg>"
)

# Ikon garis untuk kartu KPI (menggantikan emoji agar senada panel).
_SVG_USERS = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="9" cy="7.8" r="3.2"></circle>'
    '<path d="M3.4 20c0-3.3 2.6-5.4 5.6-5.4s5.6 2.1 5.6 5.4"></path>'
    '<path d="M16.2 5.2a3.1 3.1 0 0 1 0 5.4"></path>'
    '<path d="M17.6 14.8c1.9.8 3 2.6 3 5.2"></path>'
    "</svg>"
)
_SVG_HEART_PULSE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 20.4C7.2 17 4.2 14 4.2 10.4A4.2 4.2 0 0 1 12 7.9a4.2 4.2 0 0 1 '
    '7.8 2.5c0 3.6-3 6.6-7.8 10z"></path>'
    '<polyline points="6.6 12.4 9.2 12.4 10.6 9.6 12.3 14.4 13.7 11.4 15 12.4 17.6 12.4"></polyline>'
    "</svg>"
)
_SVG_DROPLET = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3.4c3.3 3.6 6.1 6.8 6.1 9.9a6.1 6.1 0 1 1-12.2 0c0-3.1 2.8-6.3 6.1-9.9z"></path>'
    '<path d="M9.2 14.1a2.9 2.9 0 0 0 2.5 2.3"></path>'
    "</svg>"
)
_SVG_GAUGE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 17a8 8 0 0 1 16 0"></path>'
    '<path d="M12 17l3.7-4.8"></path>'
    '<circle cx="12" cy="17" r="1.1"></circle>'
    '<path d="M12 5.2v1.6"></path>'
    "</svg>"
)
_SVG_CIGARETTE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="2.6" y="13.6" width="13.4" height="4.6" rx="0.8"></rect>'
    '<path d="M16 13.6h5.4v4.6H16z"></path>'
    '<path d="M18.4 10.6c0-1 .9-1.4.9-2.4"></path>'
    '<path d="M20.6 10.6c0-1 .9-1.4.9-2.4"></path>'
    "</svg>"
)
_SVG_CALENDAR = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#111111" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3.6" y="5.4" width="16.8" height="15.2" rx="2"></rect>'
    '<path d="M3.6 10.4h16.8"></path>'
    '<path d="M8.2 3.4v4"></path>'
    '<path d="M15.8 3.4v4"></path>'
    '<path d="M8 13.6h3.2v3.2H8z"></path>'
    "</svg>"
)

ICONS = {
    "bars": _SVG_BARS,
    "line": _SVG_LINE,
    "dna": _SVG_DNA,
    "funnel": _SVG_FUNNEL,
    "users": _SVG_USERS,
    "heart": _SVG_HEART_PULSE,
    "droplet": _SVG_DROPLET,
    "gauge": _SVG_GAUGE,
    "cigarette": _SVG_CIGARETTE,
    "calendar": _SVG_CALENDAR,
}


# ---------------------------------------------------------------------
# Helper rendering
# ---------------------------------------------------------------------
def panel(icon: str, title: str, body, key: str) -> None:
    """Bungkus satu panel berbingkai: header kuning + chart di dalamnya."""
    with st.container(key=f"dashpanel_{key}"):
        st.markdown(
            (
                '<div class="dash-panel-head">'
                f'<span class="dash-panel-icon">{ICONS.get(icon, icon)}</span>'
                f'<span class="dash-panel-title">{html.escape(title)}</span>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )
        body()


def _safe(value: Any) -> str:
    return html.escape(str(value))


def stat_card(label: str, value: str, icon: str, sub: str = "") -> str:
    sub_html = f'<div class="stat-sub">{sub}</div>' if sub else '<div class="stat-sub">&nbsp;</div>'
    return (
        '<div class="stat-card"><div class="stat-main">'
        f'<div class="stat-label">{_safe(label)}</div>'
        f'<div class="stat-value">{_safe(value)}</div>'
        f'{sub_html}'
        '</div>'
        f'<div class="stat-icon">{ICONS.get(icon, icon)}</div>'
        '</div>'
    )


def section_banner(text: str) -> None:
    st.markdown(f'<div class="section-banner">{_safe(text)}</div>', unsafe_allow_html=True)


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _style_fig(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    """Terapkan gaya plot seragam: grid tipis, font Inter, background transparan."""
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=16, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#111111"),
        showlegend=legend,
        legend=dict(orientation="v", x=1.02, y=1.0, xanchor="left", yanchor="top", font=dict(size=11)),
        hoverlabel=dict(font=dict(family="Inter, sans-serif", size=12)),
    )
    fig.update_xaxes(
        showline=True,
        linecolor="#111111",
        linewidth=1,
        ticks="outside",
        tickcolor="#111111",
        showgrid=False,
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        showline=True,
        linecolor="#111111",
        linewidth=1,
        ticks="",
        showgrid=True,
        gridcolor="#E3E1D2",
        gridwidth=1,
        zeroline=False,
        automargin=True,
    )
    return fig


# ---------------------------------------------------------------------
# Filter interaktif
# ---------------------------------------------------------------------
def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()

    with st.container(key="dash_filter_box"):
        st.markdown(
            f'<div class="dash-filter-title"><span class="dash-filter-icon">{ICONS["funnel"]}</span>'
            "Filter Interaktif Populasi</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns([1.25, 1.05, 1.15, 1.2])

        cat_dims = [c for c in CATEGORICAL_CANDIDATES if c in df.columns]
        for i, dim in enumerate(cat_dims[:3]):
            options = sorted(df[dim].dropna().astype(str).unique())
            chosen = cols[i].multiselect(
                FILTER_LABELS.get(dim, dim),
                options,
                default=options,
                key=f"dash_filter_{dim}",
            )
            if chosen:
                filtered = filtered[filtered[dim].astype(str).isin(chosen)]

        age_col = next((c for c in AGE_CANDIDATES if c in df.columns), None)
        if age_col is not None:
            age_num = _num(df[age_col]).dropna()
            if not age_num.empty and float(age_num.min()) < float(age_num.max()):
                lo, hi = int(np.floor(age_num.min())), int(np.ceil(age_num.max()))
                chosen_age = cols[3].slider("Rentang Usia (Age):", lo, hi, (lo, hi), key="dash_filter_age")
                filtered = filtered[_num(filtered[age_col]).between(chosen_age[0], chosen_age[1])]

    return filtered


# ---------------------------------------------------------------------
# Kartu KPI
# ---------------------------------------------------------------------
def render_kpi_row(df: pd.DataFrame) -> None:
    cards: list[str] = [stat_card("Total Pasien", f"{len(df):,}", "users")]
    if "Heart Attack Risk" in df.columns:
        risk = _num(df["Heart Attack Risk"]).dropna()
        pct = float(risk.mean() * 100) if not risk.empty else 0.0
        count = int((risk == 1).sum())
        cards.append(stat_card("Berisiko Serangan Jantung", f"{pct:.2f}%", "heart", f"↑ {count:,} pasien"))

    if "Cholesterol" in df.columns:
        chol = _num(df["Cholesterol"]).dropna()
        val = f"{chol.mean():.1f} mg/dL" if not chol.empty else "N/A"
        cards.append(stat_card("Rata-rata Kolesterol", val, "droplet"))

    if "Systolic_BP" in df.columns and "Diastolic_BP" in df.columns:
        sys_m = _num(df["Systolic_BP"]).mean()
        dia_m = _num(df["Diastolic_BP"]).mean()
        cards.append(stat_card("Rata-rata Tekanan Darah", f"{sys_m:.0f}/{dia_m:.0f} mmHg", "gauge"))
    elif "Age" in df.columns:
        cards.append(stat_card("Rata-rata Usia", f"{_num(df['Age']).mean():.1f} thn", "calendar"))

    parts = []
    for col, label in [("Diabetes", "Diabetes"), ("Obesity", "Obesitas"), ("Smoking", "Merokok")]:
        if col in df.columns:
            parts.append(f"{label} {_num(df[col]).mean() * 100:.0f}%")
    if parts:
        main = f"Merokok {_num(df['Smoking']).mean() * 100:.0f}%" if "Smoking" in df.columns else parts[0]
        others = [p for p in parts if not p.startswith("Merokok")]
        sub = ("↑ " + " | ".join(others)) if others else "Gaya hidup & komorbiditas"
        cards.append(stat_card("Faktor Risiko Utama", main, "cigarette", sub))

    st.markdown(f'<div class="stat-row">{"".join(cards)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Chart builder
# ---------------------------------------------------------------------
def fig_risk_donut(df: pd.DataFrame) -> go.Figure | None:
    if "Heart Attack Risk" not in df.columns:
        return None
    labels = df["Heart Attack Risk"].map(RISK_LABEL).fillna(df["Heart Attack Risk"].astype(str))
    counts = labels.value_counts().reset_index()
    counts.columns = ["Status", "Jumlah"]
    fig = go.Figure(
        go.Pie(
            labels=counts["Status"],
            values=counts["Jumlah"],
            hole=0.55,
            sort=False,
            direction="clockwise",
            marker=dict(colors=[RISK_COLOR.get(s, "#999999") for s in counts["Status"]], line=dict(color="#FFFFFF", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextfont=dict(color="#FFFFFF", size=15, family="Inter, sans-serif"),
            hovertemplate="%{label}<br>%{value:,} pasien (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        # Legenda diletakkan horizontal di bawah donat supaya donat tetap
        # besar dan tidak bertabrakan di panel sempit (mobile).
        margin=dict(l=12, r=12, t=12, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#111111"),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.04, yanchor="top", font=dict(size=12)),
    )
    return fig


def biomarker_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for param in ["Cholesterol", "Systolic_BP", "BMI"]:
        if param not in df.columns or param not in CLINICAL_CUTOFFS:
            continue
        cfg = CLINICAL_CUTOFFS[param]
        series = _num(df[param]).dropna()
        if series.empty:
            continue
        cats = pd.cut(
            series,
            bins=cfg["bins"],
            labels=CAT_ORDER,
            right=cfg.get("right", True),
        )
        vc = cats.value_counts(sort=False)
        for cat, cnt in vc.items():
            rows.append(
                {
                    "Parameter": PARAM_LABEL.get(param, param),
                    "Kategori": str(cat),
                    "Persentase (%)": round(float(cnt) / len(series) * 100, 1),
                }
            )
    return pd.DataFrame(rows)


def fig_biomarker(df: pd.DataFrame) -> go.Figure | None:
    data = biomarker_distribution(df)
    if data.empty:
        return None

    fig = px.bar(
        data,
        x="Parameter",
        y="Persentase (%)",
        color="Kategori",
        barmode="stack",
        text="Persentase (%)",
        category_orders={"Kategori": CAT_ORDER},
        color_discrete_map=CAT_COLOR,
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="inside", insidetextfont=dict(color="#FFFFFF", size=12))
    fig.update_layout(bargap=0.45, bargroupgap=0.05)
    fig.update_yaxes(title=None, range=[0, 106], dtick=20, automargin=True)
    fig.update_xaxes(title=None, automargin=True)
    fig = _style_fig(fig, height=320)
    fig.update_layout(
        margin=dict(l=12, r=96, t=16, b=14),
        legend=dict(title=None, orientation="v", x=1.02, y=1.0, xanchor="left", yanchor="top",
                    font=dict(size=11), itemsizing="constant"),
    )
    return fig


def fig_continent(df: pd.DataFrame) -> go.Figure | None:
    if "Heart Attack Risk" not in df.columns or "Continent" not in df.columns:
        return None
    grp = (
        df.assign(_risk=_num(df["Heart Attack Risk"]))
        .groupby("Continent", dropna=True)["_risk"]
        .agg(["mean", "count"])
        .reset_index()
    )
    grp["Prevalensi"] = (grp["mean"] * 100).round(1)
    grp = grp.sort_values("Prevalensi", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=grp["Continent"],
            y=grp["Prevalensi"],
            marker=dict(color=[CONTINENT_COLORS.get(c, "#F2653C") for c in grp["Continent"]], line=dict(color="#111111", width=0.5)),
            text=[f"{v:.1f}%" for v in grp["Prevalensi"]],
            textposition="outside",
            textfont=dict(size=11, color="#111111"),
            hovertemplate="%{x}<br>Prevalensi risiko: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_yaxes(title=None, range=[0, 108], dtick=20, automargin=True)
    fig.update_xaxes(title=None, automargin=True)
    return _style_fig(fig, height=320, legend=False)


def fig_cholesterol_box(df: pd.DataFrame) -> go.Figure | None:
    if "Heart Attack Risk" not in df.columns or "Cholesterol" not in df.columns:
        return None
    box_df = df[["Cholesterol", "Heart Attack Risk"]].dropna().copy()
    box_df["Status"] = box_df["Heart Attack Risk"].map(RISK_LABEL).fillna(box_df["Heart Attack Risk"].astype(str))
    fig = px.box(box_df, x="Status", y="Cholesterol", color="Status", color_discrete_map=RISK_COLOR, points=False)
    fig.update_traces(line=dict(width=2), boxmean=False)
    fig.update_traces(selector=dict(name=RISK_LABEL[0]), fillcolor="rgba(46,125,219,0.18)")
    fig.update_traces(selector=dict(name=RISK_LABEL[1]), fillcolor="rgba(242,116,59,0.18)")
    fig.update_yaxes(title=None, automargin=True)
    fig.update_xaxes(title=None, automargin=True)
    fig = _style_fig(fig, height=320)
    fig.update_layout(
        margin=dict(l=14, r=14, t=16, b=54),
        legend=dict(title=None, orientation="h", x=0.5, xanchor="center", y=-0.16, yanchor="top", font=dict(size=11)),
    )
    return fig


def fig_lifestyle(df: pd.DataFrame) -> go.Figure | None:
    if "Heart Attack Risk" not in df.columns:
        return None

    factors = [
        ("Family History", "Riwayat Keluarga"),
        ("Smoking", "Merokok"),
        ("Exercise Hours Per Week", "Olahraga Rutin"),
        ("Diet", "Diet Sehat"),
        ("Obesity", "Obesitas"),
        ("Stress Level", "Stres Tinggi"),
    ]
    rows: list[dict[str, Any]] = []
    for col, label in factors:
        if col not in df.columns:
            continue
        tmp = df[[col, "Heart Attack Risk"]].copy()
        tmp["_risk"] = _num(tmp["Heart Attack Risk"])
        if col == "Stress Level":
            med = _num(tmp[col]).median()
            tmp["_cond"] = np.where(_num(tmp[col]) > med, "Ya", "Tidak")
        elif col == "Exercise Hours Per Week":
            med = _num(tmp[col]).median()
            tmp["_cond"] = np.where(_num(tmp[col]) >= med, "Ya", "Tidak")
        elif col == "Diet":
            tmp["_cond"] = np.where(tmp[col].astype(str).str.lower() == "healthy", "Ya", "Tidak")
        else:
            tmp["_cond"] = tmp[col].map({1: "Ya", 0: "Tidak", True: "Ya", False: "Tidak"}).fillna(tmp[col].astype(str))
        tmp = tmp.dropna(subset=["_risk"])
        for cond in ["Ya", "Tidak"]:
            sub = tmp[tmp["_cond"] == cond]["_risk"]
            if sub.empty:
                continue
            rows.append({"Faktor": label, "Kondisi": cond, "Prevalensi (%)": round(float(sub.mean() * 100), 1)})

    if not rows:
        return None

    data = pd.DataFrame(rows)
    order = [label for _, label in factors if label in set(data["Faktor"])]
    fig = go.Figure()
    for cond, color in [("Tidak", "#E0473C"), ("Ya", RISK_BLUE)]:
        sub = data[data["Kondisi"] == cond]
        fig.add_trace(
            go.Bar(
                y=sub["Faktor"],
                x=sub["Prevalensi (%)"],
                name=cond,
                orientation="h",
                marker=dict(color=color),
                text=[f"{v:.1f}" for v in sub["Prevalensi (%)"]],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate="%{y} — " + cond + ": %{x:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.12)
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(order)), title=None, automargin=True)
    fig.update_xaxes(title=None, range=[0, 108], dtick=25, automargin=True)
    fig = _style_fig(fig, height=350)
    fig.update_layout(
        margin=dict(l=14, r=18, t=34, b=14),
        legend=dict(title=None, orientation="h", x=0.5, xanchor="center", y=1.02, yanchor="bottom", font=dict(size=11)),
    )
    return fig


def fig_corr_heatmap(df: pd.DataFrame) -> go.Figure | None:
    mapping = [
        ("Age", "Usia"),
        ("Cholesterol", "Kolesterol"),
        ("Systolic_BP", "Tekanan Darah"),
        ("BMI", "BMI"),
        ("Smoking", "Merokok"),
        ("Exercise Hours Per Week", "Olahraga"),
        ("Diet", "Diet Sehat"),
    ]
    cols = [(c, label) for c, label in mapping if c in df.columns]
    if len(cols) < 2:
        return None

    frame = pd.DataFrame({label: _num(df[c]) for c, label in cols})
    # Kolom kategorik/ordinal diubah ke kode angka agar bisa dikorelasikan.
    for c, label in cols:
        if frame[label].isna().all():
            frame[label] = pd.factorize(df[c])[0]

    corr = frame.corr().round(2)
    labels = list(corr.columns)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#1E4FA8"], [0.5, "#FFFFFF"], [1.0, "#A81C1C"]],
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=10),
            colorbar=dict(
                title=None,
                thickness=12,
                len=0.95,
                tickvals=[0, 0.5, 1],
                ticktext=["0.0", "0.5", "1.0"],
                outlinewidth=0,
            ),
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
            xgap=1,
            ygap=1,
        )
    )
    fig.update_yaxes(autorange="reversed", title=None, tickfont=dict(size=10), showgrid=False, showline=False, automargin=True)
    fig.update_xaxes(title=None, tickangle=-45, tickfont=dict(size=9), showgrid=False, showline=False, automargin=True)
    fig = _style_fig(fig, height=350, legend=False)
    fig.update_layout(margin=dict(l=76, r=18, t=14, b=66))
    return fig


# ---------------------------------------------------------------------
# Dashboard utama
# ---------------------------------------------------------------------
def render_dashboard(df: pd.DataFrame) -> None:
    section_banner("DASHBOARD RINGKASAN KLINIS")

    filtered = render_filters(df)
    if filtered.empty:
        st.warning("Tidak ada data pasien yang cocok dengan kombinasi filter saat ini.")
        return

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    render_kpi_row(filtered)

    # Baris 1: Donut proporsi risiko & profil biomarker
    c1, c2 = st.columns([1, 1.32])
    with c1:
        def _donut_body() -> None:
            fig = fig_risk_donut(filtered)
            if fig is None:
                st.info("Kolom `Heart Attack Risk` tidak tersedia pada dataset ini.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("bars", "Proporsi Risiko Serangan Jantung", _donut_body, "risk_donut")

    with c2:
        def _bio_body() -> None:
            fig = fig_biomarker(filtered)
            if fig is None:
                st.info("Kolom biomarker klinis (Cholesterol / Systolic_BP / BMI) tidak tersedia.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("dna", "Profil Kategori Risiko Klinis: Biomarker (%)", _bio_body, "biomarker")

    # Baris 2: Continent & Boxplot kolesterol
    c3, c4 = st.columns(2)
    with c3:
        def _cont_body() -> None:
            fig = fig_continent(filtered)
            if fig is None:
                st.info("Kolom `Continent` / `Heart Attack Risk` tidak tersedia.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("line", "Tingkat Risiko Serangan Jantung menurut Continent", _cont_body, "continent")

    with c4:
        def _box_body() -> None:
            fig = fig_cholesterol_box(filtered)
            if fig is None:
                st.info("Kolom `Cholesterol` / `Heart Attack Risk` tidak tersedia.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("line", "Sebaran Kolesterol berdasarkan Status Risiko", _box_body, "chol_box")

    # Baris 3: Faktor gaya hidup & heatmap korelasi
    c5, c6 = st.columns(2)
    with c5:
        def _life_body() -> None:
            fig = fig_lifestyle(filtered)
            if fig is None:
                st.info("Kolom faktor gaya hidup tidak tersedia pada dataset ini.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("line", "Prevalensi Serangan Jantung per Faktor Gaya Hidup & Riwayat", _life_body, "lifestyle")

    with c6:
        def _heat_body() -> None:
            fig = fig_corr_heatmap(filtered)
            if fig is None:
                st.info("Minimal dua kolom numerik diperlukan untuk heatmap korelasi.")
            else:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        panel("line", "Heatmap Korelasi Parameter Klinis & Gaya Hidup", _heat_body, "heatmap")
