
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import warnings
warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Early Air Quality Warning System — Indonesia PM2.5",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size:2.2rem; font-weight:900; color:#1a1a2e;
        text-align:center; padding:0.5rem 0;
        border-bottom: 3px solid #e63946; margin-bottom:1rem;
    }
    .kpi-card {
        background:linear-gradient(135deg,#1a1a2e,#16213e);
        border-radius:12px; padding:1rem 1.5rem; color:white;
        text-align:center; margin:0.3rem;
    }
    .kpi-value { font-size:2rem; font-weight:700; }
    .kpi-label { font-size:0.85rem; opacity:0.8; }
    .section-header {
        font-size:1.2rem; font-weight:700; color:#1a1a2e;
        border-left:5px solid #e63946; padding-left:0.7rem;
        margin:1rem 0 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("indonesia_air_quality_2014_2025.csv")
    df["Date"]  = pd.to_datetime(df["Date"])
    df["Year"]  = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    region_monthly = (
        df.groupby(["State", "Date"])
          .agg(
              PM25_mean=("PM2.5 (ug/m3)", "mean"),
              PM25_max =("PM2.5 (ug/m3)", "max"),
              PM10_mean=("PM10 (ug/m3)",  "mean"),
              AQI_mean =("AQI",            "mean"),
              NO2_mean =("NO2 (ug/m3)",    "mean"),
              CO_mean  =("CO (mg/m3)",     "mean"),
          ).reset_index()
    )
    region_monthly["Year"]  = region_monthly["Date"].dt.year
    region_monthly["Month"] = region_monthly["Date"].dt.month
    return df, region_monthly

@st.cache_data
def load_geojson():
    with open("output/provinsi_with_id.json") as f:
        return json.load(f)

@st.cache_data
def load_forecast():
    return pd.read_csv("output/hybrid_forecast_2026.csv", parse_dates=["Date"])

df, region_monthly = load_data()
geojson_prov       = load_geojson()
df_forecast        = load_forecast()

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
REGION_TO_PROV = {
    "Jakarta (DKI)":        ["DKI Jakarta"],
    "West Java":            ["Jawa Barat", "Banten"],
    "Central Java":         ["Jawa Tengah", "Daerah Istimewa Yogyakarta"],
    "East Java":            ["Jawa Timur"],
    "Sumatra":              ["Sumatera Utara","Sumatera Barat","Sumatera Selatan",
                             "Riau","Jambi","Bengkulu","Lampung",
                             "Kepulauan Bangka Belitung","Kepulauan Riau","Aceh"],
    "Kalimantan (Borneo)":  ["Kalimantan Barat","Kalimantan Tengah",
                             "Kalimantan Selatan","Kalimantan Timur","Kalimantan Utara"],
    "Sulawesi":             ["Sulawesi Utara","Sulawesi Tengah","Sulawesi Selatan",
                             "Sulawesi Tenggara","Gorontalo","Sulawesi Barat"],
    "Bali & Nusa Tenggara": ["Bali","Nusa Tenggara Barat","Nusa Tenggara Timur"],
    "Papua & Maluku":       ["Papua","Papua Barat","Papua Barat Daya",
                             "Papua Pegunungan","Papua Selatan","Papua Tengah",
                             "Maluku","Maluku Utara"],
}
PROV_TO_REGION = {p: r for r, provs in REGION_TO_PROV.items() for p in provs}
ALL_PROVINCES  = [f["id"] for f in geojson_prov["features"]]

WARNING_COLORS = {"AMAN": "#2a9d8f", "WASPADA": "#f4a261", "BAHAYA": "#e63946"}
REGION_COLORS  = {
    "Bali & Nusa Tenggara": "#1982c4", "Central Java": "#6a4c93",
    "East Java":            "#8ac926", "Jakarta (DKI)": "#e63946",
    "Kalimantan (Borneo)":  "#f4a261", "Papua & Maluku": "#2a9d8f",
    "Sulawesi":             "#457b9d", "Sumatra": "#e9c46a",
    "West Java":            "#ff595e",
}
MODEL_METRICS = {
    "Bali & Nusa Tenggara": {"RMSE": "5.43",  "MAE": "4.01"},
    "Central Java":         {"RMSE": "3.72",  "MAE": "2.58"},
    "East Java":            {"RMSE": "4.27",  "MAE": "3.59"},
    "Jakarta (DKI)":        {"RMSE": "5.87",  "MAE": "4.60"},
    "Kalimantan (Borneo)":  {"RMSE": "28.02", "MAE": "16.61"},
    "Papua & Maluku":       {"RMSE": "18.18", "MAE": "9.73"},
    "Sulawesi":             {"RMSE": "4.81",  "MAE": "3.83"},
    "Sumatra":              {"RMSE": "25.99", "MAE": "13.39"},
    "West Java":            {"RMSE": "4.29",  "MAE": "3.31"},
}
MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

def get_warning_level(pm25):
    if pm25 <= 15:   return "AMAN"
    if pm25 <= 35.4: return "WASPADA"
    return "BAHAYA"

def pm25_to_color(val):
    """Returns hex color based on PM2.5 value."""
    if val is None or np.isnan(val): return "#cccccc"
    if val <= 12:   return "#2a9d8f"
    if val <= 15:   return "#8ac926"
    if val <= 35.4: return "#e9c46a"
    if val <= 55.4: return "#f4a261"
    if val <= 150:  return "#e63946"
    return "#9b2226"

# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Flag_of_Indonesia.svg/320px-Flag_of_Indonesia.svg.png",
        width=180,
    )
    st.markdown("## 🌫️ Early Air Quality Warning System")
    st.markdown("**Berbasis Hybrid SARIMA-LSTM**")
    st.markdown("---")
    page = st.radio("📌 Navigasi", [
        "🗺️ Dashboard Utama",
        "📊 Analisis Temporal",
        "🤖 Prediksi SARIMA-LSTM",
        "🚨 Early Warning",
        "📋 Tabel Data",
    ])
    st.markdown("---")
    selected_year   = st.slider("📅 Tahun", 2014, 2025, 2024)
    selected_month  = st.select_slider(
        "📆 Bulan",
        options=list(range(1, 13)),
        format_func=lambda m: MONTH_LABELS[m-1],
        value=1,
    )
    selected_region = st.multiselect(
        "🗺️ Filter Region",
        sorted(df["State"].unique()),
        default=sorted(df["State"].unique()),
    )
    st.markdown("---")
    st.caption("📦 Data: Indonesia Air Quality 2014–2025")
    st.caption("🔬 Model: Seasonal Naive / Holt-Winters + Residual Correction")
    st.caption("📐 WHO Standard: 15 µg/m³ (annual)")

# ════════════════════════════════════════════════════════════════════════════
# HELPER: build province dataframe
# ════════════════════════════════════════════════════════════════════════════
def build_prov_df(year, month):
    sub = region_monthly[
        (region_monthly["Year"] == year) & (region_monthly["Month"] == month)
    ]
    rows = []
    for prov in ALL_PROVINCES:
        region = PROV_TO_REGION.get(prov)
        if region:
            row = sub[sub["State"] == region]
            pm25 = round(float(row["PM25_mean"].iloc[0]), 2) if not row.empty else None
            aqi  = round(float(row["AQI_mean"].iloc[0]),  1) if not row.empty else None
        else:
            pm25, aqi, region = None, None, "–"
        rows.append({
            "Provinsi": prov, "Region": region,
            "PM25": pm25, "AQI": aqi,
            "Status": get_warning_level(pm25) if pm25 is not None else "N/A",
        })
    return pd.DataFrame(rows)

# ════════════════════════════════════════════════════════════════════════════
# HELPER: Choroplethmapbox — peta Indonesia tampil penuh, tidak reset
# ════════════════════════════════════════════════════════════════════════════
def make_mapbox_choropleth(prov_df, title=""):
    df_map = prov_df.dropna(subset=["PM25"]).copy()
    df_map["text"] = (
        "<b>" + df_map["Provinsi"] + "</b><br>" +
        "PM2.5: " + df_map["PM25"].astype(str) + " µg/m³<br>" +
        "AQI: "   + df_map["AQI"].astype(str)  + "<br>" +
        "Region: "+ df_map["Region"]            + "<br>" +
        "Status: "+ df_map["Status"]
    )

    fig = go.Figure(go.Choroplethmapbox(
        geojson=geojson_prov,
        locations=df_map["Provinsi"],
        z=df_map["PM25"],
        colorscale=[
            [0.00, "#2a9d8f"],
            [0.15, "#8ac926"],
            [0.44, "#e9c46a"],
            [0.69, "#f4a261"],
            [0.88, "#e63946"],
            [1.00, "#9b2226"],
        ],
        zmin=0,
        zmax=80,
        marker_opacity=0.8,
        marker_line_width=0.5,
        marker_line_color="#555",
        text=df_map["text"],
        hovertemplate="%{text}<extra></extra>",
        colorbar=dict(
            title="PM2.5<br>(µg/m³)",
            tickvals=[0, 12, 15, 35.4, 55.4, 80],
            ticktext=["0","12 Good","15 WHO","35 Moderate","55 Poor","≥80 Severe"],
            thickness=14,
            len=0.75,
            x=1.01,
        ),
    ))

    fig.update_layout(
        mapbox=dict(
            style="carto-positron",   # tidak butuh token Mapbox
            center=dict(lat=-2.5, lon=118.0),
            zoom=3.8,
        ),
        margin=dict(l=0, r=0, t=35, b=0),
        height=480,
        title=dict(text=title, font=dict(size=13)),
        paper_bgcolor="white",
    )
    return fig

# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Dashboard Utama
# ════════════════════════════════════════════════════════════════════════════
if page == "🗺️ Dashboard Utama":
    st.markdown(
        '<div class="main-header">🌫️ Early Air Quality Warning System — PM2.5 Indonesia</div>',
        unsafe_allow_html=True,
    )

    period_data = region_monthly[
        (region_monthly["Year"] == selected_year) &
        (region_monthly["Month"] == selected_month)
    ]
    if selected_region:
        period_data = period_data[period_data["State"].isin(selected_region)]

    avg_pm25  = period_data["PM25_mean"].mean() if not period_data.empty else 0.0
    max_pm25  = period_data["PM25_mean"].max()  if not period_data.empty else 0.0
    n_who_exc = int((period_data["PM25_mean"] > 15).sum())
    n_danger  = int((period_data["PM25_mean"] > 35.4).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="kpi-card"><div class="kpi-value">{avg_pm25:.1f}</div><div class="kpi-label">Rata-rata PM2.5 (µg/m³)</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#e63946">{max_pm25:.1f}</div><div class="kpi-label">PM2.5 Tertinggi (µg/m³)</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#f4a261">{n_who_exc}</div><div class="kpi-label">Region Melebihi WHO 15µg</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#e63946">{n_danger}</div><div class="kpi-label">Region Kategori Moderate+</div></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="section-header">🗺️ Peta PM2.5 per Provinsi — {MONTH_LABELS[selected_month-1]} {selected_year}</div>',
        unsafe_allow_html=True,
    )

    map_col, card_col = st.columns([3, 1])

    with map_col:
        prov_df = build_prov_df(selected_year, selected_month)
        fig_map = make_mapbox_choropleth(
            prov_df,
            title=f"Konsentrasi PM2.5 — {MONTH_LABELS[selected_month-1]} {selected_year}"
        )
        st.plotly_chart(fig_map, use_container_width=True, key="main_choropleth")

    with card_col:
        st.markdown("**📍 Status per Region**")
        region_status = (
            prov_df.dropna(subset=["PM25"])
            .groupby("Region", as_index=False)["PM25"].mean()
            .sort_values("PM25", ascending=False)
        )
        for _, row in region_status.iterrows():
            if row["Region"] == "–": continue
            status = get_warning_level(row["PM25"])
            color  = WARNING_COLORS[status]
            icon   = "🔴" if status=="BAHAYA" else "🟡" if status=="WASPADA" else "🟢"
            st.markdown(
                f'<div style="background:{color}18;border-left:4px solid {color};border-radius:6px;padding:6px 10px;margin:4px 0;font-size:0.82rem">{icon} <b>{row["Region"]}</b><br><span style="color:{color};font-weight:700">{row["PM25"]:.1f} µg/m³ — {status}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-header">📊 PM2.5 per Region</div>', unsafe_allow_html=True)
    if not period_data.empty:
        period_sorted = period_data.sort_values("PM25_mean", ascending=True)
        fig_bar = go.Figure(go.Bar(
            x=period_sorted["PM25_mean"], y=period_sorted["State"],
            orientation="h",
            marker_color=[WARNING_COLORS[get_warning_level(v)] for v in period_sorted["PM25_mean"]],
            text=[f"{v:.1f}" for v in period_sorted["PM25_mean"]], textposition="outside",
        ))
        fig_bar.add_vline(x=15,   line_dash="dot", line_color="orange",
                          annotation_text="WHO 15µg/m³",   annotation_position="top right")
        fig_bar.add_vline(x=35.4, line_dash="dot", line_color="red",
                          annotation_text="Moderate 35.4", annotation_position="top right")
        fig_bar.update_layout(
            xaxis_title="PM2.5 (µg/m³)", yaxis_title="",
            height=320, margin=dict(l=10, r=60, t=20, b=10),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        fig_bar.update_xaxes(gridcolor="#eee")
        st.plotly_chart(fig_bar, use_container_width=True, key="bar_region")

# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Analisis Temporal
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analisis Temporal":
    st.markdown('<div class="main-header">📊 Analisis Temporal PM2.5</div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["📈 Tren Historis", "🌡️ Heatmap Musiman"])

    with tab1:
        fig_ts = go.Figure()
        for region in (selected_region or sorted(df["State"].unique())):
            sub = region_monthly[region_monthly["State"] == region].sort_values("Date")
            fig_ts.add_trace(go.Scatter(
                x=sub["Date"], y=sub["PM25_mean"], name=region,
                line=dict(color=REGION_COLORS.get(region,"#888"), width=1.8),
                mode="lines", opacity=0.85,
            ))
        fig_ts.add_hline(y=15,   line_dash="dot", line_color="orange", annotation_text="WHO 15µg/m³")
        fig_ts.add_hline(y=35.4, line_dash="dot", line_color="red",    annotation_text="Moderate 35.4µg")
        fig_ts.update_layout(
            title="Tren PM2.5 Bulanan (2014–2025)",
            xaxis_title="Tanggal", yaxis_title="PM2.5 (µg/m³)",
            height=450, hovermode="x unified",
            plot_bgcolor="white", paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        fig_ts.update_xaxes(gridcolor="#eee")
        fig_ts.update_yaxes(gridcolor="#eee")
        st.plotly_chart(fig_ts, use_container_width=True)

    with tab2:
        region_sel_heat = st.selectbox("Pilih Region:", sorted(df["State"].unique()))
        heat_data = (
            region_monthly[region_monthly["State"] == region_sel_heat]
            .pivot_table(values="PM25_mean", index="Month", columns="Year", aggfunc="mean")
        )
        fig_heat = px.imshow(
            heat_data, color_continuous_scale="RdYlGn_r",
            labels=dict(color="PM2.5 (µg/m³)"), aspect="auto",
            zmin=0, zmax=heat_data.values.max(),
        )
        fig_heat.update_yaxes(tickvals=list(range(1,13)), ticktext=MONTH_LABELS)
        fig_heat.update_layout(title=f"Heatmap PM2.5 — {region_sel_heat}", height=400)
        st.plotly_chart(fig_heat, use_container_width=True)

        seasonal = (
            region_monthly[region_monthly["State"] == region_sel_heat]
            .groupby("Month")["PM25_mean"].mean()
        )
        fig_sea = go.Figure(go.Bar(
            x=[MONTH_LABELS[i-1] for i in seasonal.index],
            y=seasonal.values,
            marker_color=["#e63946" if v>35.4 else "#f4a261" if v>15 else "#2a9d8f" for v in seasonal.values],
        ))
        fig_sea.add_hline(y=15, line_dash="dot", line_color="orange", annotation_text="WHO 15µg")
        fig_sea.update_layout(
            title=f"Rata-rata PM2.5 per Bulan — {region_sel_heat}",
            xaxis_title="Bulan", yaxis_title="PM2.5 (µg/m³)",
            height=300, plot_bgcolor="white",
        )
        st.plotly_chart(fig_sea, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Prediksi SARIMA-LSTM
# ════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Prediksi SARIMA-LSTM":
    st.markdown('<div class="main-header">🤖 Prediksi Hybrid SARIMA-LSTM PM2.5</div>', unsafe_allow_html=True)

    region_pred = st.selectbox("Pilih Region:", sorted(df["State"].unique()))
    hist  = region_monthly[region_monthly["State"] == region_pred].sort_values("Date")
    fcast = df_forecast[df_forecast["State"] == region_pred].sort_values("Date")

    col1, col2 = st.columns([2, 1])
    with col1:
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(
            x=hist["Date"], y=hist["PM25_mean"],
            name="Historis 2014–2025", line=dict(color="#adb5bd", width=1.5),
        ))
        fig_pred.add_trace(go.Scatter(
            x=fcast["Date"], y=fcast["PM25_sarima"],
            name="SARIMA / Seasonal Naive", line=dict(color="#457b9d", width=2, dash="dash"),
        ))
        fig_pred.add_trace(go.Scatter(
            x=fcast["Date"], y=fcast["PM25_forecast"],
            name="Hybrid SARIMA-LSTM", line=dict(color="#e63946", width=2.5),
            mode="lines+markers", marker=dict(size=5),
        ))
        fig_pred.add_hline(y=15,   line_dash="dot", line_color="orange", annotation_text="WHO 15µg/m³")
        fig_pred.add_hline(y=35.4, line_dash="dot", line_color="red",    annotation_text="Moderate")
        if not fcast.empty:
            fig_pred.add_vrect(
                x0=fcast["Date"].min(), x1=fcast["Date"].max(),
                fillcolor="#e63946", opacity=0.05,
                annotation_text="Forecast 2026–27", annotation_position="top left",
            )
        fig_pred.update_layout(
            title=f"Forecast PM2.5 — {region_pred}",
            xaxis_title="Tanggal", yaxis_title="PM2.5 (µg/m³)",
            height=430, hovermode="x unified", plot_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        fig_pred.update_xaxes(gridcolor="#eee")
        fig_pred.update_yaxes(gridcolor="#eee")
        st.plotly_chart(fig_pred, use_container_width=True)

    with col2:
        st.markdown("### 📋 Tabel Forecast")
        if not fcast.empty:
            fcast_disp = fcast[["Date","PM25_sarima","PM25_forecast"]].copy()
            fcast_disp.columns = ["Tanggal","SARIMA","Hybrid"]
            fcast_disp["Tanggal"] = fcast_disp["Tanggal"].dt.strftime("%b %Y")
            fcast_disp["Status"]  = fcast_disp["Hybrid"].apply(get_warning_level)
            st.dataframe(fcast_disp, use_container_width=True, hide_index=True)
        st.markdown("### 📐 Model Metrics")
        m = MODEL_METRICS.get(region_pred, {})
        st.metric("RMSE (Test 2024–25)", m.get("RMSE","–"))
        st.metric("MAE  (Test 2024–25)", m.get("MAE", "–"))

# ════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Early Warning
# ════════════════════════════════════════════════════════════════════════════
elif page == "🚨 Early Warning":
    st.markdown('<div class="main-header">🚨 Early Air Quality Warning System</div>', unsafe_allow_html=True)

    st.markdown("### 🔮 Status Forecast PM2.5 2026 per Region")
    latest_forecast = (
        df_forecast
        .groupby("State", as_index=False)["PM25_forecast"]
        .mean()
        .rename(columns={"State": "Region", "PM25_forecast": "Avg_PM25_Forecast"})
    )
    latest_forecast["Avg_PM25_Forecast"] = latest_forecast["Avg_PM25_Forecast"].round(2)
    latest_forecast["Status"]            = latest_forecast["Avg_PM25_Forecast"].apply(get_warning_level)
    latest_forecast = latest_forecast.sort_values("Avg_PM25_Forecast", ascending=False).reset_index(drop=True)

    cols = st.columns(3)
    for i, row in latest_forecast.iterrows():
        col   = cols[i % 3]
        color = WARNING_COLORS[row["Status"]]
        icon  = "🔴" if row["Status"]=="BAHAYA" else "🟡" if row["Status"]=="WASPADA" else "🟢"
        col.markdown(f"""
        <div style="background:{color}22;border:2px solid {color};border-radius:10px;
                    padding:1rem;text-align:center;margin:0.3rem">
            <div style="font-size:1.8rem">{icon}</div>
            <div style="font-weight:700;font-size:0.9rem">{row["Region"]}</div>
            <div style="font-size:1.3rem;font-weight:900;color:{color}">
                {row["Avg_PM25_Forecast"]:.1f} µg/m³
            </div>
            <div style="font-size:0.8rem;color:{color};font-weight:700">{row["Status"]}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📏 Ambang Batas Peringatan")
    st.table(pd.DataFrame([
        {"Level": "AMAN 🟢",    "Batas PM2.5": "0–15 µg/m³",    "Keterangan": "Memenuhi standar WHO tahunan"},
        {"Level": "WASPADA 🟡", "Batas PM2.5": "15–35.4 µg/m³", "Keterangan": "Melebihi WHO, masih Satisfactory"},
        {"Level": "BAHAYA 🔴",  "Batas PM2.5": ">35.4 µg/m³",   "Keterangan": "Kategori Moderate–Severe, berbahaya"},
    ]))

    st.markdown("### 📅 Timeline Forecast PM2.5 2026–2027")
    fig_warn = px.line(
        df_forecast, x="Date", y="PM25_forecast", color="State",
        color_discrete_map=REGION_COLORS,
        title="Forecast PM2.5 (Hybrid SARIMA-LSTM)",
        labels={"PM25_forecast": "PM2.5 (µg/m³)", "Date": "Tanggal", "State": "Region"},
    )
    fig_warn.add_hline(y=15,   line_dash="dot", line_color="orange",
                       annotation_text="WHO 15µg/m³",   annotation_position="top right")
    fig_warn.add_hline(y=35.4, line_dash="dot", line_color="red",
                       annotation_text="Moderate 35.4", annotation_position="top right")
    fig_warn.update_layout(height=420, hovermode="x unified",
                           plot_bgcolor="white", paper_bgcolor="white")
    fig_warn.update_xaxes(gridcolor="#eee")
    fig_warn.update_yaxes(gridcolor="#eee")
    st.plotly_chart(fig_warn, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Tabel Data
# ════════════════════════════════════════════════════════════════════════════
elif page == "📋 Tabel Data":
    st.markdown('<div class="main-header">📋 Tabel Data Lengkap</div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["📊 Data Historis Region", "🤖 Data Forecast", "📑 Raw Dataset"])

    with tab1:
        sub = region_monthly.copy()
        if selected_region:
            sub = sub[sub["State"].isin(selected_region)]
        sub = sub[(sub["Year"] >= 2014) & (sub["Year"] <= 2025)].copy()
        sub["WHO_Exceed"] = sub["PM25_mean"].apply(lambda x: "✅ Aman" if x<=15 else "⚠️ Melebihi")
        st.dataframe(sub.sort_values(["State","Date"], ascending=[True,False]),
                     use_container_width=True, height=450)
        st.download_button("⬇️ Download CSV", sub.to_csv(index=False).encode("utf-8"),
                           "region_monthly.csv", "text/csv")

    with tab2:
        fcast_all = df_forecast.copy()
        fcast_all["Status"] = fcast_all["PM25_forecast"].apply(get_warning_level)
        st.dataframe(fcast_all.sort_values(["State","Date"]),
                     use_container_width=True, height=450)
        st.download_button("⬇️ Download Forecast CSV",
                           fcast_all.to_csv(index=False).encode("utf-8"),
                           "forecast_2026.csv", "text/csv")

    with tab3:
        year_filter = st.selectbox("Filter Tahun:", sorted(df["Year"].unique(), reverse=True))
        raw_sub = df[df["Year"] == year_filter].copy()
        if selected_region:
            raw_sub = raw_sub[raw_sub["State"].isin(selected_region)]
        st.dataframe(raw_sub.head(500), use_container_width=True, height=450)
        st.caption(f"Menampilkan {min(500, len(raw_sub))} dari {len(raw_sub)} baris")
