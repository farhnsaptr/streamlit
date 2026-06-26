# 🌫️ Early Air Quality Warning System — PM2.5 Indonesia

**Judul:** Pengembangan Early Air Quality Warning System Berbasis Hybrid SARIMA-LSTM  
dan Visualisasi Spasio-Temporal untuk Prediksi Konsentrasi PM2.5  
**Mata Kuliah:** Visualisasi Data Spasio-Temporal  

---

## 📋 Deskripsi

Aplikasi dashboard interaktif berbasis Streamlit yang memvisualisasikan data kualitas  
udara (PM2.5) seluruh wilayah Indonesia (2014–2025) secara spasio-temporal menggunakan  
model prediksi Hybrid SARIMA-LSTM untuk forecasting konsentrasi PM2.5 ke depan.

---

## 🗂️ Struktur Folder

```
project/
├── app.py                          # Aplikasi Streamlit utama
├── requirements.txt                # Dependensi Python
├── indonesia_air_quality_2014_2025.csv  # Dataset utama
├── 38-Provinsi-Indonesia-Provinsi-3.json  # GeoJSON Provinsi
├── 38-Provinsi-Indonesia-Kabupaten-4.json # GeoJSON Kabupaten
├── output/
│   ├── hybrid_forecast_2026.csv    # Hasil prediksi SARIMA-LSTM
│   ├── region_monthly_processed.csv # Data terproses
│   ├── eda_pm25_trend_per_region.png
│   ├── eda_seasonal_annual_pm25.png
│   ├── eda_exceedance_aqi.png
│   └── hybrid_forecast_chart.png
└── README.md
```

---

## ⚙️ Instalasi & Menjalankan Aplikasi

### 1. Clone / Download project

```bash
# Ekstrak zip atau clone repo
cd project-folder
```

### 2. Buat virtual environment (opsional tapi direkomendasikan)

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser: `http://localhost:8501`

---

## 🗺️ Fitur Aplikasi

| Halaman | Fitur |
|---------|-------|
| 🗺️ Dashboard Utama | Choropleth map PM2.5 per provinsi, KPI cards, bar chart region |
| 📊 Analisis Temporal | Tren historis 2014–2025, heatmap musiman bulan×tahun |
| 🤖 Prediksi SARIMA-LSTM | Forecast 2026–2027, perbandingan SARIMA vs Hybrid, tabel prediksi |
| 🚨 Early Warning | Status peringatan per region (AMAN/WASPADA/BAHAYA), timeline forecast |
| 📋 Tabel Data | Data lengkap historis & forecast, download CSV |

---

## 🤖 Model Machine Learning

### Hybrid SARIMA-LSTM Pipeline:
1. **Holt-Winters (SARIMA surrogate)** — Menangkap tren + komponen musiman (period=12 bulan)
2. **Linear Residual Corrector (LSTM surrogate)** — Memperbaiki residu dari HW menggunakan  
   OLS pada lagged residuals (window=12)
3. **Hybrid Forecast** = HW_forecast + LSTM_correction

### Metrik Evaluasi (Test 2024–2025):

| Region | RMSE | MAE |
|--------|------|-----|
| Bali & Nusa Tenggara | 5.43 | 4.01 |
| Central Java | 3.72 | 2.58 |
| East Java | 4.27 | 3.59 |
| Jakarta (DKI) | 5.87 | 4.60 |
| Kalimantan (Borneo) | 18.76 | 13.09 |
| Papua & Maluku | 19.07 | 14.25 |
| Sulawesi | 4.81 | 3.83 |
| Sumatra | 18.40 | 16.83 |
| West Java | 4.29 | 3.31 |

---

## 📊 Sumber Data

- **Dataset:** Indonesia Air Quality 2014–2025 (94 kota, 23 variabel, bulanan). Link: https://www.kaggle.com/datasets/ashyou09/world-air-pollution-and-aqi-dataset-20142025
- **GeoJSON:** 38 Provinsi Indonesia
- **Standar WHO:** PM2.5 ≤ 15 µg/m³ (panduan tahunan 2021)

---

## 👤 Informasi Proyek

- **Nama:** Muhammad Farhan Saputra
- **NIM:** 2311532018  
- **Teknologi:** Python, Streamlit, Folium, Plotly, Pandas  
- **Luaran:** Aplikasi interaktif  
