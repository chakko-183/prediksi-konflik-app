import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="Conflict Risk Intelligence | AI Forecasting",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Latar Belakang Utama Gradient Gelap */
    .stApp {
        background: radial-gradient(circle at top right, #1e1b2e 0%, #0f111a 45%, #090a0f 100%);
        color: #f1f5f9;
    }
    
    /* Styling Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #131624 0%, #0c0e17 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Header Banner Glassmorphism */
    .hero-banner {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.16) 0%, rgba(30, 41, 59, 0.45) 100%);
        border: 1px solid rgba(248, 113, 113, 0.25);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ffffff 0%, #fca5a5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin: 0;
    }

    /* Kartu KPI */
    .kpi-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 18px 20px;
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(248, 113, 113, 0.35);
    }
    .kpi-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .kpi-delta-up { color: #f87171; font-size: 0.85rem; margin-top: 4px; }
    .kpi-delta-down { color: #34d399; font-size: 0.85rem; margin-top: 4px; }
    .kpi-delta-neutral { color: #94a3b8; font-size: 0.85rem; margin-top: 4px; }

    /* Tombol Utama */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #dc2626 0%, #ea580c 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        box-shadow: 0 4px 14px rgba(220, 38, 38, 0.35);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        box-shadow: 0 6px 20px rgba(234, 88, 12, 0.55);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD MODEL RANDOM FOREST
# ==========================================
@st.cache_resource
def load_model():
    paket = joblib.load('model_prediksi_konflik.joblib')
    return paket['model'], paket['features']

model, features = load_model()

# ==========================================
# 3. SIDEBAR: PARAMETER SIMULASI
# ==========================================
with st.sidebar:
    st.markdown("### Parameter Simulasi Negara")
    st.caption("Indikator ekonomi diisi untuk tahun target (t). Riwayat konflik diisi dari tahun sebelumnya (t-1).")
    
    # Preset Skenario Lengkap (Rendah, Waspada, Tinggi, Kritis)
    skenario = st.selectbox(
        "Pilih Preset Skenario (Opsional):",
        [
            "Custom Input",
            "Stabil (Ekonomi Kuat, Minim Konflik)",
            "Waspada (Tekanan Ekonomi & Konflik Sedang)",
            "Tinggi (Konflik Bersenjata Aktif)",
            "Kritis (Eskalasi Tinggi & Inflasi Berat)"
        ]
    )
    
    if skenario == "Stabil (Ekonomi Kuat, Minim Konflik)":
        def_gdp, def_unemp, def_inf, def_deaths, def_events, def_reg = 18500.0, 4.2, 2.3, 5, 2, "Europe"
    elif skenario == "Waspada (Tekanan Ekonomi & Konflik Sedang)":
        def_gdp, def_unemp, def_inf, def_deaths, def_events, def_reg = 3200.0, 8.5, 7.8, 120, 20, "Asia"
    elif skenario == "Tinggi (Konflik Bersenjata Aktif)":
        def_gdp, def_unemp, def_inf, def_deaths, def_events, def_reg = 2200.0, 10.5, 11.0, 650, 80, "Africa"
    elif skenario == "Kritis (Eskalasi Tinggi & Inflasi Berat)":
        def_gdp, def_unemp, def_inf, def_deaths, def_events, def_reg = 1100.0, 16.4, 24.5, 6500, 550, "Middle East"
    else:
        def_gdp, def_unemp, def_inf, def_deaths, def_events, def_reg = 3500.0, 6.0, 4.5, 120, 15, "Asia"

    st.divider()
    st.markdown("**Wilayah Geografis**")
    region_list = ["Africa", "Americas", "Asia", "Europe", "Middle East"]
    region = st.selectbox("Region", region_list, index=region_list.index(def_reg))

    st.markdown("**Indikator World Bank (tahun t)**")
    gdp = st.number_input("GDP per Capita (USD)", min_value=100.0, max_value=150000.0, value=def_gdp, step=250.0)
    unemp = st.slider("Unemployment Rate (%)", min_value=0.0, max_value=50.0, value=def_unemp, step=0.1)
    inflation = st.slider("Inflation Rate (%)", min_value=-5.0, max_value=100.0, value=def_inf, step=0.2)

    st.markdown("**Historis UCDP (tahun t-1)**")
    prev_deaths = st.number_input("Korban Jiwa Tahun Lalu (jiwa)", min_value=0, max_value=500000, value=def_deaths, step=10)
    prev_events = st.number_input("Jumlah Insiden Tahun Lalu (kejadian)", min_value=0, max_value=50000, value=def_events, step=5)

    st.markdown("<br>", unsafe_allow_html=True)
    hitung_btn = st.button("Jalankan Simulasi Prediksi", icon=":material/play_arrow:")

# ==========================================
# 4. KALKULASI PREDIKSI (DENGAN INVERSE LOG)
# ==========================================
data_input = {
    'gdp_per_capita': gdp,
    'unemployment_rate': unemp,
    'inflation_rate': inflation,
    'prev_year_deaths': prev_deaths,
    'prev_year_events': prev_events,
    'region_Americas': 1 if region == 'Americas' else 0,
    'region_Asia': 1 if region == 'Asia' else 0,
    'region_Europe': 1 if region == 'Europe' else 0,
    'region_Middle East': 1 if region == 'Middle East' else 0
}

df_input = pd.DataFrame([data_input])[features]

# Kembalikan hasil prediksi dari skala log1p ke skala jumlah jiwa asli
prediksi_log = float(model.predict(df_input)[0])
prediksi_korban = max(0.0, float(np.expm1(prediksi_log)))

selisih = prediksi_korban - prev_deaths
persen_perubahan = ((selisih / prev_deaths) * 100) if prev_deaths > 0 else 0.0

# Kategorisasi Level Risiko
if prediksi_korban >= 1000:
    status_risiko = "KRITIS (High-Intensity War)"
    warna_status = "#ef4444"
elif prediksi_korban >= 100:
    status_risiko = "TINGGI (Active Armed Conflict)"
    warna_status = "#f97316"
elif prediksi_korban >= 25:
    status_risiko = "WASPADA (Minor Conflict)"
    warna_status = "#eab308"
else:
    status_risiko = "RENDAH (Relatively Stable)"
    warna_status = "#10b981"

# ==========================================
# 5. TAMPILAN UTAMA (DASHBOARD)
# ==========================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🛡️ Global Conflict Risk & Casualty Forecasting</div>
    <p class="hero-subtitle">
        Sistem Pendukung Keputusan berbasis <b>Random Forest Regressor</b> dengan integrasi data 
        <b>UCDP Georeferenced Event Dataset</b> dan indikator makroekonomi <b>World Bank</b>.
    </p>
</div>
""", unsafe_allow_html=True)

# --- BARIS 1: 4 KARTU KPI ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    delta_class = "kpi-delta-up" if selisih > 0 else ("kpi-delta-down" if selisih < 0 else "kpi-delta-neutral")
    tanda = "+" if selisih > 0 else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Estimasi Korban Tahun Target (t)</div>
        <div class="kpi-value">{prediksi_korban:,.0f} <span style="font-size:1rem;font-weight:400;">jiwa</span></div>
        <div class="{delta_class}">{tanda}{selisih:,.0f} jiwa ({tanda}{persen_perubahan:.1f}% vs t-1)</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Status Klasifikasi Risiko</div>
        <div class="kpi-value" style="font-size:1.25rem; color:{warna_status}; margin-top:6px;">{status_risiko}</div>
        <div class="kpi-delta-neutral">Wilayah: <b>{region}</b></div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    rasio_fatalitas = (prev_deaths / prev_events) if prev_events > 0 else 0
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Baseline Korban Tahun Lalu</div>
        <div class="kpi-value">{prev_deaths:,.0f} <span style="font-size:1rem;font-weight:400;">jiwa</span></div>
        <div class="kpi-delta-neutral">Dari {prev_events:,} insiden ({rasio_fatalitas:.1f} jiwa/insiden)</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Tekanan Ekonomi Makro</div>
        <div class="kpi-value">${gdp:,.0f}</div>
        <div class="kpi-delta-neutral">Pengangguran {unemp:.1f}% • Inflasi {inflation:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- BARIS 2: VISUALISASI INTERAKTIF (2 KOLOM) ---
chart_col1, chart_col2 = st.columns([1.15, 1])

with chart_col1:
    st.markdown("#### Perbandingan Korban Jiwa: t-1 vs Estimasi t")
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=["Tahun Sebelumnya (Aktual t-1)", "Tahun Target (Estimasi Model, t)"],
        y=[prev_deaths, prediksi_korban],
        text=[f"{prev_deaths:,.0f} jiwa", f"{prediksi_korban:,.0f} jiwa"],
        textposition="outside",
        marker=dict(
            color=["#3b82f6", warna_status],
            line=dict(color="rgba(255,255,255,0.2)", width=1.5)
        ),
        width=[0.45, 0.45]
    ))

    max_y = max(prev_deaths, prediksi_korban, 10) * 1.25
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30, 41, 59, 0.35)",
        font=dict(color="#e2e8f0"),
        yaxis=dict(title="Jumlah Korban Jiwa", range=[0, max_y], gridcolor="rgba(255,255,255,0.07)"),
        xaxis=dict(showgrid=False),
        margin=dict(l=20, r=20, t=30, b=20),
        height=370
    )
    st.plotly_chart(fig_bar, width="stretch")

with chart_col2:
    st.markdown("#### Faktor Penentu Utama Model (*Feature Importance*)")
    
    if hasattr(model, "feature_importances_"):
        # Gabungkan kembali bobot One-Hot Encoding region menjadi 1 fitur asli
        imp_dict = dict(zip(features, model.feature_importances_ * 100))
        bobot_region = sum(v for k, v in imp_dict.items() if k.startswith('region_'))
        
        data_imp_gabungan = [
            {'Fitur': 'Korban Tahun Lalu (t-1)', 'Bobot (%)': imp_dict.get('prev_year_deaths', 0)},
            {'Fitur': 'GDP per Capita', 'Bobot (%)': imp_dict.get('gdp_per_capita', 0)},
            {'Fitur': 'Jumlah Insiden (t-1)', 'Bobot (%)': imp_dict.get('prev_year_events', 0)},
            {'Fitur': 'Tingkat Inflasi', 'Bobot (%)': imp_dict.get('inflation_rate', 0)},
            {'Fitur': 'Tingkat Pengangguran', 'Bobot (%)': imp_dict.get('unemployment_rate', 0)},
            {'Fitur': 'Wilayah Geografis (Region)', 'Bobot (%)': bobot_region}
        ]
        
        df_imp = pd.DataFrame(data_imp_gabungan).sort_values('Bobot (%)', ascending=True)

        fig_imp = px.bar(
            df_imp,
            x='Bobot (%)',
            y='Fitur',
            orientation='h',
            text=df_imp['Bobot (%)'].apply(lambda x: f"{x:.1f}%"),
            color='Bobot (%)',
            color_continuous_scale=['#38bdf8', '#f97316', '#ef4444']
        )
        fig_imp.update_traces(textposition='outside')
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(30, 41, 59, 0.35)",
            font=dict(color="#e2e8f0"),
            coloraxis_showscale=False,
            xaxis=dict(title="Kontribusi Pengaruh (%)", range=[0, df_imp['Bobot (%)'].max() * 1.2], gridcolor="rgba(255,255,255,0.07)"),
            yaxis=dict(title="", showgrid=False),
            margin=dict(l=10, r=30, t=30, b=20),
            height=370
        )
        st.plotly_chart(fig_imp, width="stretch")

# --- BARIS 3: GAUGE METER & RINGKASAN INPUT ---
st.divider()
g_col1, g_col2 = st.columns([1, 1.3])

with g_col1:
    st.markdown("#### Indeks Intensitas Eskalasi")
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediksi_korban,
        number={'suffix': " jiwa", 'font': {'size': 28, 'color': '#f8fafc'}},
        gauge={
            'axis': {'range': [0, max(2000, prediksi_korban * 1.2)], 'tickcolor': "#94a3b8"},
            'bar': {'color': warna_status},
            'bgcolor': "rgba(30, 41, 59, 0.5)",
            'steps': [
                {'range': [0, 25], 'color': "rgba(16, 185, 129, 0.25)"},
                {'range': [25, 100], 'color': "rgba(234, 179, 8, 0.25)"},
                {'range': [100, 1000], 'color': "rgba(249, 115, 22, 0.25)"},
                {'range': [1000, max(2000, prediksi_korban * 1.2)], 'color': "rgba(239, 68, 68, 0.25)"}
            ]
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=20, r=20, t=20, b=20),
        height=250
    )
    st.plotly_chart(fig_gauge, width="stretch")

with g_col2:
    st.markdown("#### Ringkasan Vektor Fitur (*Model Input*)")
    st.caption("Data aktual yang dikirimkan ke dalam model `RandomForestRegressor`:")
    st.dataframe(df_input, width="stretch", hide_index=True)

# --- BARIS 4: REKOMENDASI KEBIJAKAN & TINDAK LANJUT (PRESCRIPTIVE DSS) ---
st.divider()
st.markdown("#### Rekomendasi Kebijakan & Protokol Tindak Lanjut")

if prediksi_korban >= 1000:
    rekomendasi_judul = "PROTOKOL DARURAT: Eskalasi Perang Intensitas Tinggi"
    rekomendasi_list = [
        "<b>Kemanusiaan:</b> Aktivasi koridor bantuan darurat (pangan, medis, dan evakuasi warga sipil) secara masif.",
        "<b>Diplomasi & Keamanan:</b> Intervensi diplomatik tingkat tinggi dan dorongan gencatan senjata multilateral.",
        "<b>Ekonomi Darurat:</b> Pengamanan rantai pasok logistik dasar dan stabilisasi mata uang untuk mencegah kolaps ekonomi."
    ]
elif prediksi_korban >= 100:
    rekomendasi_judul = "PROTOKOL INTERVENSI AKTIF: Pemutusan Siklus Konflik (Conflict Trap)"
    rekomendasi_list = [
        "<b>Resolusi Konflik:</b> Intensifkan mediasi dengan aktor bersenjata untuk menekan frekuensi insiden tahun berjalan.",
        "<b>Stabilitas Makro:</b> Fokuskan anggaran pada jaring pengaman sosial guna meredam dampak inflasi dan pengangguran.",
        "<b>Kesiapsiagaan:</b> Siapkan kapasitas rumah sakit dan logistik pengungsian di wilayah episentrum konflik."
    ]
elif prediksi_korban >= 25:
    rekomendasi_judul = "PROTOKOL PENCEGAHAN DINI: Mitigasi Tekanan Ekonomi & Gesekan Sosial"
    rekomendasi_list = [
        "<b>Intervensi Ekonomi:</b> Luncurkan program padat karya untuk menekan pengangguran serta kontrol harga komoditas pokok.",
        "<b>Dialog Lokal:</b> Perkuat rekonsiliasi tingkat komunitas sebelum gesekan bersenjata berkembang menjadi konflik terbuka.",
        "<b>Pemantauan Ketat:</b> Lakukan evaluasi indikator keamanan per kuartal pada wilayah dengan rasio fatalitas tinggi."
    ]
else:
    rekomendasi_judul = "PROTOKOL PEMANTAUAN RUTIN: Pemeliharaan Stabilitas Struktural"
    rekomendasi_list = [
        "<b>Ketahanan Ekonomi:</b> Pertahankan pertumbuhan GDP per kapita dan jaga inflasi tetap terkendali sebagai penyangga stabilitas.",
        "<b>Deteksi Dini:</b> Pantau indikator persentase kenaikan tahunan (% vs t-1) meski jumlah korban absolut masih di bawah ambang batas.",
        "<b>Tata Kelola:</b> Alokasikan anggaran pada pembangunan infrastruktur dan pendidikan jangka panjang."
    ]

catatan_tren = ""
if prediksi_korban < 25 and persen_perubahan >= 30:
    catatan_tren = f"<p style='color:#fbbf24; margin-top:10px; font-size:0.9rem;'><b>Peringatan Tren:</b> Meskipun status absolut masih Rendah (&lt;25 jiwa), terjadi lonjakan prediksi sebesar <b>+{persen_perubahan:.1f}%</b> dibanding tahun lalu yang perlu diwaspadai.</p>"

items_html = "".join([f"<li style='margin-bottom:6px;'>{item}</li>" for item in rekomendasi_list])

st.markdown(f"""
<div style="background: rgba(30, 41, 59, 0.55); border-left: 5px solid {warna_status}; border-radius: 12px; padding: 20px 24px;">
    <div style="font-size: 1.1rem; font-weight: 700; color: {warna_status}; margin-bottom: 10px;">
        {rekomendasi_judul}
    </div>
    <ul style="color: #e2e8f0; margin: 0; padding-left: 20px; font-size: 0.95rem;">
        {items_html}
    </ul>
    {catatan_tren}
</div>
""", unsafe_allow_html=True)
