import streamlit as st
import joblib
import json
from pathlib import Path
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

def tema_aktif():
    """Tema Streamlit yang sedang aktif; hanya dipakai untuk memilih gaya peta awal."""
    try:
        return "light" if st.context.theme.type == "light" else "dark"
    except Exception:
        return "dark"


# Warna netral: teks dan latar mengikuti tema Light/Dark Streamlit, sehingga tampilan konsisten di kedua mode.
# Nilai None berarti warna diwarisi dari tema aktif (termasuk grafik Plotly).
T = {
    "font": None,
    "strong": None,
    "muted": None,
    "plot_bg": "rgba(128, 128, 128, 0.08)",
    "grid": "rgba(128, 128, 128, 0.25)",
    "gauge_bg": "rgba(128, 128, 128, 0.10)",
    "bar_line": "rgba(128, 128, 128, 0.45)",
    "hline": "#64748b",
    "rec_bg": "rgba(128, 128, 128, 0.10)",
    "note": "#d97706",
    # warna teks status risiko yang terbaca di latar terang maupun gelap
    "teks_risiko": {"#ef4444": "#dc2626", "#f97316": "#ea580c", "#eab308": "#ca8a04", "#10b981": "#059669"},
}

st.markdown("""
<style>
    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.10) 0%, rgba(128, 128, 128, 0.10) 100%);
        border: 1px solid rgba(220, 38, 38, 0.30);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #dc2626 0%, #ea580c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }
    .hero-subtitle {
        opacity: 0.75;
        font-size: 0.98rem;
        margin: 0;
    }

    /* Kartu KPI */
    .kpi-card {
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 18px 20px;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(220, 38, 38, 0.45);
    }
    .kpi-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.7;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
    }
    .kpi-delta-up { color: #dc2626; font-size: 0.85rem; margin-top: 4px; }
    .kpi-delta-down { color: #059669; font-size: 0.85rem; margin-top: 4px; }
    .kpi-delta-neutral { opacity: 0.7; font-size: 0.85rem; margin-top: 4px; }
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
    st.caption("Berlaku untuk tab Prediksi dan Analisis Skenario, dan hasilnya diperbarui otomatis saat input berubah. Indikator ekonomi diisi untuk tahun target (t). Riwayat konflik diisi dari tahun sebelumnya (t-1).")
    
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


# ==========================================
# 4. KALKULASI PREDIKSI (DENGAN INVERSE LOG)
# ==========================================
REGION_DUMMIES = {
    'region_Americas': 'Americas',
    'region_Asia': 'Asia',
    'region_Europe': 'Europe',
    'region_Middle East': 'Middle East'
}

# Ambang risiko dari tertinggi ke terendah. Dipakai bersama oleh prediksi utama dan analisis skenario.
RISK_TIERS = [
    (1000, "KRITIS (High-Intensity War)", "#ef4444"),
    (100, "TINGGI (Active Armed Conflict)", "#f97316"),
    (25, "WASPADA (Minor Conflict)", "#eab308"),
    (0, "RENDAH (Relatively Stable)", "#10b981"),
]


def bangun_vektor(gdp, unemp, inflation, prev_deaths, prev_events, region):
    """Susun vektor fitur dengan urutan kolom yang sama seperti saat pelatihan."""
    data = {
        'gdp_per_capita': gdp,
        'unemployment_rate': unemp,
        'inflation_rate': inflation,
        'prev_year_deaths': prev_deaths,
        'prev_year_events': prev_events,
    }
    data.update({kolom: 1 if region == nama else 0 for kolom, nama in REGION_DUMMIES.items()})
    return pd.DataFrame([data])[features]


def prediksi_jiwa(df_fitur):
    """Model memprediksi log1p(korban); kembalikan ke skala jumlah jiwa asli."""
    return max(0.0, float(np.expm1(model.predict(df_fitur)[0])))


def klasifikasi_risiko(jumlah_jiwa):
    for batas, label, warna in RISK_TIERS:
        if jumlah_jiwa >= batas:
            return label, warna


def hitung_skenario(basis, delta_inflasi, delta_pengangguran, pengali_korban, pengali_insiden):
    """Bandingkan baseline dengan empat skenario yang masing-masing mengubah satu parameter.

    `basis` berisi nilai input baseline. Model, urutan fitur, dan inverse log1p
    sama dengan prediksi utama, sehingga hasil baseline identik dengan kartu KPI.
    """
    definisi = [
        ("Baseline", "Tidak ada perubahan", {}),
        ("Inflasi Naik", f"Inflasi +{delta_inflasi:g} poin persen",
         {'inflation': basis['inflation'] + delta_inflasi}),
        ("Pengangguran Naik", f"Pengangguran +{delta_pengangguran:g} poin persen",
         {'unemp': min(basis['unemp'] + delta_pengangguran, 100.0)}),
        ("Korban Historis Naik", f"Korban jiwa t-1 x{pengali_korban:g}",
         {'prev_deaths': basis['prev_deaths'] * pengali_korban}),
        ("Insiden Konflik Naik", f"Insiden t-1 x{pengali_insiden:g}",
         {'prev_events': basis['prev_events'] * pengali_insiden}),
    ]
    baris = []
    for nama, keterangan, ubah in definisi:
        nilai = {**basis, **ubah}
        estimasi = prediksi_jiwa(bangun_vektor(**nilai))
        label, warna = klasifikasi_risiko(estimasi)
        baris.append({"Skenario": nama, "Perubahan": keterangan, "Estimasi": estimasi,
                      "Risiko": label.split(" (")[0], "Warna": warna})
    hasil = pd.DataFrame(baris)
    dasar = hasil.loc[0, "Estimasi"]
    hasil["Selisih"] = hasil["Estimasi"] - dasar
    hasil["Perubahan (%)"] = (hasil["Selisih"] / dasar * 100) if dasar > 0 else 0.0
    return hasil


@st.cache_data
def rentang_data_latih():
    """Min-maks indikator ekonomi pada data latih (tahun < 2020); None jika berkas data tidak ada."""
    jalur = Path(__file__).parent / "data" / "dataset_gabungan_ucdp_wb.csv"
    if not jalur.exists():
        return None
    latih = pd.read_csv(jalur)
    latih = latih[latih["year"] < 2020]
    return {k: (float(latih[k].min()), float(latih[k].max()))
            for k in ["gdp_per_capita", "unemployment_rate", "inflation_rate"]}


df_input = bangun_vektor(gdp, unemp, inflation, prev_deaths, prev_events, region)
prediksi_korban = prediksi_jiwa(df_input)

selisih = prediksi_korban - prev_deaths
persen_perubahan = ((selisih / prev_deaths) * 100) if prev_deaths > 0 else 0.0

# Kategorisasi Level Risiko
status_risiko, warna_status = klasifikasi_risiko(prediksi_korban)
warna_teks = T["teks_risiko"].get(warna_status, warna_status)  # warna teks yang terbaca di tema aktif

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

tab_peta, tab_prediksi, tab_skenario, tab_benchmark = st.tabs(["Peta Konflik", "Prediksi", "Analisis Skenario", "Benchmark"])

with tab_prediksi:
    rentang = rentang_data_latih()
    di_luar_rentang = []
    if rentang:
        for nama, nilai, kunci in [("GDP per capita", gdp, "gdp_per_capita"),
                                   ("Pengangguran", unemp, "unemployment_rate"),
                                   ("Inflasi", inflation, "inflation_rate")]:
            batas_bawah, batas_atas = rentang[kunci]
            if nilai < batas_bawah or nilai > batas_atas:
                di_luar_rentang.append(f"{nama} {nilai:,.1f} (rentang data latih {batas_bawah:,.1f} sampai {batas_atas:,.1f})")
    if di_luar_rentang:
        st.warning(
            "Input berikut berada di luar rentang data latih: " + "; ".join(di_luar_rentang) + ". "
            "Random Forest tidak mengekstrapolasi, sehingga nilai di luar rentang diperlakukan seperti nilai batas "
            "terdekat dan estimasinya kurang dapat diandalkan."
        )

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
        <div class="kpi-value" style="font-size:1.25rem; color:{warna_teks}; margin-top:6px;">{status_risiko}</div>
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
                line=dict(color=T["bar_line"], width=1.5)
            ),
            width=[0.45, 0.45]
        ))

        max_y = max(prev_deaths, prediksi_korban, 10) * 1.25
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=T["plot_bg"],
            font=dict(color=T["font"]),
            yaxis=dict(title="Jumlah Korban Jiwa", range=[0, max_y], gridcolor=T["grid"]),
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
                plot_bgcolor=T["plot_bg"],
                font=dict(color=T["font"]),
                coloraxis_showscale=False,
                xaxis=dict(title="Kontribusi Pengaruh (%)", range=[0, df_imp['Bobot (%)'].max() * 1.2], gridcolor=T["grid"]),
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
            number={'suffix': " jiwa", 'font': {'size': 28, 'color': T["strong"]}},
            gauge={
                'axis': {'range': [0, max(2000, prediksi_korban * 1.2)], 'tickcolor': T["muted"]},
                'bar': {'color': warna_status},
                'bgcolor': T["gauge_bg"],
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
            font=dict(color=T["font"]),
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
        catatan_tren = f"<p style='color:{T['note']}; margin-top:10px; font-size:0.9rem;'><b>Peringatan Tren:</b> Meskipun status absolut masih Rendah (&lt;25 jiwa), terjadi lonjakan prediksi sebesar <b>+{persen_perubahan:.1f}%</b> dibanding tahun lalu yang perlu diwaspadai.</p>"

    items_html = "".join([f"<li style='margin-bottom:6px;'>{item}</li>" for item in rekomendasi_list])

    st.markdown(f"""
<div style="background: {T['rec_bg']}; border-left: 5px solid {warna_status}; border-radius: 12px; padding: 20px 24px;">
    <div style="font-size: 1.1rem; font-weight: 700; color: {warna_teks}; margin-bottom: 10px;">
        {rekomendasi_judul}
    </div>
    <ul style="margin: 0; padding-left: 20px; font-size: 0.95rem;">
        {items_html}
    </ul>
    {catatan_tren}
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. ANALISIS SKENARIO KOMPARATIF
# ==========================================
with tab_skenario:
    st.markdown("#### Analisis Skenario Komparatif")
    st.caption(
        "Baseline mengikuti input di sidebar. Setiap skenario hanya mengubah satu parameter, "
        "sedangkan parameter lain, model, dan praproses tetap sama dengan tab Prediksi."
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        delta_inflasi = st.number_input("Kenaikan inflasi (poin persen)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
    with p2:
        delta_pengangguran = st.number_input("Kenaikan pengangguran (poin persen)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
    with p3:
        pengali_korban = st.number_input("Pengali korban jiwa t-1", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
    with p4:
        pengali_insiden = st.number_input("Pengali insiden t-1", min_value=1.0, max_value=10.0, value=2.0, step=0.5)

    basis = dict(gdp=gdp, unemp=unemp, inflation=inflation, prev_deaths=prev_deaths,
                 prev_events=prev_events, region=region)
    df_skenario = hitung_skenario(basis, delta_inflasi, delta_pengangguran, pengali_korban, pengali_insiden)

    st.markdown("<br>", unsafe_allow_html=True)
    tabel = pd.DataFrame({
        "Skenario": df_skenario["Skenario"],
        "Perubahan Parameter": df_skenario["Perubahan"],
        "Estimasi Korban (jiwa)": df_skenario["Estimasi"].round(0).astype(int),
        "Klasifikasi Risiko": df_skenario["Risiko"],
        "Selisih vs Baseline (jiwa)": df_skenario["Selisih"].round(0).astype(int),
        "Perubahan vs Baseline (%)": df_skenario["Perubahan (%)"].round(1),
    })
    st.dataframe(
        tabel, width="stretch", hide_index=True,
        column_config={
            "Estimasi Korban (jiwa)": st.column_config.NumberColumn(format="localized"),
            "Selisih vs Baseline (jiwa)": st.column_config.NumberColumn(format="%+d"),
            "Perubahan vs Baseline (%)": st.column_config.NumberColumn(format="%+.1f%%"),
        }
    )

    peta_warna = {label.split(" (")[0]: warna for _, label, warna in RISK_TIERS}
    urutan_risiko = [label.split(" (")[0] for _, label, _ in RISK_TIERS][::-1]
    df_plot = df_skenario.assign(Teks=df_skenario["Estimasi"].apply(lambda v: f"{v:,.0f}"))
    fig_skenario = px.bar(
        df_plot,
        x="Skenario",
        y="Estimasi",
        color="Risiko",
        text="Teks",
        color_discrete_map=peta_warna,
        category_orders={"Skenario": list(df_skenario["Skenario"]), "Risiko": urutan_risiko},
        labels={"Estimasi": "Estimasi korban jiwa (jiwa)", "Risiko": "Klasifikasi risiko"},
    )
    fig_skenario.add_hline(y=df_skenario.loc[0, "Estimasi"], line_dash="dash", line_color=T["hline"])
    fig_skenario.update_traces(textposition="outside")
    fig_skenario.update_layout(
        title="Estimasi Korban Jiwa per Skenario",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=T["plot_bg"],
        font=dict(color=T["font"]),
        xaxis=dict(title="Skenario", showgrid=False),
        yaxis=dict(gridcolor=T["grid"]),
        margin=dict(l=20, r=20, t=50, b=20),
        height=400
    )
    st.plotly_chart(fig_skenario, width="stretch")
    st.caption("Garis putus-putus menunjukkan estimasi baseline.")

    if (df_skenario["Selisih"].iloc[1:] < 0).any():
        st.warning(
            "Sebagian skenario menurunkan estimasi. Random Forest tidak menjamin respons yang "
            "searah dengan arah perubahan input, sehingga hasil ini perlu dibaca sebagai perilaku model."
        )
    st.caption(
        "Perbandingan ini menunjukkan sensitivitas model terhadap perubahan input, bukan efek sebab-akibat. "
        "Estimasi untuk nilai di luar rentang data latih kurang dapat diandalkan."
    )


# ==========================================
# 7. PETA KONFLIK & KLASTER GEOGRAFIS
# ==========================================
GEO_DIR = Path(__file__).parent / "data"
GAYA_PETA = {
    "Terang": dict(style="carto-positron", noise="#94a3b8", noise_op=0.55, teks="#0f172a",
                   legend_bg="rgba(255, 255, 255, 0.85)", legend_font="#1e293b"),
    "Gelap": dict(style="carto-darkmatter", noise="#64748b", noise_op=0.45, teks="#ffffff",
                  legend_bg="rgba(15, 17, 26, 0.75)", legend_font="#e2e8f0"),
}
PALET_KLASTER = ["#38bdf8", "#f97316", "#a78bfa", "#34d399", "#f472b6",
                 "#facc15", "#60a5fa", "#fb7185", "#2dd4bf", "#c084fc"]


@st.cache_data
def muat_data_geo():
    return pd.read_csv(GEO_DIR / "geo_cells.csv"), pd.read_csv(GEO_DIR / "geo_clusters.csv")


def kartu_kpi(label, nilai, keterangan):
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{nilai}</div>
        <div class="kpi-delta-neutral">{keterangan}</div>
    </div>
    """


with tab_peta:
    st.markdown("#### Peta Konflik Bersenjata dan Klaster Geografis")
    st.caption(
        "Sumber: UCDP GED v26.1, hanya kejadian dengan presisi lokasi sekitar 25 km atau lebih baik "
        "(70,8% dari 417.968 kejadian). Kejadian digabung ke sel grid 0,1 derajat. "
        "Klaster dihitung dengan DBSCAN (jarak haversine, eps 100 km, minimum 500 kejadian)."
    )

    if not (GEO_DIR / "geo_cells.csv").exists() or not (GEO_DIR / "geo_clusters.csv").exists():
        st.warning("Data peta belum tersedia. Jalankan build_geo_data.py untuk membuat data/geo_cells.csv dan data/geo_clusters.csv.")
    else:
        geo_cells, geo_klaster = muat_data_geo()

        f1, f2, f3, f4 = st.columns([1.2, 1, 0.9, 0.8])
        with f1:
            geo_periode = st.radio("Periode data", ["1989-2025", "2015-2025"], horizontal=True)
        with f2:
            geo_ukuran = st.selectbox("Ukuran titik", ["Jumlah kejadian", "Korban jiwa"])
        with f3:
            geo_gaya = st.radio("Gaya peta", ["Terang", "Gelap"], index=0 if tema_aktif() == "light" else 1, horizontal=True)
        with f4:
            geo_noise = st.checkbox("Tampilkan noise", value=True)
        gaya = GAYA_PETA[geo_gaya]

        kunci = "all" if geo_periode == "1989-2025" else "recent"
        sel = geo_cells[geo_cells["period"] == kunci].copy()
        ringkas = geo_klaster[geo_klaster["period"] == kunci]
        kolom_ukuran = "events" if geo_ukuran == "Jumlah kejadian" else "deaths"
        # Skala log agar satu wilayah dengan korban ekstrem tidak menenggelamkan wilayah lain
        sel["ukuran_px"] = 3 + 25 * np.log1p(sel[kolom_ukuran]) / np.log1p(max(sel[kolom_ukuran].max(), 1))
        sel["label"] = np.where(sel["cluster"] > 0, "Klaster " + sel["cluster"].astype(str), "Noise")

        total_kejadian = int(sel["events"].sum())
        dalam_klaster = int(sel.loc[sel["cluster"] > 0, "events"].sum())
        persen_klaster = 100 * dalam_klaster / total_kejadian

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(kartu_kpi("Kejadian pada peta", f"{total_kejadian:,}", f"{len(sel):,} sel grid"), unsafe_allow_html=True)
        with k2:
            st.markdown(kartu_kpi("Jumlah klaster", f"{len(ringkas)}", "DBSCAN, tanpa jumlah klaster tetap"), unsafe_allow_html=True)
        with k3:
            st.markdown(kartu_kpi("Kejadian dalam klaster", f"{persen_klaster:.1f}%", f"{dalam_klaster:,} kejadian"), unsafe_allow_html=True)
        with k4:
            st.markdown(kartu_kpi("Kejadian noise", f"{100 - persen_klaster:.1f}%", f"{total_kejadian - dalam_klaster:,} kejadian"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        def jejak_sel(df, warna, nama, opasitas):
            return go.Scattermap(
                lat=df["lat"], lon=df["lon"], mode="markers", name=nama,
                marker=dict(size=df["ukuran_px"], color=warna, opacity=opasitas),
                customdata=df[["country", "label", "events", "deaths", "state_based", "non_state", "one_sided"]].to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                    "Kejadian: %{customdata[2]:,}<br>Korban jiwa: %{customdata[3]:,}<br>"
                    "State-based: %{customdata[4]:,} | Non-state: %{customdata[5]:,} | One-sided: %{customdata[6]:,}"
                    "<extra></extra>"
                ),
            )

        fig_peta = go.Figure()
        if geo_noise:
            noise_df = sel[sel["cluster"] < 0]
            fig_peta.add_trace(jejak_sel(noise_df, gaya["noise"], "Noise", gaya["noise_op"]))
        klaster_df = sel[sel["cluster"] > 0]
        warna_klaster = [PALET_KLASTER[(int(k) - 1) % len(PALET_KLASTER)] for k in klaster_df["cluster"]]
        fig_peta.add_trace(jejak_sel(klaster_df, warna_klaster, "Sel dalam klaster", 0.75))
        fig_peta.add_trace(go.Scattermap(
            lat=ringkas["center_lat"], lon=ringkas["center_lon"], mode="text", name="Nomor klaster",
            text=ringkas["cluster"].astype(str), textfont=dict(size=13, color=gaya["teks"]), hoverinfo="skip",
            showlegend=False
        ))
        fig_peta.update_layout(
            title="Distribusi Geografis Kejadian dan Klaster DBSCAN",
            map=dict(style=gaya["style"], center=dict(lat=15, lon=30), zoom=1.1),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=T["font"]),
            margin=dict(l=0, r=0, t=50, b=0),
            height=560,
            legend=dict(title=dict(text="Legenda", font=dict(color=gaya["legend_font"])), font=dict(color=gaya["legend_font"]),
                        bgcolor=gaya["legend_bg"], x=0.01, y=0.99)
        )
        st.plotly_chart(fig_peta, width="stretch")
        st.caption(
            "Ukuran titik memakai skala logaritmik. Warna klaster dipakai berulang, jadi identifikasi klaster "
            "dengan nomor pada peta dan tabel di bawah. Klaster menunjukkan kedekatan geografis kejadian, "
            "bukan kesamaan konflik: wilayah yang bersebelahan dapat menjadi satu klaster."
        )

        st.markdown("#### Ringkasan Klaster")
        tabel_klaster = pd.DataFrame({
            "Klaster": ringkas["cluster"],
            "Sel Grid": ringkas["cells"],
            "Kejadian": ringkas["events"],
            "Korban Jiwa": ringkas["deaths"],
            "Pusat (lintang, bujur)": ringkas["center_lat"].round(1).astype(str) + ", " + ringkas["center_lon"].round(1).astype(str),
            "Radius Maksimum (km)": ringkas["max_radius_km"],
            "Negara Utama": ringkas["top_countries"],
        })
        st.dataframe(
            tabel_klaster, width="stretch", hide_index=True, height=320,
            column_config={
                "Klaster": st.column_config.NumberColumn(format="%d"),
                "Sel Grid": st.column_config.NumberColumn(format="localized"),
                "Kejadian": st.column_config.NumberColumn(format="localized"),
                "Korban Jiwa": st.column_config.NumberColumn(format="localized"),
                "Radius Maksimum (km)": st.column_config.NumberColumn(format="localized"),
            }
        )

        with st.expander("Dasar pemilihan metode klastering"):
            st.markdown(
                "DBSCAN dibandingkan dengan K-Means pada data yang sama (periode 1989-2025, sel grid 0,1 derajat, "
                "jarak lingkaran besar). Skrip pengujian: `geo_clustering_eval.py`."
            )
            st.dataframe(pd.DataFrame({
                "Metode": ["DBSCAN", "K-Means", "K-Means"],
                "Parameter": ["eps 100 km, min 500 kejadian", "k = 20", "k = 40"],
                "Klaster": [43, 20, 40],
                "Kejadian Terklaster (%)": [83.6, 100.0, 100.0],
                "Klaster Terbesar (%)": [39.4, 19.1, 14.0],
                "Kekompakan (km)": [192.6, 355.7, 209.8],
                "Silhouette": [0.674, 0.528, 0.499],
            }), width="stretch", hide_index=True, column_config={
                "Klaster": st.column_config.NumberColumn(format="%d"),
                "Kejadian Terklaster (%)": st.column_config.NumberColumn(format="%.1f"),
                "Klaster Terbesar (%)": st.column_config.NumberColumn(format="%.1f"),
                "Kekompakan (km)": st.column_config.NumberColumn(format="%.1f"),
                "Silhouette": st.column_config.NumberColumn(format="%.3f"),
            })
            st.caption(
                "Skor DBSCAN dihitung tanpa kejadian noise (16,4%), sedangkan K-Means memasukkan semua kejadian, "
                "sehingga keduanya tidak sepenuhnya sebanding. Pada K-Means k = 40, klaster wilayah Balkan memiliki "
                "radius 2.150 km karena kejadian terpencil ikut terseret, sedangkan klaster DBSCAN terbesar "
                "(Suriah, Israel, Irak) berradius 837 km."
            )


# ==========================================
# 8. BENCHMARK PANDAS VS APACHE SPARK
# ==========================================
BENCH_DIR = GEO_DIR
NAMA_OPERASI = {
    "load": "Baca CSV",
    "agg_country_year": "Agregasi negara-region-tahun",
    "agg_grid": "Agregasi sel grid 0,1 derajat",
    "lag_join": "Fitur lag t-1 (self-join)",
}
NAMA_MESIN = {"pandas": "Pandas", "spark": "Apache Spark"}
WARNA_MESIN = {"Pandas": "#38bdf8", "Apache Spark": "#f97316"}
NAMA_OPERASI_GRAFIK = {
    "load": "Baca CSV",
    "agg_country_year": "Agregasi<br>negara-region-tahun",
    "agg_grid": "Agregasi<br>sel grid 0,1 derajat",
    "lag_join": "Fitur lag t-1<br>(self-join)",
}
TICK_LOG = [0.001, 0.01, 0.1, 1, 10, 100]
TEKS_TICK_LOG = ["0.001", "0.01", "0.1", "1", "10", "100"]


@st.cache_data
def muat_benchmark():
    hasil = pd.read_csv(BENCH_DIR / "benchmark_results.csv")
    lingkungan = json.loads((BENCH_DIR / "benchmark_env.json").read_text())
    return hasil, lingkungan


def gaya_grafik(fig, tinggi=380):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=T["plot_bg"],
        font=dict(color=T["font"]),
        margin=dict(l=20, r=20, t=50, b=20),
        height=tinggi,
        legend_title_text="Mesin"
    )
    fig.update_xaxes(gridcolor=T["grid"])
    fig.update_yaxes(gridcolor=T["grid"])
    return fig


with tab_benchmark:
    st.markdown("#### Benchmark Pemrosesan Data: Pandas vs Apache Spark")
    st.caption(
        "Empat operasi yang sama dijalankan di Pandas dan Apache Spark pada data UCDP GED (417.968 kejadian, "
        "diperbesar dengan mengulang baris). Data berada di memori sebelum tiap operasi diukur, dan nilai yang "
        "ditampilkan adalah median dari tiga kali pengukuran setelah satu kali pemanasan."
    )

    if not (BENCH_DIR / "benchmark_results.csv").exists() or not (BENCH_DIR / "benchmark_env.json").exists():
        st.warning("Hasil benchmark belum tersedia. Jalankan benchmark_spark.py untuk membuat data/benchmark_results.csv dan data/benchmark_env.json.")
    else:
        bench, env = muat_benchmark()
        ops = bench[bench["operation"] != "startup"].copy()
        ops["Mesin"] = ops["engine"].map(NAMA_MESIN)
        ops["Operasi"] = ops["operation"].map(NAMA_OPERASI)
        ops["Operasi (grafik)"] = ops["operation"].map(NAMA_OPERASI_GRAFIK)
        ops["Baris input (juta)"] = ops["input_rows"] / 1e6

        skala_urut = sorted(int(x) for x in ops["scale"].unique())
        skala_min, skala_maks = skala_urut[0], skala_urut[-1]
        baris_per_skala = ops.groupby("scale")["input_rows"].first()
        waktu = ops.pivot_table(index=["scale", "operation"], columns="engine", values="median_s")
        memori = ops.groupby(["engine", "scale"])["peak_rss_mb"].first()
        startup_spark = bench.loc[bench["operation"] == "startup", "median_s"].median()
        total_maks = waktu.xs(skala_maks, level="scale").sum()
        pasangan = ops[ops["engine"] == "pandas"]
        jumlah_cocok = int((pasangan["output_match"].astype(str) == "True").sum())

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.markdown(kartu_kpi("Konsistensi output", f"{jumlah_cocok} dari {len(pasangan)}",
                                  "operasi menghasilkan angka yang sama di kedua mesin"), unsafe_allow_html=True)
        with b2:
            st.markdown(kartu_kpi(f"Total waktu, skala {skala_maks}x",
                                  f"{total_maks['pandas']:.1f} s vs {total_maks['spark']:.1f} s",
                                  "Pandas vs Spark, jumlah median empat operasi"), unsafe_allow_html=True)
        with b3:
            st.markdown(kartu_kpi("Startup Spark", f"{startup_spark:.1f} s",
                                  "waktu membuat sesi Spark, belum termasuk operasi"), unsafe_allow_html=True)
        with b4:
            st.markdown(kartu_kpi(f"Puncak memori, skala {skala_maks}x",
                                  f"{memori[('pandas', skala_maks)]:,.0f} vs {memori[('spark', skala_maks)]:,.0f} MB",
                                  "Pandas vs Spark (Spark termasuk JVM)"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            skala_pilih = st.radio(
                "Skala data", skala_urut, horizontal=True,
                format_func=lambda sk: f"{sk}x ({int(baris_per_skala[sk]):,} baris)"
            )
            data_skala = ops[ops["scale"] == skala_pilih]
            fig_waktu = px.bar(
                data_skala, x="Operasi (grafik)", y="median_s", color="Mesin", barmode="group",
                color_discrete_map=WARNA_MESIN, log_y=True,
                text=data_skala["median_s"].apply(lambda v: f"{v:.3f}"),
                category_orders={"Operasi (grafik)": list(NAMA_OPERASI_GRAFIK.values())},
                labels={"median_s": "Waktu median (detik, skala log)"}
            )
            fig_waktu.update_traces(textposition="outside")
            fig_waktu.update_layout(title=f"Waktu Eksekusi per Operasi, Skala {skala_pilih}x")
            fig_waktu.update_yaxes(tickvals=TICK_LOG, ticktext=TEKS_TICK_LOG)
            fig_waktu.update_xaxes(tickangle=0, title_text="Operasi")
            st.plotly_chart(gaya_grafik(fig_waktu), width="stretch")
        with g2:
            op_pilih = st.selectbox("Operasi", list(NAMA_OPERASI), format_func=lambda k: NAMA_OPERASI[k])
            data_op = ops[ops["operation"] == op_pilih].sort_values("scale")
            fig_skala = px.line(
                data_op, x="Baris input (juta)", y="median_s", color="Mesin", markers=True,
                color_discrete_map=WARNA_MESIN, log_y=True,
                labels={"median_s": "Waktu median (detik, skala log)"}
            )
            fig_skala.update_layout(title=f"Pertumbuhan Waktu terhadap Ukuran Data: {NAMA_OPERASI[op_pilih]}")
            fig_skala.update_yaxes(tickvals=TICK_LOG, ticktext=TEKS_TICK_LOG)
            fig_skala.update_xaxes(
                tickvals=[baris_per_skala[sk] / 1e6 for sk in skala_urut],
                ticktext=[f"{baris_per_skala[sk] / 1e6:.1f} jt ({sk}x)" for sk in skala_urut]
            )
            st.plotly_chart(gaya_grafik(fig_skala), width="stretch")
            w_awal = data_op[data_op["scale"] == skala_min].set_index("Mesin")["median_s"]
            w_akhir = data_op[data_op["scale"] == skala_maks].set_index("Mesin")["median_s"]
            st.caption(
                f"Data membesar {skala_maks // skala_min}x. Waktu Pandas naik {w_akhir['Pandas'] / w_awal['Pandas']:.1f}x, "
                f"waktu Spark naik {w_akhir['Apache Spark'] / w_awal['Apache Spark']:.1f}x."
            )

        fig_memori = px.bar(
            ops.drop_duplicates(["engine", "scale"]).assign(Skala=lambda d: d["scale"].astype(str) + "x"),
            x="Skala", y="peak_rss_mb", color="Mesin", barmode="group", color_discrete_map=WARNA_MESIN,
            text=ops.drop_duplicates(["engine", "scale"])["peak_rss_mb"].apply(lambda v: f"{v:,.0f}"),
            labels={"peak_rss_mb": "Puncak memori (MB)"}
        )
        fig_memori.update_traces(textposition="outside")
        fig_memori.update_layout(title="Puncak Penggunaan Memori Proses (termasuk JVM untuk Spark)")
        st.plotly_chart(gaya_grafik(fig_memori, 340), width="stretch")

        st.markdown("#### Rincian Hasil")
        tabel_waktu = waktu.reset_index()
        tabel_waktu["operation"] = pd.Categorical(tabel_waktu["operation"], categories=list(NAMA_OPERASI), ordered=True)
        tabel_waktu = tabel_waktu.sort_values(["scale", "operation"])
        st.dataframe(pd.DataFrame({
            "Skala": tabel_waktu["scale"].astype(str) + "x",
            "Operasi": tabel_waktu["operation"].map(NAMA_OPERASI),
            "Pandas (detik)": tabel_waktu["pandas"].round(3),
            "Spark (detik)": tabel_waktu["spark"].round(3),
            "Spark / Pandas": (tabel_waktu["spark"] / tabel_waktu["pandas"]).round(1),
        }), width="stretch", hide_index=True, column_config={
            "Pandas (detik)": st.column_config.NumberColumn(format="%.3f"),
            "Spark (detik)": st.column_config.NumberColumn(format="%.3f"),
            "Spark / Pandas": st.column_config.NumberColumn(format="%.1fx"),
        })

        # Temuan dihitung dari data hasil benchmark agar angkanya selalu sama dengan tabel
        agregasi = ["agg_country_year", "agg_grid"]
        rasio_awal = sum(waktu.loc[(skala_min, op), "spark"] / waktu.loc[(skala_min, op), "pandas"] for op in agregasi) / 2
        rasio_akhir = sum(waktu.loc[(skala_maks, op), "spark"] / waktu.loc[(skala_maks, op), "pandas"] for op in agregasi) / 2
        s_a, s_b = skala_urut[-2], skala_urut[-1]
        juta_baris = (baris_per_skala[s_b] - baris_per_skala[s_a]) / 1e6

        def tambahan_per_juta(mesin):
            return sum(waktu.loc[(s_b, op), mesin] - waktu.loc[(s_a, op), mesin] for op in agregasi) / 2 / juta_baris

        k_pandas, k_spark = tambahan_per_juta("pandas"), tambahan_per_juta("spark")
        lag_spark = waktu.xs("lag_join", level="operation")["spark"]
        lag_pandas = waktu.xs("lag_join", level="operation")["pandas"]
        spark_selalu_lambat = bool((waktu["spark"] > waktu["pandas"]).all())

        temuan = [
            ("Spark lebih lambat daripada Pandas pada semua operasi dan skala yang diuji."
             if spark_selalu_lambat else
             "Spark lebih cepat pada sebagian operasi; lihat tabel rincian."),
            f"Pada dua operasi agregasi, selisihnya menyempit dari rata-rata {rasio_awal:.1f}x (skala {skala_min}x) "
            f"menjadi {rasio_akhir:.1f}x (skala {skala_maks}x), sejalan dengan biaya tetap Spark yang terbagi ke data lebih besar.",
            f"Antara skala {s_a}x dan {s_b}x, tambahan waktu agregasi per satu juta baris adalah {k_pandas:.2f} detik di Pandas "
            f"dan {k_spark:.2f} detik di Spark. "
            + ("Spark masih menambah waktu lebih besar per baris, jadi tidak ada tanda Spark akan menyusul pada rentang ini."
               if k_spark > k_pandas else
               "Spark menambah waktu lebih kecil per baris, sehingga selisih dapat terus menyempit pada data lebih besar (belum diuji)."),
            f"Waktu fitur lag t-1 di Spark nyaris konstan ({lag_spark.min():.2f} sampai {lag_spark.max():.2f} detik) dan di Pandas "
            f"di bawah {lag_pandas.max():.2f} detik. Inputnya tabel agregat yang tidak ikut membesar, jadi angka ini menggambarkan "
            "overhead per pekerjaan Spark, bukan skalabilitas.",
            f"Memori Pandas tumbuh dari {memori[('pandas', skala_min)]:,.0f} MB ke {memori[('pandas', skala_maks)]:,.0f} MB, "
            f"sedangkan Spark relatif datar di kisaran {memori['spark'].min():,.0f} sampai {memori['spark'].max():,.0f} MB "
            "(dominan JVM).",
        ]
        st.markdown("#### Temuan")
        st.markdown("\n".join(f"- {t}" for t in temuan))

        with st.expander("Spesifikasi dan konfigurasi pengujian"):
            st.dataframe(pd.DataFrame({
                "Item": ["Lingkungan", "Prosesor", "CPU logis", "RAM", "Python", "Pandas", "PySpark", "Java",
                         "Konfigurasi Spark", "Pengukuran", "Tanggal (UTC)"],
                "Nilai": [
                    "Google Colab (satu sesi untuk seluruh pengujian)", env["cpu"], str(env["logical_cpus"]),
                    f"{env['ram_gb']} GB", env["python"], env["pandas"], env["pyspark"], env["java"],
                    f"{env['spark']['master']}, memori driver {env['spark']['driver_memory']}, "
                    f"{env['spark']['shuffle_partitions']} partisi shuffle, UI dimatikan",
                    f"{env['repeats']} kali ukur per operasi setelah {env['warmup_runs']} kali pemanasan, nilai median",
                    env["date_utc"],
                ],
            }), width="stretch", hide_index=True)

        with st.expander("Batasan dan cara mereproduksi"):
            st.markdown(
                "- Skala 5x dan 10x dibuat dengan mengulang baris data, jadi data masukan membesar tetapi jumlah grup hasil tetap sama.\n"
                "- Seluruh pengujian berjalan dalam satu sesi Colab dengan 2 CPU logis. Spark dijalankan dalam mode lokal pada satu mesin, "
                "bukan pada klaster, sehingga hasilnya tidak menggambarkan kinerja Spark pada data yang jauh lebih besar dari memori satu mesin.\n"
                "- Tiga kali pengukuran per operasi cukup untuk membandingkan orde besar, tetapi operasi di bawah 0,02 detik dekat dengan "
                "batas ketelitian pengukuran.\n"
                "- Versi Pandas di Colab berbeda dari versi pada aplikasi ini, dan hasil di laptop lokal dapat berbeda.\n"
                "- Memori adalah puncak resident memory proses beserta anak prosesnya, sehingga angka Spark mencakup JVM.\n"
                "- Konsistensi output diperiksa dengan membandingkan jumlah baris dan total kejadian, korban, serta penimbang koordinat "
                "antara kedua mesin."
            )
            st.code(
                "python benchmark_spark.py --data ged_slim.csv --scales 1 5 10 --repeats 3 --out data",
                language="bash"
            )
            st.caption(
                "ged_slim.csv berisi kolom year, country, region, latitude, longitude, where_prec, dan best "
                "dari GEDEvent_v26_1.csv. Spark membutuhkan Java 17 atau 21."
            )
