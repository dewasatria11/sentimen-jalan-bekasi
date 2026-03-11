import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from wordcloud import WordCloud
from tqdm import tqdm
import time

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentimen Infrastruktur Jalan Bekasi",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Reset & Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    font-family: 'Segoe UI', 'Inter', sans-serif;
}

/* Header bar */
[data-testid="stHeader"] { background-color: #FFFFFF !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #F7F7F7 !important;
    border-right: 1px solid #E0E0E0;
}
[data-testid="stSidebar"] * { color: #111111 !important; }

/* ── Hide Streamlit default footer/menu ── */
#MainMenu, footer { visibility: hidden; }

/* Sidebar toggle button — aggressively visible */
[data-testid="collapsedControl"],
[data-testid="collapsedControl"] button {
    visibility: visible !important;
    opacity: 1 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background-color: #111111 !important;
    border-radius: 0 10px 10px 0 !important;
    box-shadow: 4px 0 12px rgba(0,0,0,0.25) !important;
    min-width: 32px !important;
    min-height: 48px !important;
    position: fixed !important;
    left: 0 !important;
    top: 50% !important;
    z-index: 99999 !important;
    cursor: pointer !important;
    border: none !important;
}
[data-testid="collapsedControl"] svg,
[data-testid="collapsedControl"] button svg,
[data-testid="collapsedControl"] *[class*="icon"],
[data-testid="collapsedControl"] * {
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* ── KPI CARD ── */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-left: 4px solid #111111;
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.kpi-label {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #777777;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 36px;
    font-weight: 700;
    color: #111111;
    line-height: 1.1;
}
.kpi-sub {
    font-size: 13px;
    color: #555555;
    margin-top: 4px;
}

/* KPI accent variants */
.kpi-positive { border-left-color: #2D9C6F; }
.kpi-negative { border-left-color: #C0392B; }
.kpi-neutral  { border-left-color: #8B8B8B; }

/* ── Section heading ── */
.section-title {
    font-size: 18px;
    font-weight: 700;
    color: #111111;
    border-bottom: 2px solid #111111;
    padding-bottom: 6px;
    margin-top: 32px;
    margin-bottom: 16px;
}

/* ── Badge chips ── */
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .5px;
}
.badge-pos { background: #E9F7EF; color: #1E8449; border: 1px solid #A9DFBF; }
.badge-neg { background: #FDECEC; color: #C0392B; border: 1px solid #F1948A; }
.badge-neu { background: #F0F0F0; color: #555555; border: 1px solid #CCCCCC; }

/* ── Progress bar tracker ── */
.stProgress > div > div > div > div {
    background-color: #111111 !important;
}

/* ── Dataframe styling ── */
[data-testid="stDataFrame"] { border: 1px solid #E0E0E0; border-radius: 8px; }

/* ── Buttons ── */
.stDownloadButton > button, .stButton > button {
    background: #111111 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    transition: opacity .2s;
}
.stDownloadButton > button:hover, .stButton > button:hover { opacity: .8; }

/* ── Alert / success box ── */
.stAlert { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)


# ─── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛣️ Sentimen Infrastruktur Jalan Bekasi")
    st.markdown("---")
    st.markdown("""
    **Tentang Dashboard**  
    Alat analisis sentimen berbasis deep learning (IndoBERT) terhadap komentar warga Kota Bekasi
    terkait kondisi jalan di TikTok.
    """)
    st.markdown("---")
    st.markdown("**Dibuat oleh**")
    st.caption("Diskominfo Kota Bekasi · 2026")


# ─── HERO HEADER ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 32px 0 16px 0;">
    <h1 style="font-size:32px; font-weight:800; color:#111111; margin:0; letter-spacing:-0.5px;">
        Sentimen Infrastruktur Jalan Bekasi
    </h1>
    <p style="font-size:18px; color:#555555; margin-top:4px;">
        Analisis komentar warga di TikTok terhadap kondisi jalan Kota Bekasi
    </p>
    <div style="height:3px; width:64px; background:#111111; margin-top:12px; border-radius:2px;"></div>
</div>
""", unsafe_allow_html=True)


# ─── LOAD DATA ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv("tiktok_comments_clean.csv")
    df["comment_clean"] = df["comment_clean"].astype(str)
    return df

with st.spinner("⏳ Memuat dataset..."):
    df = load_data()

# ─── SECTION: DATASET OVERVIEW ──────────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Dataset Overview</div>', unsafe_allow_html=True)

col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Total Komentar</div>
        <div class="kpi-value">{len(df):,}</div>
        <div class="kpi-sub">data masukan</div>
    </div>""", unsafe_allow_html=True)
with col_m2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Kolom</div>
        <div class="kpi-value">{df.shape[1]}</div>
        <div class="kpi-sub">fitur tersedia</div>
    </div>""", unsafe_allow_html=True)
with col_m3:
    avg_len = int(df["comment_clean"].str.len().mean())
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Rata-rata Panjang Komentar</div>
        <div class="kpi-value">{avg_len}</div>
        <div class="kpi-sub">karakter per komentar</div>
    </div>""", unsafe_allow_html=True)

with st.expander("🔍 Lihat Sampel Data (10 baris pertama)", expanded=False):
    st.dataframe(df.head(10), width="stretch")


# ─── LOAD MODEL & ANALYZE ───────────────────────────────────────────────────────
st.markdown('<div class="section-title">🤖 Prediksi Sentimen (IndoBERT)</div>', unsafe_allow_html=True)

import os
CACHE_CSV = "tiktok_comments_sentiment_final.csv"

if os.path.exists(CACHE_CSV):
    # ✅ Load dari CSV — instan, tidak perlu jalankan model
    cached_df = pd.read_csv(CACHE_CSV)
    if "sentiment" in cached_df.columns and len(cached_df) == len(df):
        df["sentiment"] = cached_df["sentiment"].values
        st.success(f"✅ Hasil sentimen dimuat dari cache ({len(df):,} komentar) — **Instan!**")
    else:
        os.remove(CACHE_CSV)
        st.rerun()
else:
    # ── Belum ada cache → jalankan inferensi (hanya sekali seumur hidup) ──────
    @st.cache_resource(show_spinner=False)
    def load_model():
        model_name = "mdhugol/indonesia-bert-sentiment-classification"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        return pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

    with st.spinner("🔄 Memuat model IndoBERT..."):
        sentiment_analyzer = load_model()

    label_map = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}
    info_box = st.info("⚡ Menjalankan inferensi sentimen — ini hanya terjadi sekali...")
    t0 = time.time()
    truncated = [t[:512] for t in df["comment_clean"].tolist()]
    try:
        outputs = sentiment_analyzer(truncated, batch_size=32, truncation=True, max_length=128)
        df["sentiment"] = [label_map.get(o["label"], "Neutral") for o in outputs]
    except Exception:
        df["sentiment"] = df["comment_clean"].apply(
            lambda x: label_map.get(sentiment_analyzer(x[:512])[0]["label"], "Neutral")
        )
    elapsed = time.time() - t0
    info_box.empty()
    st.success(f"✅ Inferensi selesai dalam **{elapsed:.1f} detik** — hasil disimpan ke cache.")
    df.to_csv(CACHE_CSV, index=False)


# ─── KPI CARDS SENTIMENT ────────────────────────────────────────────────────────
counts = df["sentiment"].value_counts()
total = len(df)

pos_n = counts.get("Positive", 0)
neg_n = counts.get("Negative", 0)
neu_n = counts.get("Neutral",  0)

st.markdown('<div class="section-title">📊 Ringkasan Sentimen</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
    <div class="kpi-card kpi-positive">
        <div class="kpi-label">😊 Positif</div>
        <div class="kpi-value">{pos_n:,}</div>
        <div class="kpi-sub">{pos_n/total*100:.1f}% dari total komentar</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="kpi-card kpi-negative">
        <div class="kpi-label">😠 Negatif</div>
        <div class="kpi-value">{neg_n:,}</div>
        <div class="kpi-sub">{neg_n/total*100:.1f}% dari total komentar</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="kpi-card kpi-neutral">
        <div class="kpi-label">😐 Netral</div>
        <div class="kpi-value">{neu_n:,}</div>
        <div class="kpi-sub">{neu_n/total*100:.1f}% dari total komentar</div>
    </div>""", unsafe_allow_html=True)


# ─── VISUALISASI ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📈 Visualisasi</div>', unsafe_allow_html=True)

col_chart, col_bar = st.columns([1, 1])

COLOR_MAP = {
    "Positive": "#2D9C6F",
    "Negative": "#C0392B",
    "Neutral":  "#888888",
}
colors = [COLOR_MAP.get(l, "#888888") for l in counts.index]

# ── Pie Chart
with col_chart:
    st.markdown("**Distribusi Sentimen (Pie Chart)**")
    fig1, ax1 = plt.subplots(figsize=(5, 5), facecolor="white")
    wedges, texts, autotexts = ax1.pie(
        counts,
        labels=None,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        wedgeprops={"linewidth": 2, "edgecolor": "white"},
        pctdistance=0.80,
    )
    for t in autotexts:
        t.set_fontsize(11)
        t.set_fontweight("bold")
        t.set_color("white")
    legend_patches = [mpatches.Patch(color=COLOR_MAP[l], label=l) for l in counts.index if l in COLOR_MAP]
    ax1.legend(handles=legend_patches, loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=3, frameon=False, fontsize=10)
    ax1.set_title("", pad=0)
    fig1.tight_layout()
    st.pyplot(fig1, width="stretch")
    plt.close(fig1)

# ── Bar Chart
with col_bar:
    st.markdown("**Jumlah Komentar per Kategori (Bar Chart)**")
    fig2, ax2 = plt.subplots(figsize=(5, 5), facecolor="white")
    bars = ax2.bar(counts.index, counts.values, color=colors, width=0.5,
                   linewidth=0, zorder=3)
    for bar, val in zip(bars, counts.values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#111111")
    ax2.set_facecolor("white")
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.spines["bottom"].set_color("#CCCCCC")
    ax2.yaxis.set_visible(False)
    ax2.tick_params(axis="x", labelsize=12, colors="#111111")
    ax2.set_ylim(0, counts.max() * 1.18)
    fig2.tight_layout()
    st.pyplot(fig2, width="stretch")
    plt.close(fig2)


# ─── WORDCLOUD ──────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">☁️ Word Cloud Komentar</div>', unsafe_allow_html=True)

tab_all, tab_pos, tab_neg = st.tabs(["🌐 Semua", "😊 Positif", "😠 Negatif"])

def render_wc(text_data, title, colormap="Greys"):
    if not text_data.strip():
        st.info("Tidak ada data untuk ditampilkan.")
        return
    wc = WordCloud(
        width=1200, height=420,
        background_color="white",
        colormap=colormap,
        max_words=150,
        collocations=False,
        prefer_horizontal=0.85,
    ).generate(text_data)
    fig, ax = plt.subplots(figsize=(12, 4.2), facecolor="white")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with tab_all:
    render_wc(" ".join(df["comment_clean"]), "Semua Komentar", colormap="tab10")
with tab_pos:
    render_wc(" ".join(df.loc[df["sentiment"] == "Positive", "comment_clean"]), "Komentar Positif", colormap="Greens")
with tab_neg:
    render_wc(" ".join(df.loc[df["sentiment"] == "Negative", "comment_clean"]), "Komentar Negatif", colormap="Reds")


# ─── TABEL HASIL ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📄 Tabel Hasil Sentimen</div>', unsafe_allow_html=True)

def badge(s):
    if s == "Positive":
        return f'<span class="badge badge-pos">Positive</span>'
    elif s == "Negative":
        return f'<span class="badge badge-neg">Negative</span>'
    return f'<span class="badge badge-neu">Neutral</span>'

filter_opt = st.selectbox("Filter Sentimen:", ["Semua", "Positive", "Negative", "Neutral"])
df_show = df if filter_opt == "Semua" else df[df["sentiment"] == filter_opt]

st.dataframe(
    df_show[["comment_clean", "sentiment"]].rename(
        columns={"comment_clean": "Komentar", "sentiment": "Sentimen"}
    ).reset_index(drop=True),
    width="stretch",
    height=300,
)
st.caption(f"Menampilkan {len(df_show):,} dari {total:,} komentar")


# ─── EXPORT ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">💾 Ekspor Dataset</div>', unsafe_allow_html=True)

csv_export = df[["comment_clean", "sentiment"]].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️  Unduh Hasil Sentimen (CSV)",
    data=csv_export,
    file_name="sentimen_jalan_bekasi.csv",
    mime="text/csv",
)

# simpan side-effect
df.to_csv("tiktok_comments_sentiment_final.csv", index=False)


# ─── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style="text-align:center; color:#AAAAAA; font-size:12px;">
    © 2026 Diskominfo Kota Bekasi &nbsp;|&nbsp; Analisis Sentimen Infrastruktur Jalan &nbsp;|&nbsp; Powered by IndoBERT
</p>
""", unsafe_allow_html=True)