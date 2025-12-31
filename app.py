import re
import time
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import requests
except Exception:  # noqa: S110
    requests = None

try:
    from streamlit_lottie import st_lottie
except Exception:  # noqa: S110
    st_lottie = None

try:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
except Exception:  # noqa: S110
    StopWordRemoverFactory = None
    StemmerFactory = None

try:
    from wordcloud import WordCloud
except Exception:  # noqa: S110
    WordCloud = None

try:
    import matplotlib.pyplot as plt
except Exception:  # noqa: S110
    plt = None


st.set_page_config(
    page_title="Digital Korlantas Sentiment Analysis",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "svm_model_korlantas.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer_korlantas.pkl"
DATA_PATH = BASE_DIR / "digitalkorlantas_cleaned_v2.csv"


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          :root {
            --bg: #0E1117;
            --card: rgba(255,255,255,0.04);
            --card2: rgba(255,255,255,0.06);
            --text: #FFFFFF;
            --muted: rgba(255,255,255,0.70);
            --accent: #00D4FF;
            --good: #22c55e;
            --bad: #ef4444;
          }

          .stApp { background: var(--bg); color: var(--text); }

          .block-container { padding-top: 1.25rem; padding-bottom: 2.25rem; }

          .dk-title {
            font-weight: 800;
            font-size: 2.1rem;
            line-height: 1.15;
            letter-spacing: -0.02em;
          }
          .dk-subtitle { color: var(--muted); font-size: 1.02rem; }

          .dk-card {
            background: linear-gradient(180deg, var(--card2), var(--card));
            border: 1px solid rgba(255,255,255,0.09);
            border-radius: 18px;
            padding: 18px 18px;
            box-shadow: 0 12px 34px rgba(0,0,0,0.35);
          }

          .dk-card h3 { margin: 0 0 6px 0; }
          .dk-muted { color: var(--muted); }
          .dk-accent { color: var(--accent); }

          .dk-metric {
            background: rgba(0, 212, 255, 0.08);
            border: 1px solid rgba(0, 212, 255, 0.20);
            border-radius: 16px;
            padding: 14px 14px;
          }

          .dk-divider { height: 1px; background: rgba(255,255,255,0.08); margin: 12px 0; }

          .dk-result {
            border-radius: 20px;
            padding: 18px 18px;
            border: 1px solid rgba(255,255,255,0.10);
            background: linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.03));
          }

          .dk-positive {
            border: 1px solid rgba(34,197,94,0.28);
            box-shadow: 0 0 0 rgba(34,197,94,0.0);
            animation: glowGreen 1.35s ease-in-out infinite alternate;
          }

          @keyframes glowGreen {
            from { box-shadow: 0 0 8px rgba(34,197,94,0.25); }
            to { box-shadow: 0 0 22px rgba(34,197,94,0.55); }
          }

          .dk-negative {
            border: 1px solid rgba(239,68,68,0.32);
            animation: pulseRed 1.2s ease-in-out infinite;
          }

          @keyframes pulseRed {
            0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.55); }
            70% { box-shadow: 0 0 0 18px rgba(239,68,68,0.0); }
            100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.0); }
          }

          div.stButton > button {
            border-radius: 14px;
            border: 1px solid rgba(0,212,255,0.35);
            background: rgba(0,212,255,0.12);
            color: var(--text);
            font-weight: 700;
            padding: 0.62rem 1.0rem;
            transition: all 0.18s ease;
          }
          div.stButton > button:hover {
            transform: translateY(-1px);
            border: 1px solid rgba(0,212,255,0.70);
            background: rgba(0,212,255,0.20);
            box-shadow: 0 10px 24px rgba(0,212,255,0.12);
          }

          textarea { border-radius: 16px !important; }

          section[data-testid="stSidebar"] {
            background: rgba(255,255,255,0.02);
            border-right: 1px solid rgba(255,255,255,0.06);
          }

          .dk-badge {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            border: 1px solid rgba(0,212,255,0.30);
            background: rgba(0,212,255,0.10);
            color: var(--accent);
            font-weight: 700;
            font-size: 0.82rem;
          }

        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_lottie_url(url: str):
    if st_lottie is None or requests is None:
        return None
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


@st.cache_resource
def _get_sastrawi_tools():
    if StopWordRemoverFactory is None or StemmerFactory is None:
        return None, None, None

    stop_factory = StopWordRemoverFactory()
    base_stopwords = set(stop_factory.get_stop_words())

    slang_stopwords = {
        "yg",
        "dg",
        "dgn",
        "klo",
        "kalo",
        "ga",
        "gak",
        "nggak",
        "tdk",
        "tak",
        "dr",
        "dari",
        "aja",
        "nih",
        "nihh",
        "deh",
        "lah",
        "dong",
        "kok",
        "sih",
        "sy",
        "saya",
        "gw",
        "gue",
        "lu",
        "loe",
        "ya",
        "yaa",
        "yah",
        "udah",
        "udahh",
        "blm",
        "belom",
        "bgt",
        "banget",
        "sm",
        "sama",
        "dpt",
        "dapet",
        "tp",
        "tapi",
        "krn",
        "karna",
        "karena",
        "bikin",
        "buat",
        "gimana",
        "gmn",
        "min",
        "mohon",
        "tolong",
    }

    all_stopwords = base_stopwords.union(slang_stopwords)

    stemmer = StemmerFactory().create_stemmer()
    return all_stopwords, stemmer, slang_stopwords


def preprocessing_text_complete(text: str) -> str:
    if text is None:
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    stopwords, stemmer, _ = _get_sastrawi_tools()
    if stopwords is None or stemmer is None:
        raise RuntimeError("Sastrawi tools tidak tersedia")

    tokens = [t for t in text.split(" ") if t and t not in stopwords]
    if not tokens:
        return ""

    stemmed_tokens = [stemmer.stem(t) for t in tokens]
    return " ".join([t for t in stemmed_tokens if t])


@st.cache_resource
def _load_model_and_vectorizer():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None

    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    except Exception:
        return None, None


@st.cache_data
def _load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


def _normalize_prediction_label(pred) -> str:
    if isinstance(pred, (list, tuple)) and pred:
        pred = pred[0]

    if pred is None:
        return "Tidak Diketahui"

    s = str(pred).strip().lower()

    if s in {"positif", "positive", "pos", "1", "true"}:
        return "Positif"
    if s in {"negatif", "negative", "neg", "0", "false"}:
        return "Negatif"

    if s.isdigit():
        return "Positif" if int(s) == 1 else "Negatif"

    return str(pred)


def _render_header():
    st.markdown(
        """
        <div class="dk-card">
          <div class="dk-title">Digital Korlantas <span class="dk-accent">Sentiment Analysis</span></div>
          <div class="dk-subtitle">Analisis sentimen ulasan aplikasi Digital Korlantas menggunakan model SVM (TF-IDF) dengan UX bertema Midnight Dark.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_beranda():
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown(
            """
            <div class="dk-card">
              <span class="dk-badge">SVM • TF-IDF • Bahasa Indonesia</span>
              <div style="height:10px"></div>
              <h3>Selamat datang</h3>
              <div class="dk-muted">
                Aplikasi ini membantu mengukur sentimen pengguna terhadap aplikasi Digital Korlantas.
                Kamu bisa melihat statistik dataset, mengeksplorasi data, dan melakukan prediksi sentimen secara instan.
              </div>
              <div class="dk-divider"></div>
              <h3>How it Works</h3>
              <div class="dk-muted">Alur prediksi mengikuti pipeline yang konsisten untuk menjaga kualitas model.</div>
              <div style="height:12px"></div>
              <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 12px;">
                <div class="dk-metric"><b>📝 Input</b><div class="dk-muted">Kamu menulis ulasan.</div></div>
                <div class="dk-metric"><b>🧼 Preprocess</b><div class="dk-muted">Lowercase, regex, stopword, stemming.</div></div>
                <div class="dk-metric"><b>🧠 Vectorize</b><div class="dk-muted">TF-IDF transform.</div></div>
                <div class="dk-metric"><b>✅ Predict</b><div class="dk-muted">SVM menentukan sentimen.</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        lottie_data = _load_lottie_url(
            "https://assets2.lottiefiles.com/packages/lf20_qp1q7mct.json"
        )
        st.markdown("<div class='dk-card'>", unsafe_allow_html=True)
        st.markdown("<h3>Visualisasi Data</h3>", unsafe_allow_html=True)
        st.markdown(
            "<div class='dk-muted'>Ringkasan statistik dan eksplorasi dibuat interaktif agar insight lebih cepat ditemukan.</div>",
            unsafe_allow_html=True,
        )
        if st_lottie is not None and lottie_data is not None:
            st_lottie(lottie_data, height=260, key="home_data")
        else:
            st.info("streamlit_lottie / requests belum tersedia untuk menampilkan animasi.")
        st.markdown("</div>", unsafe_allow_html=True)


def page_dashboard():
    df = _load_data()
    if df.empty:
        st.error("Dataset tidak ditemukan: digitalkorlantas_cleaned_v2.csv")
        return

    required_cols = {"Sentiment", "ulasan_bersih"}
    missing = required_cols.difference(set(df.columns))
    if missing:
        st.error(f"Kolom dataset belum sesuai. Missing: {', '.join(sorted(missing))}")
        return

    total = len(df)
    pos = int((df["Sentiment"].astype(str).str.lower() == "positif").sum())
    neg = int((df["Sentiment"].astype(str).str.lower() == "negatif").sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="dk-card">
              <div class="dk-muted">Total Data</div>
              <div style="font-size:2.0rem; font-weight:800">{total:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        pct = (pos / total * 100.0) if total else 0.0
        st.markdown(
            f"""
            <div class="dk-card">
              <div class="dk-muted">% Positive</div>
              <div style="font-size:2.0rem; font-weight:800; color: var(--good)">{pct:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        pct = (neg / total * 100.0) if total else 0.0
        st.markdown(
            f"""
            <div class="dk-card">
              <div class="dk-muted">% Negative</div>
              <div style="font-size:2.0rem; font-weight:800; color: var(--bad)">{pct:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        dist = (
            df["Sentiment"].astype(str).str.capitalize().value_counts().rename_axis("Sentiment").reset_index(name="Count")
        )
        fig = px.pie(
            dist,
            names="Sentiment",
            values="Count",
            hole=0.45,
            color="Sentiment",
            color_discrete_map={"Positif": "#22c55e", "Negatif": "#ef4444"},
            title="Sentiment Distribution",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#FFFFFF",
            title_font_color="#FFFFFF",
            legend_title_font_color="#FFFFFF",
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        stopwords, _, _ = _get_sastrawi_tools()
        corpus = " ".join(df["ulasan_bersih"].fillna("").astype(str).tolist()).lower()
        tokens = [t for t in corpus.split() if t and len(t) > 2]
        if stopwords is not None:
            tokens = [t for t in tokens if t not in stopwords]
        top = Counter(tokens).most_common(10)
        top_df = pd.DataFrame(top, columns=["Keyword", "Count"])
        fig2 = px.bar(
            top_df,
            x="Count",
            y="Keyword",
            orientation="h",
            title="Top 10 Keywords",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#FFFFFF",
            title_font_color="#FFFFFF",
        )
        fig2.update_traces(marker_color="#00D4FF")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)

    wc_left, wc_right = st.columns(2)
    if WordCloud is None or plt is None:
        st.info("Paket wordcloud/matplotlib belum tersedia untuk menampilkan WordCloud.")
        return

    for col, label in [(wc_left, "Positif"), (wc_right, "Negatif")]:
        subset = df[df["Sentiment"].astype(str).str.lower() == label.lower()]
        text = " ".join(subset["ulasan_bersih"].fillna("").astype(str).tolist())
        wc = WordCloud(
            width=1200,
            height=600,
            background_color="#0E1117",
            colormap="winter" if label == "Positif" else "Reds",
        ).generate(text if text.strip() else "tidak ada data")
        fig = plt.figure(figsize=(8, 4))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        col.markdown(f"<div class='dk-card'><h3>WordCloud {label}</h3>", unsafe_allow_html=True)
        col.pyplot(fig, clear_figure=True, use_container_width=True)
        col.markdown("</div>", unsafe_allow_html=True)


def page_analisis_sentimen():
    model, vectorizer = _load_model_and_vectorizer()

    if model is None or vectorizer is None:
        st.error(
            "Model/Vectorizer tidak bisa dimuat. Pastikan file svm_model_korlantas.pkl dan tfidf_vectorizer_korlantas.pkl ada di folder project."
        )
        return

    st.markdown(
        """
        <div class="dk-card">
          <h3>Analisis Sentimen (AI Core)</h3>
          <div class="dk-muted">Masukkan ulasan, lalu klik <b>Cek Sentimen</b>. Pipeline: Raw → Preprocess → TF‑IDF → SVM.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    user_text = st.text_area(
        "",
        placeholder="Tulis ulasan aplikasi di sini...",
        height=160,
    )

    col_btn, col_hint = st.columns([0.25, 0.75])
    with col_btn:
        clicked = st.button("Cek Sentimen", use_container_width=True)
    with col_hint:
        st.markdown(
            "<div class='dk-muted' style='padding-top: 10px'>Tips: Tulis singkat tapi jelas. Misalnya: “Verifikasi e-KTP selalu gagal, tolong diperbaiki.”</div>",
            unsafe_allow_html=True,
        )

    if not clicked:
        return

    if not user_text.strip():
        st.warning("Teks masih kosong.")
        return

    searching_anim = _load_lottie_url(
        "https://assets9.lottiefiles.com/packages/lf20_4kx2q32n.json"
    )

    placeholder = st.empty()
    with placeholder.container():
        st.markdown("<div class='dk-card'>", unsafe_allow_html=True)
        st.markdown("<div class='dk-muted'>Memproses input...</div>", unsafe_allow_html=True)
        if st_lottie is not None and searching_anim is not None:
            st_lottie(searching_anim, height=160, key="searching")
        else:
            st.info("Memproses...")
        st.markdown("</div>", unsafe_allow_html=True)

    time.sleep(0.4)

    processed = preprocessing_text_complete(user_text)
    if not processed.strip():
        placeholder.empty()
        st.warning("Setelah preprocessing, teks menjadi kosong (kemungkinan berisi stopword saja). Coba tulis ulasan lebih spesifik.")
        return
    X = vectorizer.transform([processed])
    pred = model.predict(X)
    label = _normalize_prediction_label(pred[0] if hasattr(pred, "__len__") else pred)

    placeholder.empty()

    if str(label).lower() == "positif":
        st.snow()
        st.markdown(
            f"""
            <div class="dk-result dk-positive">
              <div class="dk-muted">Hasil Prediksi</div>
              <div style="font-size: 2.0rem; font-weight: 900; color: var(--good)">SENTIMEN POSITIF</div>
              <div class="dk-divider"></div>
              <div class="dk-muted"><b>Preprocessed:</b> {processed if processed else '(kosong)'} </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif str(label).lower() == "negatif":
        st.markdown(
            f"""
            <div class="dk-result dk-negative">
              <div class="dk-muted">Hasil Prediksi</div>
              <div style="font-size: 2.0rem; font-weight: 900; color: var(--bad)">SENTIMEN NEGATIF</div>
              <div class="dk-divider"></div>
              <div class="dk-muted"><b>Preprocessed:</b> {processed if processed else '(kosong)'} </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.warning("Terdeteksi sentimen negatif. Pertimbangkan untuk meninjau penyebab keluhan dari teks ulasan.")
    else:
        st.markdown(
            f"""
            <div class="dk-result">
              <div class="dk-muted">Hasil Prediksi</div>
              <div style="font-size: 1.6rem; font-weight: 900">{label}</div>
              <div class="dk-divider"></div>
              <div class="dk-muted"><b>Preprocessed:</b> {processed if processed else '(kosong)'} </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_eksplorasi_data():
    df = _load_data()
    if df.empty:
        st.error("Dataset tidak ditemukan: digitalkorlantas_cleaned_v2.csv")
        return

    st.markdown(
        """
        <div class="dk-card">
          <h3>Eksplorasi Data</h3>
          <div class="dk-muted">Gunakan filter dan pencarian untuk menelusuri dataset yang sudah dibersihkan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.25, 1, 1])
    with c1:
        q = st.text_input("Cari (content/ulasan_bersih)", value="")
    with c2:
        sentiments = sorted(df["Sentiment"].dropna().astype(str).unique().tolist()) if "Sentiment" in df.columns else []
        sentiment_filter = st.multiselect("Filter Sentiment", options=sentiments, default=sentiments)
    with c3:
        if "score" in df.columns:
            min_score, max_score = int(df["score"].min()), int(df["score"].max())
            score_range = st.slider("Filter Score", min_value=min_score, max_value=max_score, value=(min_score, max_score))
        else:
            score_range = None

    out = df.copy()

    if sentiment_filter and "Sentiment" in out.columns:
        out = out[out["Sentiment"].astype(str).isin(sentiment_filter)]

    if score_range is not None and "score" in out.columns:
        out = out[(out["score"] >= score_range[0]) & (out["score"] <= score_range[1])]

    if q.strip():
        qs = q.strip().lower()
        cols = []
        if "content" in out.columns:
            cols.append("content")
        if "ulasan_bersih" in out.columns:
            cols.append("ulasan_bersih")
        if cols:
            mask = False
            for c in cols:
                mask = mask | out[c].fillna("").astype(str).str.lower().str.contains(qs, regex=False)
            out = out[mask]

    st.markdown(
        f"<div class='dk-muted'>Menampilkan <b>{len(out):,}</b> dari <b>{len(df):,}</b> baris.</div>",
        unsafe_allow_html=True,
    )

    st.dataframe(out, use_container_width=True, hide_index=True)


def page_profil_model():
    st.markdown(
        """
        <div class="dk-card">
          <h3>Profil & Model</h3>
          <div class="dk-muted">Informasi pengembang dan spesifikasi model yang digunakan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1.1])

    with left:
        st.markdown(
            """
            <div class="dk-card">
              <h3>Developer</h3>
              <div style="font-size:1.25rem; font-weight:800">Atep Solihin</div>
              <div class="dk-muted">NIM: <b>301230038</b></div>
              <div class="dk-divider"></div>
              <div class="dk-muted">Fokus: Full-Stack Data Scientist & UI/UX Designer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="dk-card">
              <h3>Model Specs</h3>
              <div class="dk-muted">Algoritma: <b>SVM</b></div>
              <div class="dk-muted">Kernel: <b>RBF</b></div>
              <div class="dk-muted">Vectorizer: <b>TF-IDF</b></div>
              <div class="dk-muted">Accuracy: <b>90.14%</b></div>
              <div class="dk-divider"></div>
              <div class="dk-muted">Inference Flow: <b>Raw → Preprocess → TF‑IDF → SVM</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    _inject_css()

    if StopWordRemoverFactory is None or StemmerFactory is None:
        st.error(
            "Sastrawi tidak terdeteksi. Jalankan aplikasi memakai environment venv project (agar preprocessing sesuai requirement)."
        )
        st.stop()

    st.sidebar.markdown(
        """
        <div style="padding: 10px 8px; border-radius: 16px; border: 1px solid rgba(255,255,255,0.08); background: rgba(255,255,255,0.03)">
          <div style="font-weight:900; font-size: 1.05rem">📡 Digital Korlantas</div>
          <div style="color: rgba(255,255,255,0.70); font-size: 0.9rem">Sentiment Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigasi",
        [
            "🏠 Beranda",
            "📊 Dashboard Statistik",
            "🔍 Analisis Sentimen",
            "📂 Eksplorasi Data",
            "👤 Profil & Model",
        ],
    )

    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    _render_header()
    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)

    if page == "🏠 Beranda":
        page_beranda()
    elif page == "📊 Dashboard Statistik":
        page_dashboard()
    elif page == "🔍 Analisis Sentimen":
        page_analisis_sentimen()
    elif page == "📂 Eksplorasi Data":
        page_eksplorasi_data()
    elif page == "👤 Profil & Model":
        page_profil_model()


if __name__ == "__main__":
    main()
