"""
app.py
------
Netflix Content Analyzer — Streamlit multi-page application.
Pages:
  1. 📊 Dashboard   — interactive Plotly charts with filters
  2. 🤖 AI Recommender — mood-based recommendations via Gemini 1.5 Flash
  3. 🔍 Title Search — search a title and see TF-IDF similar titles
"""

import streamlit as st
import pandas as pd

# ── Local modules ────────────────────────────────────────────────────────────
from modules.data_loader import load_data, get_unique_genres, get_unique_countries
from modules.visualizations import (
    genre_distribution_chart,
    content_per_year_chart,
    top_countries_map,
    type_pie_chart,
)
from modules.recommender import get_recommendations
from modules.gemini_handler import get_mood_recommendations

# ─────────────────────────────────────────────────────────────────────────────
# Page config & custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Netflix Content Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Netflix-themed dark CSS
st.markdown(
    """
    <style>
    /* ── Global ────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;600;700&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #141414;
        color: #E5E5E5;
        font-family: 'Inter', sans-serif;
    }
    [data-testid="stSidebar"] {
        background-color: #1a1a2e !important;
        border-right: 1px solid #E5091433;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label {
        color: #E5E5E5 !important;
    }
    h1, h2, h3 { color: #FFFFFF; }

    /* ── Header banner ─────────────────────────────── */
    .netflix-header {
        background: linear-gradient(90deg, #E50914 0%, #B20710 50%, #141414 100%);
        padding: 1.2rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .netflix-header h1 {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 2.6rem;
        letter-spacing: 3px;
        margin: 0;
        color: #fff;
    }
    .netflix-header p {
        margin: 0;
        color: #ffffffcc;
        font-size: 1rem;
    }

    /* ── Metric cards ──────────────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, #1f1f3a 0%, #141414 100%);
        border: 1px solid #E5091444;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
    }
    .metric-card h2 {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 2.4rem;
        color: #E50914;
        margin: 0;
    }
    .metric-card p {
        color: #B3B3B3;
        margin: 0.2rem 0 0;
        font-size: 0.9rem;
    }

    /* ── Result cards ──────────────────────────────── */
    .rec-card {
        background: #1f1f3a;
        border-left: 4px solid #E50914;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .rec-card h4 {
        margin: 0 0 0.3rem;
        color: #fff;
    }
    .rec-card p {
        margin: 0;
        color: #B3B3B3;
        font-size: 0.88rem;
    }
    .sim-badge {
        display: inline-block;
        background: #E50914;
        color: #fff;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-left: 0.5rem;
    }

    /* ── Selectbox / inputs ────────────────────────── */
    .stSelectbox > div > div,
    .stTextInput > div > div > input,
    .stTextArea textarea {
        background-color: #1f1f3a !important;
        color: #E5E5E5 !important;
        border: 1px solid #E5091444 !important;
        border-radius: 8px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #E50914, #B20710);
        color: #fff;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 2rem;
        font-weight: 700;
        transition: transform 0.15s;
    }
    .stButton > button:hover {
        transform: scale(1.04);
        color: #fff;
    }

    /* ── Hide Streamlit branding ───────────────────── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Load data once ───────────────────────────────────────────────────────────
df = load_data()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 Netflix Analyzer")
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "🤖 AI Recommender", "🔍 Title Search"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Built with Streamlit + Plotly + Gemini")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Dashboard
# ═════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    # Header
    st.markdown(
        '<div class="netflix-header">'
        "<div><h1>NETFLIX DASHBOARD</h1>"
        "<p>Explore the Netflix catalogue through interactive charts</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Filters ──────────────────────────────────────────────────────────────
    with st.expander("🎛️ Filters", expanded=False):
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            type_filter = st.multiselect(
                "Type", options=["Movie", "TV Show"], default=["Movie", "TV Show"]
            )
        with col_f2:
            all_genres = get_unique_genres(df)
            genre_filter = st.multiselect("Genres", options=all_genres, default=[])
        with col_f3:
            year_range = st.slider(
                "Release Year",
                int(df["release_year"].min()),
                int(df["release_year"].max()),
                (int(df["release_year"].min()), int(df["release_year"].max())),
            )

    # Apply filters
    filtered = df[df["type"].isin(type_filter)]
    filtered = filtered[
        (filtered["release_year"] >= year_range[0])
        & (filtered["release_year"] <= year_range[1])
    ]
    if genre_filter:
        mask = filtered["listed_in"].apply(
            lambda g: any(gen in g for gen in genre_filter)
        )
        filtered = filtered[mask]

    # ── KPI cards ────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="metric-card"><h2>{len(filtered):,}</h2><p>Total Titles</p></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="metric-card"><h2>{filtered[filtered["type"]=="Movie"].shape[0]:,}</h2><p>Movies</p></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="metric-card"><h2>{filtered[filtered["type"]=="TV Show"].shape[0]:,}</h2><p>TV Shows</p></div>',
            unsafe_allow_html=True,
        )
    with k4:
        n_countries = filtered["country"].str.split(", ").explode().nunique()
        st.markdown(
            f'<div class="metric-card"><h2>{n_countries}</h2><p>Countries</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ── Charts ───────────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(genre_distribution_chart(filtered), use_container_width=True)
    with c2:
        st.plotly_chart(type_pie_chart(filtered), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(content_per_year_chart(filtered), use_container_width=True)
    with c4:
        st.plotly_chart(top_countries_map(filtered), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — AI Recommender (Gemini)
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Recommender":
    st.markdown(
        '<div class="netflix-header">'
        "<div><h1>AI RECOMMENDER</h1>"
        "<p>Describe your mood and let Gemini pick the perfect titles</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    mood = st.text_area(
        "What are you in the mood for?",
        placeholder="e.g. dark thriller under 2 hours, feel-good comedy with strong female lead …",
        height=100,
    )

    if st.button("🔮 Get Recommendations"):
        if not mood.strip():
            st.warning("Please describe what you'd like to watch.")
        else:
            with st.spinner("Asking Gemini for recommendations …"):
                try:
                    result = get_mood_recommendations(df, mood)
                    st.markdown("### 🎯 Gemini's Picks")
                    st.markdown(result)
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Something went wrong: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Title Search
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Title Search":
    st.markdown(
        '<div class="netflix-header">'
        "<div><h1>TITLE SEARCH</h1>"
        "<p>Look up any Netflix title and discover similar content</p></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Searchable selectbox of all titles
    all_titles = sorted(df["title"].dropna().unique().tolist())
    search_query = st.selectbox(
        "Search for a title",
        options=[""] + all_titles,
        index=0,
        placeholder="Start typing a title …",
    )

    if search_query:
        # ── Show title details ───────────────────────────────────────────────
        info = df[df["title"] == search_query].iloc[0]

        st.markdown("### 📄 Title Details")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown(
                f"""
                <div class="rec-card">
                <h4>{info['title']}</h4>
                <p><b>Type:</b> {info['type']}</p>
                <p><b>Director:</b> {info['director']}</p>
                <p><b>Cast:</b> {info['cast'][:200]}{'…' if len(str(info['cast'])) > 200 else ''}</p>
                <p><b>Country:</b> {info['country']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with d2:
            st.markdown(
                f"""
                <div class="rec-card">
                <h4>More Info</h4>
                <p><b>Rating:</b> {info['rating']}</p>
                <p><b>Duration:</b> {info['duration']}</p>
                <p><b>Release Year:</b> {info['release_year']}</p>
                <p><b>Genres:</b> {info['listed_in']}</p>
                <p><b>Description:</b> {info['description']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Similar titles (TF-IDF) ─────────────────────────────────────────
        st.markdown("### 🔗 Similar Titles")
        with st.spinner("Computing similarities …"):
            recs = get_recommendations(search_query, df, n=5)

        if recs.empty:
            st.info("No similar titles found.")
        else:
            for _, row in recs.iterrows():
                st.markdown(
                    f"""
                    <div class="rec-card">
                    <h4>{row['title']}
                        <span class="sim-badge">{row['similarity_score']:.2%} match</span>
                    </h4>
                    <p><b>{row['type']}</b> · {row['release_year']} · {row['listed_in']}</p>
                    <p>{row['description'][:200]}{'…' if len(str(row['description'])) > 200 else ''}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
