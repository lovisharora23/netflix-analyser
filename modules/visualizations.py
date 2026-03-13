"""
visualizations.py
-----------------
Four Plotly charts for the Netflix dashboard:
  1. Genre distribution bar chart
  2. Content added per year line chart
  3. Top-10 countries choropleth map
  4. Movies vs TV Shows pie chart
All charts use a dark Netflix-inspired colour scheme.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ── Netflix-themed palette ───────────────────────────────────────────────────
NETFLIX_RED = "#E50914"
NETFLIX_BLACK = "#141414"
NETFLIX_DARK = "#1a1a2e"
NETFLIX_GRAY = "#B3B3B3"
ACCENT_COLORS = ["#E50914", "#B20710", "#F5F5F1", "#46D369", "#FFD700"]

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E5E5E5", family="Helvetica Neue, Arial, sans-serif"),
    margin=dict(l=40, r=40, t=60, b=40),
)


def _apply_defaults(fig: go.Figure) -> go.Figure:
    """Apply shared dark-theme layout defaults to any figure."""
    fig.update_layout(**_LAYOUT_DEFAULTS)
    return fig


# ── 1. Genre distribution ───────────────────────────────────────────────────
def genre_distribution_chart(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of the most common genres."""
    genres = (
        df["listed_in"]
        .str.split(", ")
        .explode()
        .str.strip()
        .value_counts()
        .head(top_n)
        .sort_values()
        .reset_index()
    )
    genres.columns = ["genre", "count"]

    fig = px.bar(
        genres,
        x="count",
        y="genre",
        orientation="h",
        labels={"count": "Number of Titles", "genre": "Genre"},
        title=f"Top {top_n} Genres on Netflix",
        color="count",
        color_continuous_scale=["#831010", NETFLIX_RED, "#FFD700"],
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    fig.update_traces(
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Titles: %{x}<extra></extra>",
    )
    return _apply_defaults(fig)



# ── 2. Content added per year ────────────────────────────────────────────────
def content_per_year_chart(df: pd.DataFrame) -> go.Figure:
    """Line chart showing how many titles were added each year."""
    yearly = (
        df.dropna(subset=["year_added"])
        .groupby(["year_added", "type"])
        .size()
        .reset_index(name="count")
    )

    fig = px.line(
        yearly,
        x="year_added",
        y="count",
        color="type",
        title="Content Added to Netflix Per Year",
        labels={"year_added": "Year", "count": "Titles Added", "type": "Type"},
        markers=True,
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#46D369"},
    )
    fig.update_traces(line=dict(width=3))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)")
    return _apply_defaults(fig)


# ── 3. Top-10 countries choropleth ───────────────────────────────────────────
def top_countries_map(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Choropleth map highlighting the top content-producing countries."""
    countries = (
        df["country"]
        .str.split(", ")
        .explode()
        .str.strip()
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    countries.columns = ["country", "count"]

    fig = px.choropleth(
        countries,
        locations="country",
        locationmode="country names",
        color="count",
        title=f"Top {top_n} Countries by Content Volume",
        color_continuous_scale=["#1a1a2e", NETFLIX_RED, "#FFD700"],
        labels={"count": "Titles"},
    )
    fig.update_geos(
        bgcolor="rgba(0,0,0,0)",
        landcolor="#2a2a3e",
        showocean=True,
        oceancolor="#0e0e1a",
        showframe=False,
        coastlinecolor="#333",
    )
    fig.update_layout(coloraxis_colorbar=dict(tickfont=dict(color="#ccc")))
    return _apply_defaults(fig)


# ── 4. Movies vs TV Shows pie chart ─────────────────────────────────────────
def type_pie_chart(df: pd.DataFrame) -> go.Figure:
    """Donut chart comparing Movie vs TV Show counts."""
    counts = df["type"].value_counts().reset_index()
    counts.columns = ["type", "count"]

    fig = px.pie(
        counts,
        values="count",
        names="type",
        title="Movies vs TV Shows",
        hole=0.5,
        color="type",
        color_discrete_map={"Movie": NETFLIX_RED, "TV Show": "#46D369"},
    )
    fig.update_traces(
        textinfo="label+percent",
        textfont_size=14,
        marker=dict(line=dict(color=NETFLIX_BLACK, width=2)),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    )
    return _apply_defaults(fig)
