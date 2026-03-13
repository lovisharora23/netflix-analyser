"""
data_loader.py
--------------
Loads, cleans, and caches the Netflix titles dataset.
Handles nulls, parses dates, explodes genres, and engineers a content_age column.
"""

import os
import pandas as pd
import streamlit as st
from datetime import datetime


# ── Path to the CSV (relative to project root) ──────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "netflix_titles.csv")


@st.cache_data(show_spinner="Loading Netflix data …")
def load_data() -> pd.DataFrame:
    """Read the raw CSV and return a cleaned DataFrame (cached by Streamlit)."""
    df = pd.read_csv(DATA_PATH)
    df = _clean(df)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning / feature-engineering steps."""

    # ── Handle missing values ────────────────────────────────────────────────
    df["director"] = df["director"].fillna("Unknown")
    df["cast"] = df["cast"].fillna("Unknown")
    df["country"] = df["country"].fillna("Unknown")
    df["date_added"] = df["date_added"].str.strip()
    df["rating"] = df["rating"].fillna("Not Rated")
    df["duration"] = df["duration"].fillna("Unknown")

    # ── Parse dates ──────────────────────────────────────────────────────────
    df["date_added"] = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month

    # ── Engineer content_age (years since release) ───────────────────────────
    current_year = datetime.now().year
    df["content_age"] = current_year - df["release_year"]

    # ── Clean listed_in (genres) ─────────────────────────────────────────────
    df["listed_in"] = df["listed_in"].fillna("")

    # ── Duration minutes (for movies) ────────────────────────────────────────
    df["duration_min"] = (
        df["duration"]
        .str.extract(r"(\d+)", expand=False)
        .astype(float)
    )

    # ── Number of seasons (for TV shows) ─────────────────────────────────────
    df["seasons"] = (
        df["duration"]
        .str.extract(r"(\d+)", expand=False)
        .where(df["type"] == "TV Show")
        .astype(float)
    )

    return df


@st.cache_data(show_spinner=False)
def get_exploded_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with one row per title × genre combination."""
    exploded = df.assign(genre=df["listed_in"].str.split(", ")).explode("genre")
    exploded["genre"] = exploded["genre"].str.strip()
    return exploded


@st.cache_data(show_spinner=False)
def get_unique_genres(df: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique genre names."""
    genres = df["listed_in"].str.split(", ").explode().str.strip().dropna().unique()
    return sorted(genres)


@st.cache_data(show_spinner=False)
def get_unique_countries(df: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique country names."""
    countries = df["country"].str.split(", ").explode().str.strip().dropna().unique()
    return sorted(countries)
