"""
recommender.py
--------------
Content-based recommender using TF-IDF on (description + listed_in + cast)
and cosine similarity to find the most similar titles.
"""

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_resource(show_spinner="Building recommendation engine …")
def _build_tfidf(df: pd.DataFrame):
    """Build and cache the TF-IDF matrix and vectorizer."""
    # Combine relevant text columns into a single "soup"
    df = df.copy()
    df["soup"] = (
        df["description"].fillna("")
        + " "
        + df["listed_in"].fillna("")
        + " "
        + df["cast"].fillna("")
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10_000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    return tfidf_matrix, df


def get_recommendations(
    title: str,
    df: pd.DataFrame,
    n: int = 5,
) -> pd.DataFrame:
    """
    Return the top-N most similar titles for a given title.

    Parameters
    ----------
    title : str  — exact title string to look up
    df    : pd.DataFrame — the cleaned Netflix DataFrame
    n     : int  — number of recommendations to return

    Returns
    -------
    pd.DataFrame with columns:
        title, type, listed_in, release_year, description, similarity_score
    """
    tfidf_matrix, indexed_df = _build_tfidf(df)

    # Find the index of the queried title (case-insensitive)
    mask = indexed_df["title"].str.lower() == title.lower()
    if not mask.any():
        return pd.DataFrame()  # title not found

    idx = mask.idxmax()

    # Compute cosine similarity between the target and all other titles
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    # Build a scored DataFrame, drop the query title itself
    scored = indexed_df.copy()
    scored["similarity_score"] = sim_scores
    scored = scored[scored.index != idx]

    # Return the top-N results
    top = (
        scored.nlargest(n, "similarity_score")[
            ["title", "type", "listed_in", "release_year", "description", "similarity_score"]
        ]
        .reset_index(drop=True)
    )
    top["similarity_score"] = top["similarity_score"].round(4)
    return top
