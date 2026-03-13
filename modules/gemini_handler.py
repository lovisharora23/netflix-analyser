"""
gemini_handler.py
-----------------
Uses the free Gemini 1.5 Flash API to recommend Netflix titles
based on a natural-language mood / preference string.
The API key is loaded from the project .env file.
"""

import os
import json
import pandas as pd
from dotenv import load_dotenv
import google.generativeai as genai

# ── Load API key from .env ───────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))
_API_KEY = os.getenv("GEMINI_API_KEY", "")


def _configure_gemini() -> genai.GenerativeModel:
    """Configure and return a Gemini 1.5 Flash model instance."""
    if not _API_KEY or _API_KEY == "your_gemini_api_key_here":
        raise ValueError(
            "Gemini API key not set. "
            "Please add your key to the .env file (GEMINI_API_KEY=…)."
        )
    genai.configure(api_key=_API_KEY)
    model = genai.GenerativeModel("gemini-flash-latest")
    return model


def _build_context(df: pd.DataFrame, mood: str, max_titles: int = 150) -> str:
    """
    Build a compact context string from the dataset.
    We send a representative sample so the prompt stays within token limits.
    """
    # Keyword-filter: keep titles whose description or genre loosely matches the mood
    mood_lower = mood.lower()
    mask = (
        df["description"].str.lower().str.contains(mood_lower, na=False)
        | df["listed_in"].str.lower().str.contains(mood_lower, na=False)
    )
    subset = df[mask]

    # If the keyword filter yields too few results, fall back to a random sample
    if len(subset) < 20:
        subset = df.sample(n=min(max_titles, len(df)), random_state=42)
    else:
        subset = subset.head(max_titles)

    # Build a condensed text list
    lines: list[str] = []
    for _, row in subset.iterrows():
        duration = row.get("duration", "N/A")
        lines.append(
            f"• {row['title']} ({row['type']}, {row['release_year']}) "
            f"[{row['listed_in']}] — {duration} — {row['description'][:120]}"
        )
    return "\n".join(lines)


def get_mood_recommendations(df: pd.DataFrame, mood: str) -> str:
    """
    Send the user's mood to Gemini along with filtered dataset context
    and return a formatted string of 5 recommendations with explanations.

    Parameters
    ----------
    df   : pd.DataFrame — the cleaned Netflix dataset
    mood : str — free-text mood description, e.g. "dark thriller under 2 hours"

    Returns
    -------
    str — Gemini's response with 5 recommended titles and short explanations.
    """
    model = _configure_gemini()
    context = _build_context(df, mood)

    prompt = f"""You are a Netflix content expert. A user described what they want to watch:

"{mood}"

Below is a list of titles available on Netflix. Recommend exactly 5 titles that
best match the user's mood. For each title, give:
1. **Title** (Year) — Type
2. A 1-2 sentence explanation of why it fits the mood.

If the mood mentions duration constraints (e.g. "under 2 hours"), respect them.
Only recommend titles from the list below.

Available titles:
{context}

Respond in a clean numbered list. Do NOT add any extra commentary outside the list."""

    response = model.generate_content(prompt)
    return response.text
