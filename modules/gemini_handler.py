"""
ai_handler.py
-------------
Uses the Groq API to recommend Netflix titles
based on a natural-language mood / preference string.
The API key is loaded from the project .env file.
"""

import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# ── Load API key from .env ───────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))
_API_KEY = os.getenv("GROQ_API_KEY", "")


def _configure_groq() -> Groq:
    """Configure and return a Groq client instance."""
    if not _API_KEY or _API_KEY.startswith("your_"):
        raise ValueError(
            "Groq API key not set. "
            "Please add your key to the .env file (GROQ_API_KEY=…)."
        )
    return Groq(api_key=_API_KEY)


def _build_context(df: pd.DataFrame, mood: str, max_titles: int = 200) -> str:
    """
    Build a compact context string from the dataset.
    """
    mood_lower = mood.lower()
    mask = (
        df["description"].str.lower().str.contains(mood_lower, na=False)
        | df["listed_in"].str.lower().str.contains(mood_lower, na=False)
    )
    subset = df[mask]

    if len(subset) < 20:
        subset = df.sample(n=min(max_titles, len(df)), random_state=42)
    else:
        subset = subset.head(max_titles)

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
    Send the user's mood to Groq along with filtered dataset context
    and return a formatted string of 5 recommendations with explanations.
    """
    client = _configure_groq()
    context = _build_context(df, mood)

    prompt = f"""You are a Netflix content expert. A user described what they want to watch:

"{mood}"

Below is a list of titles available on Netflix. Recommend exactly 5 titles from this list that
best match the user's mood. For each title, give:
1. **Title** (Year) — Type
2. A 1-2 sentence explanation of why it fits the mood.

If the mood mentions duration constraints (e.g. "under 2 hours"), respect them.
Only recommend titles from the list provided below.

Available titles:
{context}

Respond in a clean numbered list. Do NOT add any intro or outro text."""

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile", # Using a highly capable model
    )
    return chat_completion.choices[0].message.content
