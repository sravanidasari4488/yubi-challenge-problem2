"""Inject a neutral fixed-income desk theme into Streamlit."""

from __future__ import annotations

import streamlit as st

DESK_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');

  :root {
    --desk-bg: #f3f4f6;
    --desk-card: #ffffff;
    --desk-ink: #1b2230;
    --desk-muted: #5b6475;
    --desk-line: #d8dde6;
    --desk-accent: #243447;
    --desk-ok: #1f6b4a;
    --desk-low: #9a6b16;
    --desk-abs: #8a2f2f;
  }

  html, body, [class*="css"]  {
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    color: var(--desk-ink);
  }

  .stApp {
    background: linear-gradient(180deg, #eef0f3 0%, var(--desk-bg) 40%, #ebecef 100%);
  }

  h1, h2, h3 {
    font-family: "IBM Plex Serif", Georgia, serif !important;
    letter-spacing: -0.01em;
    color: var(--desk-ink) !important;
  }

  .desk-eyebrow {
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.72rem;
    color: var(--desk-muted);
    font-weight: 600;
    margin-bottom: 0.25rem;
  }

  .desk-card {
    background: var(--desk-card);
    border: 1px solid var(--desk-line);
    border-radius: 4px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
  }

  .desk-metric {
    font-size: 1.55rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: var(--desk-ink);
  }

  .desk-metric-label {
    font-size: 0.78rem;
    color: var(--desk-muted);
    margin-bottom: 0.15rem;
  }

  .desk-badge {
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 2px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: #fff;
  }

  .desk-muted { color: var(--desk-muted); font-size: 0.9rem; }

  div[data-testid="stToolbar"] { visibility: hidden; }
</style>
"""


def apply_desk_theme() -> None:
    """Apply CSS once per page render."""
    st.markdown(DESK_CSS, unsafe_allow_html=True)
