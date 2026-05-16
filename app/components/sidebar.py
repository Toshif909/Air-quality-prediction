# app/components/sidebar.py
"""
Sidebar navigation component.
Clean emoji-based navigation — no Material Icon tokens.
"""

from __future__ import annotations

import streamlit as st


def render_sidebar() -> str:
    """Render the sidebar and return the selected page name."""

    with st.sidebar:
        # ─── Brand / Logo ─────────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding:1.2rem 0 1.5rem;">
                <div style="font-size:2.2rem; margin-bottom:0.3rem;">🌍</div>
                <h2 style="margin:0; font-size:1.15rem; font-weight:700;
                    color:#e0e0f0; letter-spacing:0.5px;">
                    AQI Dashboard
                </h2>
                <p style="margin:0.2rem 0 0; font-size:0.72rem;
                    color:#8888aa; letter-spacing:1px; text-transform:uppercase;">
                    PM2.5 Forecasting
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<hr style='border:none;border-top:1px solid rgba(255,255,255,0.06);"
            "margin:0 0 1rem;'>",
            unsafe_allow_html=True,
        )

        # ─── Navigation label ────────────────────────────────────
        st.markdown(
            """
            <p style="font-size:0.7rem; color:#7878a0; text-transform:uppercase;
                letter-spacing:1.5px; font-weight:600; margin-bottom:0.5rem;
                padding-left:0.4rem;">
                📌 Navigation
            </p>
            """,
            unsafe_allow_html=True,
        )

        # ─── Page selection ──────────────────────────────────────
        page = st.radio(
            label="Navigate",
            options=[
                "📊 Dashboard",
                "🏆 Model Performance",
                "🔮 Prediction",
                "📈 Visualizations",
                "⚙️ System Info",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown(
            "<hr style='border:none;border-top:1px solid rgba(255,255,255,0.06);"
            "margin:1rem 0;'>",
            unsafe_allow_html=True,
        )

        # ─── Version badge ───────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding-top:2rem;">
                <span style="background:rgba(102,126,234,0.15);
                    color:#667eea; font-size:0.68rem; font-weight:600;
                    padding:0.25rem 0.7rem; border-radius:1rem;
                    letter-spacing:0.5px;">
                    v2.0.0
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ─── Strip emoji prefix to return clean page name ────────────
    page_map = {
        "📊 Dashboard": "Dashboard",
        "🏆 Model Performance": "Model Performance",
        "🔮 Prediction": "Prediction",
        "📈 Visualizations": "Visualizations",
        "⚙️ System Info": "System Info",
    }
    return page_map.get(page, "Dashboard")