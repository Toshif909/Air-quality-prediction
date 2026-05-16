# app/components/metrics_dashboard.py
"""
Model metrics display component.
All section headers use emoji — zero Material Icon tokens.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np


def render_metrics_dashboard() -> None:
    """Render the full model-performance metrics view."""

    from app.utils.dashboard_utils import (
        load_model_metrics,
        metrics_to_dataframe,
        find_column,
    )

    st.markdown(
        '<p class="section-header">🏆 Model Performance Metrics</p>',
        unsafe_allow_html=True,
    )

    # ─── Load data ────────────────────────────────────────────────
    raw = load_model_metrics()

    if not raw:
        st.warning("⚠️ No model metrics found. Train models first.")
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:3rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">📭</div>
                <h3 style="color:#e0e0f0; margin-bottom:0.5rem;">
                    No Metrics Available
                </h3>
                <p style="color:#9898bb; font-size:0.9rem;">
                    Run the training pipeline to generate model metrics.<br>
                    Results will appear here automatically.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    df = metrics_to_dataframe(raw)

    if df is None or df.empty:
        st.error("❌ Could not parse metrics into a table.")
        return

    # ─── Summary cards ────────────────────────────────────────────
    _render_summary_cards(df)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ─── Detailed table ──────────────────────────────────────────
    _render_metrics_table(df)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ─── Bar charts ──────────────────────────────────────────────
    _render_comparison_charts(df)


# ─────────────────────────────────────────────────────────────────────
# SUMMARY CARDS
# ─────────────────────────────────────────────────────────────────────

def _render_summary_cards(df: pd.DataFrame) -> None:
    from app.utils.dashboard_utils import find_column

    st.markdown(
        '<p class="section-header">📊 Quick Summary</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    # Total models
    with c1:
        _stat_card("🤖", str(len(df)), "Total Models", "Trained & evaluated")

    # Best R²
    r2_col = find_column(df, "R2")
    with c2:
        if r2_col:
            s = pd.to_numeric(df[r2_col], errors="coerce").dropna()
            if not s.empty:
                best_idx = s.idxmax()
                model_col = find_column(df, "Model") or df.columns[0]
                best_name = df.loc[best_idx, model_col] if model_col in df.columns else "—"
                _stat_card("🎯", f"{s.max():.4f}", "Best R²", str(best_name))
            else:
                _stat_card("🎯", "—", "Best R²", "N/A")
        else:
            _stat_card("🎯", "—", "Best R²", "Column not found")

    # Lowest MAE
    mae_col = find_column(df, "MAE")
    with c3:
        if mae_col:
            s = pd.to_numeric(df[mae_col], errors="coerce").dropna()
            if not s.empty:
                _stat_card("📉", f"{s.min():.4f}", "Lowest MAE", "Best accuracy")
            else:
                _stat_card("📉", "—", "Lowest MAE", "N/A")
        else:
            _stat_card("📉", "—", "Lowest MAE", "Column not found")

    # Lowest RMSE
    rmse_col = find_column(df, "RMSE")
    with c4:
        if rmse_col:
            s = pd.to_numeric(df[rmse_col], errors="coerce").dropna()
            if not s.empty:
                _stat_card("📏", f"{s.min():.4f}", "Lowest RMSE", "Best precision")
            else:
                _stat_card("📏", "—", "Lowest RMSE", "N/A")
        else:
            _stat_card("📏", "—", "Lowest RMSE", "Column not found")


def _stat_card(icon: str, value: str, label: str, sub: str = "") -> None:
    sub_html = f'<div class="stat-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-icon">{icon}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-label">{label}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────
# METRICS TABLE
# ─────────────────────────────────────────────────────────────────────

def _render_metrics_table(df: pd.DataFrame) -> None:
    st.markdown(
        '<p class="section-header">📋 Detailed Metrics Table</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="glass-card">
            <p style="color:#9898bb; font-size:0.82rem; margin-bottom:0.8rem;">
                📌 Click a column header to sort. All metrics from evaluated models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.download_button(
        label="📥 Download Metrics CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="model_metrics.csv",
        mime="text/csv",
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Style numeric columns
    styled = df.copy()
    numeric_cols = styled.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        styled[col] = styled[col].apply(
            lambda x: f"{x:.3f}" if pd.notna(x) else "—"
        )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=min(400, 50 + len(df) * 38),
    )


# ─────────────────────────────────────────────────────────────────────
# COMPARISON CHARTS
# ─────────────────────────────────────────────────────────────────────

def _render_comparison_charts(df: pd.DataFrame) -> None:
    from app.utils.dashboard_utils import find_column

    st.markdown(
        '<p class="section-header">📊 Model Comparison Charts</p>',
        unsafe_allow_html=True,
    )

    # Filter out extreme outliers (like Linear Regression with terrible R2) to preserve scale
    r2_c = find_column(df, "R2")
    if r2_c:
        df = df[pd.to_numeric(df[r2_c], errors="coerce") >= -1.0]

    model_col = find_column(df, "Model") or df.columns[0]
    metric_targets = ["R2", "MAE", "RMSE", "MAPE"]

    available = []
    for m in metric_targets:
        col = find_column(df, m)
        if col:
            available.append((m, col))

    if not available:
        st.info("ℹ️ No numeric metric columns found to chart.")
        return

    try:
        import plotly.graph_objects as go
        _chart_with_plotly(df, model_col, available, go)
    except ImportError:
        _chart_with_streamlit(df, model_col, available)


def _chart_with_plotly(
    df: pd.DataFrame,
    model_col: str,
    available: list[tuple[str, str]],
    go,
) -> None:
    cols = st.columns(min(len(available), 2))

    colors = [
        ["#667eea", "#764ba2"],
        ["#f093fb", "#f5576c"],
        ["#4facfe", "#00f2fe"],
        ["#43e97b", "#38f9d7"],
    ]

    for idx, (label, col_name) in enumerate(available):
        series = pd.to_numeric(df[col_name], errors="coerce").fillna(0)
        color = colors[idx % len(colors)]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=df[model_col],
                y=series,
                marker=dict(
                    color=series,
                    colorscale=[[0, color[0]], [1, color[1]]],
                    line=dict(width=0),
                    cornerradius=4,
                ),
                text=[f"{v:.4f}" for v in series],
                textposition="outside",
                textfont=dict(size=11, color="#c0c0e0"),
            )
        )

        fig.update_layout(
            title=dict(
                text=f"📊 {label}",
                font=dict(size=15, color="#e0e0f0"),
                x=0.5,
            ),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#a0a0c4"),
            xaxis=dict(
                showgrid=False,
                tickangle=0,
                tickfont=dict(size=10),
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="rgba(255,255,255,0.04)",
                zeroline=False,
            ),
            margin=dict(l=40, r=20, t=50, b=80),
            height=370,
            bargap=0.35,
        )

        with cols[idx % 2]:
            st.plotly_chart(fig, use_container_width=True, key=f"metric_chart_{label}")


def _chart_with_streamlit(
    df: pd.DataFrame,
    model_col: str,
    available: list[tuple[str, str]],
) -> None:
    for label, col_name in available:
        st.markdown(f"**📊 {label}**")
        chart_df = df[[model_col, col_name]].copy()
        chart_df[col_name] = pd.to_numeric(chart_df[col_name], errors="coerce")
        chart_df = chart_df.set_index(model_col)
        st.bar_chart(chart_df)