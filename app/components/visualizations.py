# app/components/visualizations.py
"""
Visualization / charting component.
All headers use emoji — zero Material Icon tokens.
"""

from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd


def render_visualizations() -> None:
    """Render visualization panel with multiple chart options."""

    from app.utils.dashboard_utils import (
        load_model_metrics,
        metrics_to_dataframe,
        find_column,
        load_x_test,
    )

    st.markdown(
        '<p class="section-header">📈 Visualizations & Analysis</p>',
        unsafe_allow_html=True,
    )

    # ─── Tabs ────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Model Comparison",
        "📉 Feature Analysis",
        "🗺️ Data Distribution",
    ])

    # ═══ Tab 1: Model Comparison ═══════════════════════════════════
    with tab1:
        st.markdown(
            '<p class="section-header">📊 Model Comparison</p>',
            unsafe_allow_html=True,
        )

        raw = load_model_metrics()
        df = metrics_to_dataframe(raw) if raw else None

        if df is None or df.empty:
            st.info("ℹ️ No metrics available for comparison. Train models first.")
            return

        # Filter out extreme outliers (like Linear Regression with terrible R2) to preserve scale
        r2_c = find_column(df, "R2")
        if r2_c:
            df = df[pd.to_numeric(df[r2_c], errors="coerce") >= -1.0]

        model_col = find_column(df, "Model") or df.columns[0]

        # Radar-style summary
        metric_names = ["R2", "MAE", "RMSE"]
        found_metrics = []
        for m in metric_names:
            col = find_column(df, m)
            if col:
                found_metrics.append((m, col))

        if found_metrics:
            try:
                import plotly.graph_objects as go

                st.markdown("#### 🏅 Performance Overview")

                for _, (label, col_name) in enumerate(found_metrics):
                    series = pd.to_numeric(df[col_name], errors="coerce").fillna(0)

                    fig = go.Figure()
                    fig.add_trace(
                        go.Bar(
                            x=df[model_col],
                            y=series,
                            marker=dict(
                                color=series,
                                colorscale="Viridis",
                                cornerradius=4,
                            ),
                            text=[f"{v:.4f}" for v in series],
                            textposition="outside",
                            textfont=dict(size=11, color="#c0c0e0"),
                        )
                    )
                    fig.update_layout(
                        title=dict(
                            text=f"📊 {label} by Model",
                            font=dict(size=14, color="#e0e0f0"),
                            x=0.5,
                        ),
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#a0a0c4"),
                        xaxis=dict(showgrid=False, tickangle=0),
                        yaxis=dict(
                            showgrid=True,
                            gridcolor="rgba(255,255,255,0.04)",
                        ),
                        margin=dict(l=40, r=20, t=50, b=80),
                        height=380,
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"viz_bar_{label}")

            except ImportError:
                st.warning("⚠️ Install `plotly` for interactive charts.")
                for label, col_name in found_metrics:
                    st.markdown(f"**{label}**")
                    chart_df = df[[model_col, col_name]].set_index(model_col)
                    chart_df[col_name] = pd.to_numeric(chart_df[col_name], errors="coerce")
                    st.bar_chart(chart_df)
        else:
            st.info("ℹ️ No plottable metric columns found.")

    # ═══ Tab 2: Feature Analysis ═══════════════════════════════════
    with tab2:
        st.markdown(
            '<p class="section-header">📉 Feature Analysis</p>',
            unsafe_allow_html=True,
        )

        X_test = load_x_test()

        if X_test is None:
            st.info("ℹ️ Load X_test data to view feature analysis.")
            return

        st.markdown(
            f"""
            <div class="glass-card">
                <p style="color:#a0a0c4; font-size:0.88rem;">
                    📦 <b>X_test shape:</b> <code>{X_test.shape}</code><br>
                    📐 <b>Dimensions:</b> {X_test.ndim}D array
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Flatten for analysis if 3D
        if X_test.ndim == 3:
            flat = X_test.reshape(-1, X_test.shape[-1])
        else:
            flat = X_test

        feature_names = [
            'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)', 'PT08.S2(NMHC)', 
            'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'T', 'RH', 'AH', 
            'PM2.5_lag_1', 'PM2.5_lag_3', 'PM2.5_lag_6', 'PM2.5_lag_12', 'PM2.5_lag_24', 
            'rolling_mean_6', 'rolling_std_6', 'rolling_mean_12', 'rolling_std_12', 
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
        ]
        cols = feature_names if flat.shape[1] == len(feature_names) else [f"Feature {i+1}" for i in range(flat.shape[1])]

        feat_df = pd.DataFrame(flat, columns=cols)

        # Stats table
        st.markdown("#### 📋 Feature Statistics")
        st.dataframe(
            feat_df.describe().T.round(4),
            use_container_width=True,
        )

        # Distribution
        st.markdown("#### 📊 Feature Distributions")
        selected_feat = st.selectbox(
            "Select a feature to plot:",
            options=feat_df.columns.tolist(),
            index=0,
        )

        try:
            import plotly.express as px

            fig = px.histogram(
                feat_df,
                x=selected_feat,
                nbins=50,
                title=f"📊 Distribution of {selected_feat}",
                color_discrete_sequence=["#667eea"],
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#a0a0c4"),
                title_font=dict(color="#e0e0f0"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True, key="feat_hist")
        except ImportError:
            st.bar_chart(feat_df[selected_feat].value_counts().head(30))

    # ═══ Tab 3: Data Distribution ══════════════════════════════════
    with tab3:
        st.markdown(
            '<p class="section-header">🗺️ Data Distribution</p>',
            unsafe_allow_html=True,
        )

        X_test = load_x_test()

        if X_test is None:
            st.info("ℹ️ No test data available.")
            return

        if X_test.ndim == 3:
            flat = X_test.reshape(-1, X_test.shape[-1])
        else:
            flat = X_test

        feature_names = [
            'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)', 'PT08.S2(NMHC)', 
            'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'T', 'RH', 'AH', 
            'PM2.5_lag_1', 'PM2.5_lag_3', 'PM2.5_lag_6', 'PM2.5_lag_12', 'PM2.5_lag_24', 
            'rolling_mean_6', 'rolling_std_6', 'rolling_mean_12', 'rolling_std_12', 
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos'
        ]
        cols = feature_names if flat.shape[1] == len(feature_names) else [f"Feature {i+1}" for i in range(flat.shape[1])]

        feat_df = pd.DataFrame(flat, columns=cols)

        # Correlation heatmap
        st.markdown("#### 🔗 Feature Correlation Matrix")

        try:
            import plotly.express as px

            corr = feat_df.corr().round(3)
            fig = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                title="🔗 Correlation Heatmap",
                aspect="auto",
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#a0a0c4", size=10),
                title_font=dict(color="#e0e0f0"),
                height=500,
                margin=dict(l=60, r=20, t=50, b=60),
            )
            st.plotly_chart(fig, use_container_width=True, key="corr_heatmap")
        except ImportError:
            st.dataframe(feat_df.corr().round(3), use_container_width=True)

        # Box plot
        st.markdown("#### 📦 Feature Box Plots")

        try:
            import plotly.express as px

            # Show first 8 features max
            box_cols = feat_df.columns[:8].tolist()
            melted = feat_df[box_cols].melt(var_name="Feature", value_name="Value")

            fig = px.box(
                melted,
                x="Feature",
                y="Value",
                color="Feature",
                title="📦 Value Ranges per Feature",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#a0a0c4"),
                title_font=dict(color="#e0e0f0"),
                showlegend=False,
                height=400,
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            )
            st.plotly_chart(fig, use_container_width=True, key="box_plot")
        except ImportError:
            st.info("ℹ️ Install `plotly` for box plots.")