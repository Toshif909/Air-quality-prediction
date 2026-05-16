# app/components/prediction_panel.py
"""
Prediction interface component.
All headers use emoji — zero Material Icon tokens.
"""

from __future__ import annotations

import streamlit as st
import numpy as np


def render_prediction_panel() -> None:
    """Render the prediction panel with model selection and input."""

    from app.utils.dashboard_utils import (
        list_saved_models,
        load_model,
        load_x_test,
        load_scaler,
    )

    st.markdown(
        '<p class="section-header">🔮 PM2.5 Prediction Panel</p>',
        unsafe_allow_html=True,
    )

    # ─── Model selection ─────────────────────────────────────────
    models = list_saved_models()

    if not models:
        st.warning("⚠️ No saved models found in the models/ directory.")
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; padding:3rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">🤖</div>
                <h3 style="color:#e0e0f0; margin-bottom:0.5rem;">
                    No Models Available
                </h3>
                <p style="color:#9898bb; font-size:0.9rem;">
                    Train your models first, then return here to run predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    selected_model = st.selectbox(
        "🤖 Select a Model",
        options=models,
        index=0,
        help="Choose a trained model file to use for prediction.",
    )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ─── Input mode ──────────────────────────────────────────────
    st.markdown(
        '<p class="section-header">📥 Input Data</p>',
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Choose input source:",
        options=["📦 Use Test Dataset (X_test)", "✏️ Enter Custom Values"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )

    input_data = None

    if "Test Dataset" in input_mode:
        X_test = load_x_test()
        if X_test is not None:
            st.success(f"✅ Loaded X_test with shape: `{X_test.shape}`")

            max_idx = len(X_test) - 1
            sample_idx = st.slider(
                "🔢 Select sample index",
                min_value=0,
                max_value=max_idx,
                value=0,
                help="Pick a row from the test set to predict.",
            )

            input_data = X_test[sample_idx: sample_idx + 1]

            with st.expander("👁️ Preview Input Data"):
                st.write(f"**Shape:** `{input_data.shape}`")
                if input_data.ndim == 3:
                    import pandas as pd
                    preview = pd.DataFrame(
                        input_data[0],
                        columns=[f"Feature {i+1}" for i in range(input_data.shape[2])],
                    )
                    preview.index = [f"Step {i+1}" for i in range(input_data.shape[1])]
                    st.dataframe(preview, use_container_width=True)
                else:
                    st.write(input_data)
        else:
            st.error(
                "❌ Could not load `X_test.npy`. "
                "Make sure the file exists in `outputs/`."
            )

    else:
        st.markdown(
            """
            <div class="glass-card">
                <p style="color:#9898bb; font-size:0.85rem;">
                    ✏️ Enter comma-separated values below.
                    The values will be reshaped to match the model's expected input.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        raw_input = st.text_area(
            "Enter feature values (comma-separated):",
            placeholder="e.g., 0.12, -0.45, 1.23, 0.67, -0.89, ...",
            height=100,
        )

        if raw_input.strip():
            try:
                values = [float(v.strip()) for v in raw_input.split(",") if v.strip()]
                input_data = np.array(values).reshape(1, -1)
                st.info(f"📐 Parsed {len(values)} values → shape `{input_data.shape}`")
            except Exception as e:
                st.error(f"❌ Could not parse input: {e}")

    # ─── Predict button ──────────────────────────────────────────
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    if st.button("🚀 Run Prediction", use_container_width=True):
        if input_data is None:
            st.error("❌ No input data provided.")
            return

        with st.spinner("⏳ Loading model and predicting..."):
            try:
                model = load_model(selected_model)
                if model is None:
                    st.error(f"❌ Failed to load model: `{selected_model}`")
                    return

                # Flatten 3D input to 2D for scikit-learn models
                predict_input = input_data
                is_sklearn = selected_model.endswith(".joblib") or selected_model.endswith(".pkl")
                if is_sklearn and input_data.ndim == 3:
                    predict_input = input_data.reshape(input_data.shape[0], -1)

                prediction = model.predict(predict_input)

                # Inverse-scale if scaler exists
                scaler = load_scaler()
                if scaler is not None:
                    try:
                        if prediction.ndim == 1:
                            prediction = prediction.reshape(-1, 1)
                        prediction = scaler.inverse_transform(prediction)
                    except Exception:
                        pass  # Use raw prediction if inverse fails

                pred_value = float(prediction.flatten()[0])

                _render_prediction_result(pred_value)

            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
                with st.expander("🐛 Error Details"):
                    st.exception(e)


def _render_prediction_result(value: float) -> None:
    """Display the predicted PT08.S5(O3) sensor value."""

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="aqi-good">
            <div style="font-size:2.5rem; margin-bottom:0.5rem;">📊</div>
            <h2 style="color:#e0e0f0; margin:0 0 0.3rem; font-size:2.5rem;
                font-weight:800;">
                {value:.2f}
            </h2>
            <p style="font-size:1.1rem; font-weight:600; color:#c0c0e0;
                margin:0.3rem 0;">
                Predicted PT08.S5(O3) Sensor Value
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )