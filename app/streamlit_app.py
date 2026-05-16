# app/streamlit_app.py
"""
🌍 Real‑Time Air Quality Prediction Dashboard
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Production‑quality Streamlit analytics dashboard.
Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# ─── Ensure project root + app package are importable ─────────────────
_APP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent
for p in (_PROJECT_ROOT, str(_PROJECT_ROOT / "src"), str(_APP_DIR.parent)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ─── Page config (MUST be the first Streamlit call) ───────────────────
st.set_page_config(
    page_title="AQI Dashboard · PM2.5 Forecasting",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═════════════════════════════════════════════════════════════════════════
# CSS BUILDER (defined BEFORE any call)
# ═════════════════════════════════════════════════════════════════════════

def _build_css() -> str:
    return """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');

html, body, [class*="st-"] { font-family:'Inter',sans-serif; }

/* Force Material Icons to use the CDN font instead of the local bundled one */
.material-symbols-rounded,
[data-testid="stIconMaterial"],
[class*="stIcon"] {
    font-family: 'Material Symbols Rounded', sans-serif !important;
    font-variation-settings: 'FILL' 1, 'wght' 400, 'GRAD' 0, 'opsz' 24;
}

/* Fallback: if the font still fails, at least hide the ugly text like 'keyboard_arrow_right' */
[data-testid="stIconMaterial"] {
    max-width: 1.25rem;
    overflow: hidden;
    white-space: nowrap;
    text-indent: 0;
    vertical-align: middle;
}

.stApp {
    background: linear-gradient(160deg,#0b0b1e 0%,#141432 40%,#1a1a3e 100%);
    min-height:100vh;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#10102a 0%,#161638 100%);
    border-right:1px solid rgba(255,255,255,0.04);
}
[data-testid="stSidebar"] * { color:#d0d0e8 !important; }
[data-testid="stSidebar"] .stRadio > label { display:none; }
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    padding:0.55rem 0.8rem;border-radius:0.5rem;margin-bottom:2px;
    transition:background 0.2s;font-size:0.88rem;
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background:rgba(102,126,234,0.12);
}
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
    background:rgba(102,126,234,0.22);
    border-left:3px solid #667eea;
}

.section-header {
    font-size:1.4rem;font-weight:700;color:#e0e0f0;
    margin-bottom:1rem;padding-bottom:0.5rem;
    border-bottom:2px solid rgba(102,126,234,0.25);
}

.glass-card {
    background:rgba(255,255,255,0.03);
    border-radius:0.85rem;padding:1.4rem;
    border:1px solid rgba(255,255,255,0.06);
    backdrop-filter:blur(14px);
    margin-bottom:0.8rem;
    transition:transform 0.2s,box-shadow 0.2s;
}
.glass-card:hover {
    transform:translateY(-2px);
    box-shadow:0 8px 28px rgba(102,126,234,0.12);
}

.stat-card {
    background:linear-gradient(135deg,rgba(102,126,234,0.10),rgba(167,139,250,0.08));
    border-radius:0.85rem;padding:1.6rem 1rem;text-align:center;
    border:1px solid rgba(255,255,255,0.06);
    backdrop-filter:blur(14px);
    transition:transform 0.25s,box-shadow 0.25s;
    height:100%;
}
.stat-card:hover {
    transform:translateY(-4px);
    box-shadow:0 10px 36px rgba(102,126,234,0.22);
}
.stat-icon { font-size:1.5rem;margin-bottom:0.3rem; }
.stat-value {
    font-size:2rem;font-weight:800;
    background:linear-gradient(90deg,#667eea,#a78bfa);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    word-break:break-word;
}
.stat-label {
    font-size:0.72rem;color:#9898bb;text-transform:uppercase;
    letter-spacing:1.2px;margin-top:0.4rem;font-weight:700;
}
.stat-sub { font-size:0.72rem;color:#7878a0;margin-top:0.2rem; }

.aqi-good {
    background:linear-gradient(135deg,rgba(0,200,83,0.14),rgba(0,230,118,0.07));
    border:1px solid rgba(0,200,83,0.30);border-radius:0.85rem;padding:2rem;text-align:center;
}
.aqi-moderate {
    background:linear-gradient(135deg,rgba(255,193,7,0.14),rgba(255,235,59,0.07));
    border:1px solid rgba(255,193,7,0.30);border-radius:0.85rem;padding:2rem;text-align:center;
}
.aqi-unhealthy {
    background:linear-gradient(135deg,rgba(255,152,0,0.14),rgba(255,183,77,0.07));
    border:1px solid rgba(255,152,0,0.30);border-radius:0.85rem;padding:2rem;text-align:center;
}
.aqi-hazardous {
    background:linear-gradient(135deg,rgba(244,67,54,0.14),rgba(229,115,115,0.07));
    border:1px solid rgba(244,67,54,0.30);border-radius:0.85rem;padding:2rem;text-align:center;
}

.stButton > button {
    background:linear-gradient(135deg,#667eea,#764ba2) !important;
    color:#fff !important;border:none !important;
    border-radius:0.65rem !important;
    padding:0.7rem 2rem !important;font-size:1.05rem !important;
    font-weight:600 !important;letter-spacing:0.3px !important;
    transition:all 0.3s !important;width:100% !important;
}
.stButton > button:hover {
    transform:translateY(-2px) !important;
    box-shadow:0 6px 22px rgba(102,126,234,0.35) !important;
}
.stButton > button:active { transform:scale(0.98) !important; }

[data-testid="stExpander"] {
    background:rgba(255,255,255,0.02);
    border:1px solid rgba(255,255,255,0.05);
    border-radius:0.65rem;
}

::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:rgba(102,126,234,0.35);border-radius:3px; }

@media (max-width:768px) {
    .stat-card { padding:1rem 0.6rem; }
    .stat-value { font-size:1.4rem; }
    .section-header { font-size:1.15rem; }
}

.dash-footer {
    text-align:center;padding:2.5rem 0 1rem;
    color:#686888;font-size:0.82rem;
    border-top:1px solid rgba(255,255,255,0.05);
    margin-top:3rem;
}
</style>"""


# ─── Inject global stylesheet ────────────────────────────────────────
st.markdown(_build_css(), unsafe_allow_html=True)

# ─── Components ──────────────────────────────────────────────────────
from app.components.sidebar import render_sidebar  # noqa: E402
from app.components.metrics_dashboard import render_metrics_dashboard  # noqa: E402
from app.components.prediction_panel import render_prediction_panel  # noqa: E402
from app.components.visualizations import render_visualizations  # noqa: E402
from app.utils.dashboard_utils import list_saved_models, PROJECT_ROOT  # noqa: E402

import numpy as np  # noqa: E402


# ═════════════════════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════════════════════

def _render_header() -> None:
    st.markdown(
        """
        <div style="text-align:center;padding:2.2rem 1rem 1.8rem;
            background:linear-gradient(135deg,rgba(102,126,234,0.12),rgba(167,139,250,0.08));
            border-radius:1rem;border:1px solid rgba(255,255,255,0.06);
            margin-bottom:2rem;backdrop-filter:blur(12px);">
            <h1 style="font-size:2.4rem;font-weight:900;margin:0;
                background:linear-gradient(90deg,#667eea,#a78bfa,#f093fb);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                🌍 Real‑Time Air Quality Prediction
            </h1>
            <p style="color:#9898bb;font-size:1.05rem;margin:0.4rem 0 0;
                font-weight:400;letter-spacing:0.3px;">
                Machine Learning System for PM2.5 Forecasting
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════
# DASHBOARD OVERVIEW PAGE
# ═════════════════════════════════════════════════════════════════════════

def _render_dashboard_overview() -> None:
    from app.utils.dashboard_utils import load_model_metrics, metrics_to_dataframe, find_column
    import pandas as pd

    st.markdown(
        '<p class="section-header">🏠 Dashboard Overview</p>',
        unsafe_allow_html=True,
    )

    raw = load_model_metrics()
    df = metrics_to_dataframe(raw) if raw else None

    c1, c2, c3, c4 = st.columns(4)

    n_models = len(df) if df is not None else 0
    with c1:
        _overview_card("🤖", str(n_models), "Trained Models")

    models_files = list_saved_models()
    with c2:
        _overview_card("💾", str(len(models_files)), "Saved Checkpoints")

    best_r2 = "—"
    if df is not None:
        r2_col = find_column(df, "R2")
        if r2_col:
            s = pd.to_numeric(df[r2_col], errors="coerce").dropna()
            if not s.empty:
                best_r2 = f"{s.max():.4f}"
    with c3:
        _overview_card("🎯", best_r2, "Best R²")

    from app.utils.dashboard_utils import load_x_test
    X = load_x_test()
    seq_info = f"{X.shape}" if X is not None else "N/A"
    with c4:
        _overview_card("📦", seq_info, "X_test Shape")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    st.markdown('<p class="section-header">📉 Actual vs Predicted (Test Set)</p>', unsafe_allow_html=True)
    img_path = PROJECT_ROOT / "outputs" / "figures" / "predictions.png"
    if img_path.exists():
        st.image(str(img_path), use_column_width=True)
    else:
        st.info("ℹ️ Predictions plot not found at `outputs/figures/predictions.png`.")


def _overview_card(icon: str, value: str, label: str) -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-icon">{icon}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════
# SYSTEM INFO PAGE
# ═════════════════════════════════════════════════════════════════════════

def _render_system_info() -> None:
    st.markdown(
        '<p class="section-header">⚙️ System & Environment</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="color:#c0c0e0;margin-bottom:0.6rem;">🐍 Runtime</h4>
                <p style="color:#a0a0c4;font-size:0.88rem;line-height:1.8;">
                    <b>Python</b> {sys.version.split()[0]}<br>
                    <b>Streamlit</b> {st.__version__}<br>
                    <b>NumPy</b> {np.__version__}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="color:#c0c0e0;margin-bottom:0.6rem;">📂 Paths</h4>
                <p style="color:#a0a0c4;font-size:0.82rem;line-height:1.8;word-break:break-all;">
                    <b>Root</b><br><code>{PROJECT_ROOT}</code><br>
                    <b>Models</b><br><code>{PROJECT_ROOT / 'models'}</code><br>
                    <b>Outputs</b><br><code>{PROJECT_ROOT / 'outputs'}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        models = list_saved_models()
        items = "".join(f"<li style='margin:2px 0;'><code>{m}</code></li>" for m in models[:12])
        extra = f"<li><i>…and {len(models)-12} more</i></li>" if len(models) > 12 else ""
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style="color:#c0c0e0;margin-bottom:0.6rem;">💾 Saved Models</h4>
                <ul style="color:#a0a0c4;font-size:0.82rem;padding-left:1.2rem;line-height:1.7;">
                    {items}{extra}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("📋 Installed Key Packages"):
        pkgs: dict[str, str] = {}
        for name in ("tensorflow", "torch", "scikit-learn", "pandas", "plotly", "keras", "xgboost", "lightgbm"):
            try:
                mod = __import__(name.replace("-", "_"))
                pkgs[name] = getattr(mod, "__version__", "installed")
            except ImportError:
                pkgs[name] = "not installed"
        import pandas as _pd
        st.dataframe(
            _pd.DataFrame(list(pkgs.items()), columns=["Package", "Version"]),
            use_container_width=True,
            hide_index=True,
        )


# ═════════════════════════════════════════════════════════════════════════
# FOOTER
# ═════════════════════════════════════════════════════════════════════════

def _render_footer() -> None:
    st.markdown(
        """
        <div class="dash-footer">
            <p>
                🌍 <b>Air Quality Prediction Dashboard</b><br>
                Built with <b>Machine Learning</b> + <b>Streamlit</b> &nbsp;·&nbsp;
                UCI Air Quality Dataset &nbsp;·&nbsp; PM2.5 Forecasting
            </p>
            <p style="font-size:0.7rem;color:#55557a;margin-top:0.4rem;">
                Linear Regression · Random Forest · Simple LSTM · Stacked LSTM ·
                Bidirectional LSTM · CNN‑LSTM
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main() -> None:
    page = render_sidebar()

    _render_header()

    if page == "Dashboard":
        _render_dashboard_overview()
    elif page == "Model Performance":
        render_metrics_dashboard()
    elif page == "Prediction":
        render_prediction_panel()
    elif page == "Visualizations":
        render_visualizations()
    elif page == "System Info":
        _render_system_info()

    _render_footer()


if __name__ == "__main__":
    main()
else:
    main()