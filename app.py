"""
Streamlit dashboard that talks to the Hotel Occupancy API.

Nothing on this page is hard-coded — everything comes live from the
/info and /predictions endpoints. So when I re-run train.py and the
metadata + predictions files get rewritten, the dashboard just picks
the new numbers up on the next refresh (cached for 30s).

How to start it:
    streamlit run app.py

If the API isn't already running, the app will try once to spin up
`uvicorn api:app --port 8000` on its own.
"""

from __future__ import annotations

import html
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

API_HOST = os.getenv("API_HOST", "127.0.0.1")
DEFAULT_API_PORT = int(os.getenv("API_PORT", "8000"))
FALLBACK_API_PORTS = (8000, 8002)

MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "sarima": "SARIMA",
}

# Each model gets its own colour for the card border and value text.
MODEL_ACCENT = {
    "linear_regression": "#60a5fa",   # blue
    "random_forest":     "#34d399",   # green
    "gradient_boosting": "#f59e0b",   # amber
    "xgboost":           "#a78bfa",   # violet
    "sarima":            "#f472b6",   # pink
}

PRED_COL_MAP = {
    "Predicted_LR": "linear_regression",
    "Predicted_RF": "random_forest",
    "Predicted_GB": "gradient_boosting",
    "Predicted_XGB": "xgboost",
}

PRETTY_DATASET_NAME = "EHAD"
PRETTY_TARGET_NAME = "OCC%"

st.set_page_config(
    page_title="Hotel Occupancy Predictor",
    page_icon=":material/hotel:",
    layout="wide",
)


def _candidate_api_urls() -> list[str]:
    ports = [DEFAULT_API_PORT] + [p for p in FALLBACK_API_PORTS if p != DEFAULT_API_PORT]
    return [f"http://{API_HOST}:{p}" for p in ports]


def _healthcheck(url: str, timeout: int = 2) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=timeout)
        return r.ok
    except requests.RequestException:
        return False


def _autostart_api(preferred_url: str) -> bool:
    """If the API isn't responding, try kicking off uvicorn ourselves (just once)."""
    if st.session_state.get("_api_autostart_attempted"):
        return False

    st.session_state["_api_autostart_attempted"] = True
    project_root = Path(__file__).resolve().parent
    env = os.environ.copy()

    # On macOS, xgboost needs OpenMP. If the user has libomp via Homebrew, point at it.
    if sys.platform == "darwin":
        libomp_root = Path("/opt/homebrew/opt/libomp")
        if libomp_root.exists():
            env.setdefault("LDFLAGS", f"-L{libomp_root / 'lib'}")
            env.setdefault("CPPFLAGS", f"-I{libomp_root / 'include'}")

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api:app",
        "--host",
        API_HOST,
        "--port",
        str(DEFAULT_API_PORT),
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False

    st.session_state["_api_process_pid"] = proc.pid

    for _ in range(24):
        if _healthcheck(preferred_url, timeout=1):
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.5)
    return _healthcheck(preferred_url, timeout=2)


def resolve_api_url() -> str | None:
    for url in _candidate_api_urls():
        if _healthcheck(url):
            return url

    preferred = _candidate_api_urls()[0]
    if _autostart_api(preferred):
        return preferred

    return None


# ========================================================== THEME / CSS
def inject_theme() -> None:
    """Locked-in dark theme. Light text on dark glassy panels, kept high-contrast."""
    st.markdown(
        """
        <style>
        :root {
            --bg-0: #0b1220;
            --bg-1: #111a2e;
            --bg-2: #16223b;
            --border: rgba(148, 163, 184, 0.18);
            --border-strong: rgba(148, 163, 184, 0.32);
            --text-0: #f8fafc;       /* primary text */
            --text-1: #cbd5e1;       /* secondary */
            --text-2: #94a3b8;       /* muted */
            --accent-blue: #38bdf8;
            --accent-green: #34d399;
            --accent-amber: #f59e0b;
            --accent-violet: #a78bfa;
        }

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(1100px 600px at 0% -10%, rgba(56,189,248,0.10), transparent 60%),
                radial-gradient(900px 500px at 110% 10%, rgba(52,211,153,0.08), transparent 60%),
                linear-gradient(180deg, #0b1220 0%, #0a0f1c 100%);
            color: var(--text-0);
        }
        [data-testid="stHeader"] { background: transparent; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0e1527 0%, #0a1122 100%);
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] * { color: var(--text-1) !important; }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 { color: var(--text-0) !important; }

        /* Typography baseline */
        html, body, [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label {
            color: var(--text-0);
        }
        .stMarkdown p, .stCaption, [data-testid="stCaptionContainer"] {
            color: var(--text-1) !important;
        }

        /* =============================================== Hero banner */
        .hero {
            position: relative;
            display: flex; align-items: center; gap: 20px;
            padding: 26px 30px;
            border-radius: 20px;
            background:
                radial-gradient(600px 200px at 0% 0%, rgba(56,189,248,0.20), transparent 60%),
                radial-gradient(600px 200px at 100% 100%, rgba(52,211,153,0.18), transparent 60%),
                linear-gradient(135deg, #0f172a 0%, #111a2e 55%, #0b2440 100%);
            border: 1px solid var(--border-strong);
            box-shadow: 0 20px 50px rgba(2, 6, 23, 0.55);
            margin-bottom: 26px;
        }
        .hero-icon {
            width: 58px; height: 58px; flex-shrink: 0;
            border-radius: 16px;
            background: linear-gradient(135deg, #38bdf8 0%, #34d399 100%);
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 10px 24px rgba(56,189,248,0.35);
        }
        .hero h1 {
            margin: 0; font-size: 1.8rem; font-weight: 700;
            letter-spacing: -0.01em; color: #ffffff;
        }
        .hero p {
            margin: 4px 0 0; font-size: 0.95rem; color: #cbd5e1;
        }

        /* =============================================== Section header */
        .section-header {
            display: flex; align-items: center; gap: 14px;
            margin: 26px 0 14px 0;
        }
        .section-header .pill {
            width: 40px; height: 40px; border-radius: 12px;
            background: linear-gradient(135deg, rgba(56,189,248,0.18), rgba(52,211,153,0.18));
            border: 1px solid var(--border-strong);
            display: flex; align-items: center; justify-content: center;
            color: #e0f2fe;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
        }
        .section-header h2 {
            margin: 0; font-size: 1.25rem; font-weight: 650;
            color: #ffffff; letter-spacing: -0.01em;
        }
        .section-header .section-sub {
            font-size: 0.86rem; color: var(--text-2); margin-top: 2px;
        }

        /* =============================================== Metric cards */
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(22,34,59,0.85) 0%, rgba(17,26,46,0.85) 100%);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.45);
            backdrop-filter: blur(6px);
        }
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] {
            color: var(--text-2) !important;
            font-weight: 500 !important;
            letter-spacing: 0.02em;
        }
        [data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        [data-testid="stMetricDelta"] { color: var(--accent-green) !important; }

        /* =============================================== DataFrame surface */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 14px; overflow: hidden;
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.45);
        }

        /* =============================================== Inputs */
        [data-baseweb="input"] input,
        [data-baseweb="select"] > div,
        textarea, .stNumberInput input {
            background: rgba(17,26,46,0.9) !important;
            color: var(--text-0) !important;
            border-color: var(--border) !important;
        }
        .stSlider [data-baseweb="slider"] { color: var(--accent-blue); }

        /* =============================================== Alerts (st.success / warning / info) */
        [data-testid="stAlert"] {
            border-radius: 14px;
            border: 1px solid var(--border-strong);
            background: rgba(17,26,46,0.75) !important;
            color: var(--text-0) !important;
            backdrop-filter: blur(6px);
        }
        [data-testid="stAlert"] * { color: var(--text-0) !important; }

        /* =============================================== Prediction cards */
        .pred-grid {
            display: grid; gap: 14px;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            margin-top: 10px;
        }
        .pred-card {
            position: relative;
            background: linear-gradient(180deg, rgba(22,34,59,0.92) 0%, rgba(15,23,42,0.92) 100%);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 18px 20px 20px 20px;
            overflow: hidden;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.55);
            transition: transform .15s ease, box-shadow .15s ease;
        }
        .pred-card::before {
            content: "";
            position: absolute; left: 0; top: 0; bottom: 0;
            width: 4px; background: var(--accent, #38bdf8);
        }
        .pred-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(2, 6, 23, 0.65);
        }
        .pred-card .pred-model {
            display: flex; align-items: center; gap: 8px;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-1);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .pred-card .pred-value {
            margin-top: 8px;
            font-size: 2.1rem;
            font-weight: 750;
            color: var(--accent, #ffffff);
            letter-spacing: -0.02em;
            line-height: 1.05;
        }
        .pred-card .pred-bar {
            margin-top: 14px; height: 6px;
            background: rgba(148,163,184,0.18);
            border-radius: 999px; overflow: hidden;
        }
        .pred-card .pred-bar > span {
            display: block; height: 100%;
            background: linear-gradient(90deg, var(--accent, #38bdf8), rgba(255,255,255,0.8));
            border-radius: 999px;
        }
        .pred-card.is-best {
            border-color: rgba(52,211,153,0.55);
            box-shadow: 0 0 0 1px rgba(52,211,153,0.35),
                        0 10px 30px rgba(16,185,129,0.18);
        }
        .pred-card .best-chip {
            display: inline-flex; align-items: center; gap: 4px;
            margin-left: auto;
            padding: 2px 8px; border-radius: 999px;
            background: rgba(52,211,153,0.18);
            color: #bbf7d0;
            font-size: 0.68rem; font-weight: 700;
            letter-spacing: 0.06em; text-transform: uppercase;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ========================================================== SVG ICONS
ICONS: dict[str, str] = {
    "hotel": (
        '<svg viewBox="0 0 24 24" width="30" height="30" fill="none" '
        'stroke="#0b1220" stroke-width="2.2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M3 21V7a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v14"/>'
        '<path d="M3 21h18"/><path d="M8 10h.01"/><path d="M12 10h.01"/>'
        '<path d="M16 10h.01"/><path d="M8 14h.01"/><path d="M12 14h.01"/>'
        '<path d="M16 14h.01"/><path d="M10 21v-4h4v4"/></svg>'
    ),
    "dataset": (
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>'
    ),
    "analytics": (
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="12" width="3" height="6"/>'
        '<rect x="12" y="8" width="3" height="10"/><rect x="17" y="4" width="3" height="14"/></svg>'
    ),
    "insights": (
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M12 2v3"/><path d="M12 19v3"/>'
        '<path d="M4.22 4.22l2.12 2.12"/><path d="M17.66 17.66l2.12 2.12"/>'
        '<path d="M2 12h3"/><path d="M19 12h3"/>'
        '<path d="M4.22 19.78l2.12-2.12"/><path d="M17.66 6.34l2.12-2.12"/>'
        '<circle cx="12" cy="12" r="4"/></svg>'
    ),
    "target": (
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>'
    ),
    "predict": (
        '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>'
    ),
    "trophy": (
        '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M8 21h8"/><path d="M12 17v4"/>'
        '<path d="M7 4h10v5a5 5 0 0 1-10 0V4z"/>'
        '<path d="M17 4h3v3a3 3 0 0 1-3 3"/><path d="M7 4H4v3a3 3 0 0 0 3 3"/></svg>'
    ),
}


def section_header(icon_key: str, title: str, subtitle: str = "") -> None:
    sub = f'<div class="section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-header">'
        f'  <div class="pill">{ICONS[icon_key]}</div>'
        f'  <div><h2>{html.escape(title)}</h2>{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


inject_theme()
st.markdown(
    f'<div class="hero">'
    f'  <div class="hero-icon">{ICONS["hotel"]}</div>'
    f'  <div>'
    f'    <h1>Hotel Occupancy Predictor</h1>'
    f'    <p>Forecast monthly occupancy rates across the portfolio &mdash; live from the inference API.</p>'
    f'  </div>'
    f'</div>',
    unsafe_allow_html=True,
)


# ========================================================== DATA FETCHERS
@st.cache_data(ttl=30)
def fetch_info(api_url: str) -> dict | None:
    try:
        r = requests.get(f"{api_url}/info", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=30)
def fetch_predictions(api_url: str) -> pd.DataFrame | None:
    try:
        r = requests.get(f"{api_url}/predictions", timeout=5)
        r.raise_for_status()
    except requests.RequestException:
        return None
    payload = r.json()
    rows = payload.get("rows") or []
    if not rows:
        return None
    return pd.DataFrame(rows)


def fmt(value, dp: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, (int, float)):
        return f"{float(value):.{dp}f}"
    return str(value)


def label_for(key: str) -> str:
    return MODEL_LABELS.get(key, key.replace("_", " ").title())


# ========================================================== FETCH STATE
api_url = resolve_api_url()
if api_url is None:
    st.error(
        "Inference API is unavailable. The dashboard tried to auto-start it but could not. "
        "Run `python train.py` once, then start the API with `uvicorn api:app --port 8000` and refresh."
    )
    st.stop()

st.caption(f"API endpoint: `{api_url}`")

info = fetch_info(api_url)
if info is None or not info.get("model_version"):
    st.error(
        "API reachable, but model artifacts are missing or not loaded. "
        "Run `python train.py` once to generate model files, then refresh."
    )
    st.stop()

models_block: dict = info.get("models", {}) or {}
dataset_block: dict = info.get("dataset", {}) or {}
importance_block: dict = info.get("feature_importance", {}) or {}
best_model_key = info.get("best_model")
best_model_label = label_for(best_model_key) if best_model_key else "n/a"
best_model_spec = models_block.get(best_model_key, {}) if best_model_key else {}

if best_model_key:
    st.success(
        f":material/workspace_premium: **Best model loaded: "
        f"{best_model_label}** "
        f"(MAE={fmt(best_model_spec.get('mae'))}, "
        f"RMSE={fmt(best_model_spec.get('rmse'))}, "
        f"R²={fmt(best_model_spec.get('r2'))})"
    )

# ================================================================= SIDEBAR
with st.sidebar:
    st.subheader(":material/deployed_code: Model version")
    st.caption(f"Version: `{info.get('model_version', 'n/a')}`")
    st.caption(f"Trained: {info.get('trained_at', 'n/a')}")
    st.caption(f"Split: {info.get('split_strategy', 'n/a')}")
    if best_model_key:
        st.success(
            f":material/workspace_premium: Best model: **{label_for(best_model_key)}** "
            "(lowest RMSE)"
        )

# ======================================================= DATASET SUMMARY
section_header("dataset", "Dataset", "Processed schema and chronological split used by every model")
if dataset_block:
    raw_name = dataset_block.get("name", "—")
    display_target = PRETTY_TARGET_NAME if dataset_block.get("target") == "OccupancyRate" \
        else dataset_block.get("target", "—")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset", PRETTY_DATASET_NAME)
    c2.metric("Rows", f"{dataset_block.get('total_rows', '—'):,}"
              if isinstance(dataset_block.get("total_rows"), (int, float))
              else dataset_block.get("total_rows", "—"))
    c3.metric("Hotels", dataset_block.get("n_hotels", "—"))
    c4.metric("Features", dataset_block.get("n_features", "—"))
    c5.metric("Target", display_target)

    st.caption(f"Source file: `{raw_name}`")

    c1, c2 = st.columns(2)
    c1.caption(f"**Train range:** {dataset_block.get('train_range', '—')}  "
               f"(n={dataset_block.get('train_rows', '—')})")
    c2.caption(f"**Test range:** {dataset_block.get('test_range', '—')}  "
               f"(n={dataset_block.get('test_rows', '—')})")
else:
    st.info("Dataset metadata unavailable — re-run `python train.py`.")

# ================================================== MODEL COMPARISON TABLE
section_header("analytics", "Model comparison", "Held-out chronological 80/20 test set")
if models_block:
    rows = []
    for key, spec in models_block.items():
        rows.append({
            "Model": label_for(key),
            "MAE": spec.get("mae"),
            "RMSE": spec.get("rmse"),
            "R²": spec.get("r2"),
            "_key": key,
        })
    comp_df = pd.DataFrame(rows).sort_values("RMSE", na_position="last").reset_index(drop=True)
    display_df = comp_df.drop(columns=["_key"]).copy()
    for col in ("MAE", "RMSE", "R²"):
        display_df[col] = display_df[col].apply(fmt)

    best_label = label_for(best_model_key) if best_model_key else None
    # Highlighting the best row in mint. Forcing a dark slate text colour
    # because otherwise it's basically unreadable on the dark background.
    best_row_style = (
        "background-color: #d1fae5; "
        "color: #0f172a; "
        "font-weight: 600;"
    )

    def highlight_best(row):
        if best_label and row["Model"] == best_label:
            return [best_row_style] * len(row)
        return [""] * len(row)

    st.dataframe(
        display_df.style.apply(highlight_best, axis=1),
        hide_index=True,
        use_container_width=True,
    )

    # ------ Bar chart showing MAE and RMSE side by side
    chart_df = comp_df.set_index("Model")[["MAE", "RMSE"]]
    st.bar_chart(chart_df, height=320)
else:
    st.info("No model metrics available yet.")

# ========================================================= FEATURE IMPORTANCE
section_header(
    "insights",
    "Feature importance",
    "Relative contribution of each feature in the tree-based models",
)
if importance_block:
    tabs = st.tabs([label_for(k) for k in importance_block.keys()])
    for tab, (model_key, imp_dict) in zip(tabs, importance_block.items()):
        with tab:
            imp_series = (
                pd.Series(imp_dict, name="Importance")
                .sort_values(ascending=False)
            )
            c1, c2 = st.columns([2, 1])
            c1.bar_chart(imp_series, height=320)
            c2.dataframe(
                imp_series.round(4).to_frame(),
                use_container_width=True,
            )
else:
    st.caption("Feature importance not available (older metadata file).")

# ============================================ ACTUAL VS PREDICTED + RESIDUALS
section_header(
    "target",
    "Actual vs Predicted & residuals",
    "Calibration quality on the held-out test set",
)
predictions_df = fetch_predictions(api_url)
if predictions_df is None or "Actual" not in predictions_df.columns:
    st.info(
        "No stored test-set predictions. Re-run `python train.py` to regenerate "
        "`model_predictions.csv`."
    )
else:
    available = [c for c in PRED_COL_MAP if c in predictions_df.columns]
    if not available:
        st.info("Predictions file has no model columns.")
    else:
        default_idx = 0
        for i, col in enumerate(available):
            if PRED_COL_MAP[col] == best_model_key:
                default_idx = i
                break
        choice = st.selectbox(
            "Model",
            options=available,
            format_func=lambda c: label_for(PRED_COL_MAP[c]),
            index=default_idx,
        )
        y_true = predictions_df["Actual"].astype(float)
        y_pred = predictions_df[choice].astype(float)
        residuals = y_true - y_pred

        c1, c2 = st.columns(2)
        with c1:
            scatter = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
            ideal = pd.DataFrame({
                "Actual": [y_true.min(), y_true.max()],
                "Predicted": [y_true.min(), y_true.max()],
            })
            st.caption("**Actual vs Predicted** (dots = predictions, line = y = x)")
            st.scatter_chart(scatter, x="Actual", y="Predicted", height=340)
            st.line_chart(ideal, x="Actual", y="Predicted", height=120)
        with c2:
            st.caption("**Residuals = Actual − Predicted** (centered on 0 = well-calibrated)")
            st.scatter_chart(
                pd.DataFrame({"Predicted": y_pred, "Residual": residuals}),
                x="Predicted", y="Residual", height=340,
            )
            st.metric("Mean residual", fmt(float(residuals.mean())))
            st.metric("Std residual", fmt(float(residuals.std())))

# ================================================================ PREDICT
st.divider()
section_header(
    "predict",
    "Predict a single month",
    "Enter the month's inputs to score every model and surface the best estimate",
)

with st.form("predict"):
    c1, c2 = st.columns(2)
    with c1:
        hotel_id = st.number_input("Hotel ID", min_value=1, max_value=40, value=1, step=1)
        month_of_year = st.selectbox("Month of year", list(range(1, 13)), index=8)
        adr = st.number_input("ADR (£)", min_value=1.0, value=200.0, step=10.0)
        cancel = st.slider("Cancellation Rate", 0.0, 1.0, 0.3, 0.01)
        reviews = st.number_input("Review Count", min_value=0, value=5, step=1)
        review_count_lag1 = st.number_input("Previous Month Review Count", min_value=0, value=4, step=1)
    with c2:
        sentiment = st.slider("Mean Sentiment", -1.0, 1.0, 0.4, 0.05)
        sentiment_lag = st.slider("Previous Month Sentiment", -1.0, 1.0, 0.35, 0.05)
        occ_lag1 = st.slider("Previous Month Occupancy", 0.0, 1.0, 0.55, 0.01)
        occ_lag2 = st.slider("Two Months Ago Occupancy", 0.0, 1.0, 0.50, 0.01)
        occ_roll3 = st.slider("Trailing 3-Month Occupancy", 0.0, 1.0, 0.52, 0.01)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)


def render_prediction_cards(preds: dict, best_key: str | None) -> None:
    """Draw the grid of per-model prediction cards in the dark style."""
    cards: list[str] = []
    for name, body in preds.items():
        rate = float(body.get("occupancy_rate", 0.0))
        pct = max(0.0, min(1.0, rate)) * 100.0
        accent = MODEL_ACCENT.get(name, "#38bdf8")
        is_best = name == best_key
        chip = (
            f'<span class="best-chip">{ICONS["trophy"]}&nbsp;Best</span>'
            if is_best else ""
        )
        cards.append(
            f'<div class="pred-card{" is-best" if is_best else ""}" '
            f'style="--accent: {accent};">'
            f'  <div class="pred-model"><span>{html.escape(label_for(name))}</span>{chip}</div>'
            f'  <div class="pred-value">{pct:.1f}%</div>'
            f'  <div class="pred-bar"><span style="width: {pct:.2f}%"></span></div>'
            f'</div>'
        )
    st.markdown(f'<div class="pred-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


if submitted:
    payload = {
        "ADR": adr,
        "CancellationRate": cancel,
        "MeanSentiment": sentiment,
        "ReviewCount": int(reviews),
        "Sentiment_Lag1": sentiment_lag,
        "HotelID": int(hotel_id),
        "Month_of_year": int(month_of_year),
        "OccupancyRate_Lag1": occ_lag1,
        "OccupancyRate_Lag2": occ_lag2,
        "OccupancyRate_Roll3": occ_roll3,
        "ReviewCount_Lag1": int(review_count_lag1),
    }
    try:
        r = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        r.raise_for_status()
        result = r.json()
    except requests.HTTPError as e:
        st.error(f"API error: {e.response.status_code} — {e.response.text}")
        st.stop()
    except requests.RequestException as e:
        st.error(f"Request failed: {e}")
        st.stop()

    preds = result.get("predictions", {})
    if not preds:
        st.error("API returned no predictions.")
        st.stop()

    api_best_key = result.get("best_model") or best_model_key
    api_best_label = label_for(api_best_key) if api_best_key else "n/a"
    best_body = result.get("best_prediction") or preds.get(api_best_key)
    if best_body:
        st.success(
            f":material/workspace_premium: **{api_best_label}** (best model) → "
            f"**{best_body['occupancy_rate'] * 100:.1f}%** occupancy "
            f"(raw={fmt(best_body['raw'])})"
        )

    section_header("analytics", "All model predictions")
    render_prediction_cards(preds, api_best_key)

    values = [body["occupancy_rate"] for body in preds.values()]
    spread = max(values) - min(values)
    if spread > 0.1:
        st.warning(f"Models disagree by {spread * 100:.1f} pts — treat with caution.")
        