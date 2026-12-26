"""
Streamlit UI — Trojan Detection IDS Client.

The analyst uploads a CSV with raw network-flow features, the rows are sent
to the FastAPI backend in batches, and the results are shown in a
colour-coded table (red = Trojan, green = Benign) with summary statistics
and a bar chart of model probabilities for any selected flow.

Results are kept in st.session_state, so changing the threshold, the
decision rule or the selected row updates the view without re-sending data.

Decision rules:
  - LightGBM (default): verdict from the best model; meets the false-positive
    requirement (FPR 0.12 % at threshold 0.9 on the test set)
  - Any model: Trojan if at least one model reaches the threshold; highest
    recall but more false alarms (FPR 0.27 % at threshold 0.9)

Usage:
    streamlit run streamlit_app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Configuration ─────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
BATCH_SIZE = 500

EXPECTED_FEATURES = [
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total",
    "Packet Length Min", "Packet Length Max", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance",
    "Flow Bytes/s", "Flow Packets/s",
]

MODEL_DISPLAY = {
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
}

# Verdict rules: name -> how the decision score is computed from the model probabilities
DECISION_RULES = {
    "LightGBM (recommended)": "lightgbm",
    "Any model (max probability)": "max",
}

st.set_page_config(page_title="Trojan Detection IDS", page_icon="🛡️", layout="wide")


# ── Helpers ───────────────────────────────────────────────────────
def analyze(features: pd.DataFrame) -> pd.DataFrame:
    """Sends the flows to the backend in batches and returns a probability table."""
    rows = features[EXPECTED_FEATURES].astype(float).values.tolist()
    results = []
    progress = st.progress(0.0, text="Sending flows to the API...")
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start:start + BATCH_SIZE]
        resp = requests.post(f"{API_BASE}/analyze_batch", json={"packets": chunk}, timeout=60)
        resp.raise_for_status()
        for item in resp.json()["results"]:
            results.append({MODEL_DISPLAY[k]: v["trojan_probability"] for k, v in item.items()})
        done = min(start + BATCH_SIZE, len(rows))
        progress.progress(done / len(rows), text=f"Analysed {done} / {len(rows)} flows...")
    progress.empty()
    return pd.DataFrame(results, index=features.index)


def highlight_verdict(row):
    """Red background for Trojan rows, green for Benign rows."""
    if row["Verdict"] == "Trojan":
        return ["background-color: #fecaca; color: #991b1b"] * len(row)
    return ["background-color: #bbf7d0; color: #166534"] * len(row)


# ── Header ────────────────────────────────────────────────────────
st.title("🛡️ Trojan Detection IDS")
st.caption("Upload network-flow features, set a threshold, and let 5 ML models classify each flow.")

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Classification Threshold", min_value=0.0, max_value=1.0, value=0.90, step=0.01,
        help="A flow is flagged as Trojan if its decision score >= this value.",
    )
    decision_rule = st.radio(
        "Decision rule",
        options=list(DECISION_RULES),
        index=0,
        help="LightGBM: verdict from the best model (fewest false alarms). "
             "Any model: Trojan if at least one model reaches the threshold (highest recall, more false alarms).",
    )
    st.markdown("---")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        if health.get("status") == "ok":
            st.success(f"Backend online · {len(health['models'])} models")
        else:
            st.warning("Backend is running, but models are not loaded")
    except requests.exceptions.RequestException:
        st.error(f"Backend unavailable at {API_BASE}")
    st.markdown(
        "**How it works**\n\n"
        "1. Upload a CSV with the 15 network features (raw values).\n"
        "2. Flows are sent to the FastAPI backend in batches.\n"
        "3. Five models return Trojan probabilities.\n"
        "4. The verdict is made by the selected decision rule.\n"
        "5. Rows are colour-coded: 🟢 Benign / 🔴 Trojan."
    )

# ── File upload and validation ────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a CSV with network-traffic features", type=["csv"],
    help=f"Required columns: {', '.join(EXPECTED_FEATURES)}",
)

if uploaded_file is None:
    st.session_state.pop("results", None)
    st.info("👆 Upload a CSV file to get started.")
    st.stop()

df = pd.read_csv(uploaded_file)
missing = [c for c in EXPECTED_FEATURES if c not in df.columns]
if missing:
    st.error(f"❌ Missing columns in CSV: **{', '.join(missing)}**")
    st.stop()

features = df[EXPECTED_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
invalid = features.isna().any(axis=1)
if invalid.any():
    st.warning(f"⚠️ {int(invalid.sum())} row(s) with missing or non-numeric values were skipped.")
features = features[~invalid]
if features.empty:
    st.error("❌ No valid rows to analyse.")
    st.stop()

st.success(f"✅ Loaded **{len(features)}** valid rows with all 15 required features.")
with st.expander("📄 Preview uploaded data", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)

# New file -> forget old results
file_key = (uploaded_file.name, uploaded_file.size)
if st.session_state.get("file_key") != file_key:
    st.session_state["file_key"] = file_key
    st.session_state.pop("results", None)

if st.button("🔍 Analyze Traffic", type="primary", use_container_width=True):
    try:
        st.session_state["results"] = analyze(features)
    except requests.exceptions.ConnectionError:
        st.error(f"❌ Cannot reach the FastAPI backend at `{API_BASE}`. Make sure it is running.")
        st.stop()
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ Backend returned an error: {e.response.status_code} {e.response.text}")
        st.stop()

if "results" not in st.session_state:
    st.stop()

# ── Results (recomputed on every threshold change) ────────────────
probs = st.session_state["results"]
model_labels = list(MODEL_DISPLAY.values())
results_df = probs.copy()
if DECISION_RULES[decision_rule] == "lightgbm":
    results_df["Decision score"] = probs["LightGBM"]
else:
    results_df["Decision score"] = probs[model_labels].max(axis=1)
results_df["Verdict"] = np.where(results_df["Decision score"] >= threshold, "Trojan", "Benign")
if "true_label" in df.columns:
    results_df["True label"] = df.loc[results_df.index, "true_label"]

st.markdown("### 📊 Analysis Results")
styled = results_df.style.apply(highlight_verdict, axis=1).format(
    {name: "{:.4f}" for name in model_labels + ["Decision score"]}
)
st.dataframe(styled, use_container_width=True, height=450)

n_trojan = int((results_df["Verdict"] == "Trojan").sum())
col1, col2, col3 = st.columns(3)
col1.metric("Total Flows", len(results_df))
col2.metric("🟢 Benign", len(results_df) - n_trojan)
col3.metric("🔴 Trojan", n_trojan)

# ── Bar chart for the selected flow ───────────────────────────────
st.markdown("### 📈 Model Probabilities")
selected = st.selectbox("Select flow (row index) to inspect:", results_df.index.tolist())
row_probs = [float(results_df.loc[selected, label]) for label in model_labels]
colors = ["#ef4444" if p >= threshold else "#22c55e" for p in row_probs]

fig = go.Figure(data=[go.Bar(
    x=model_labels, y=row_probs, marker_color=colors,
    text=[f"{p:.4f}" for p in row_probs], textposition="outside",
)])
fig.add_hline(y=threshold, line_dash="dash", line_color="#f59e0b",
              annotation_text=f"Threshold ({threshold})", annotation_position="top left")
fig.update_layout(yaxis_title="Trojan Probability", xaxis_title="Model", yaxis_range=[0, 1.05],
                  template="plotly_white", height=420, margin=dict(t=40))
st.plotly_chart(fig, use_container_width=True)
