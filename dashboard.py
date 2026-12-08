"""Interactive Streamlit Dashboard for Sugarcane v2 Leaf Disease Detection."""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from model_service import BENCHMARK_METRICS, SugarcaneInferenceService

st.set_page_config(page_title="Sugarcane v2 — Disease Detection", layout="wide")
st.title("Sugarcane v2 — DenseNet201 Disease Detection Dashboard")

service = SugarcaneInferenceService()
st.caption(f"Active inference mode: `{service.mode}`")

st.subheader("Model Benchmark (DenseNet201 Selected — 99.15% Accuracy)")
st.dataframe(pd.DataFrame(BENCHMARK_METRICS), use_container_width=True)

uploaded = st.file_uploader("Upload a sugarcane leaf image (PNG/JPG)", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    raw = uploaded.read()
    c1, c2 = st.columns(2)
    c1.image(raw, caption=uploaded.name, use_container_width=True)
    res = service.predict(raw)
    c2.metric("Predicted Class", res["predicted_class"], delta=f"{res['confidence']*100:.1f}% confidence")
    c2.info(res["advisory"])
    c2.bar_chart(pd.Series(res["probabilities"]))
