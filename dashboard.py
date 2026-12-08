"""Interactive Streamlit dashboard for Veloria IPL ML + Semantic Search Assignment."""

from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SUB = ROOT / "veloria-tech-ml-intern-assignment"

st.set_page_config(page_title="Veloria ML & RAG Dashboard", layout="wide")
st.title("IPL Match Analytics, ML Prediction & Semantic Search Dashboard")

matches_csv = SUB / "match_data.csv"
comp_csv = SUB / "output" / "model_comparison.csv"
cm_png = SUB / "output" / "confusion_matrix.png"
rag_png = SUB / "output" / "rag_output.png"

if matches_csv.exists():
    df = pd.read_csv(matches_csv)
    c1, c2 = st.columns(2)
    c1.metric("Scraped Matches", len(df))
    c2.metric("Unique Venues", df["venue"].nunique() if "venue" in df.columns else df.iloc[:, 3].nunique())
    st.subheader("Scraped IPL Match Dataset")
    st.dataframe(df, use_container_width=True)

    st.subheader("Quick Natural-Language Filter over Matches")
    q = st.text_input("Filter matches (e.g. Chennai, Mumbai, Virat):", "")
    if q.strip():
        mask = df.apply(lambda r: q.lower() in " ".join(r.astype(str)).lower(), axis=1)
        st.dataframe(df[mask], use_container_width=True)

if comp_csv.exists():
    st.subheader("Model Comparison")
    st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

col1, col2 = st.columns(2)
if cm_png.exists():
    col1.image(str(cm_png), caption="Confusion Matrix", use_container_width=True)
if rag_png.exists():
    col2.image(str(rag_png), caption="RAG Output Preview", use_container_width=True)
