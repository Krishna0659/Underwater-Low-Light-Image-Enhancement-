import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Underwater evaluation", layout="wide")
st.title("Underwater evaluation")
history, quality, comparison, tracking = st.tabs(
    ["Archive", "Data quality", "Restoration", "Tracking"]
)
with history:
    st.caption(
        "Imported training logs and historical scores. No trained checkpoint has been verified."
    )
    a = json.loads(Path("evidence/audit.json").read_text())
    for col, label, value in zip(
        st.columns(3),
        ["Training sequences", "Validation sequences", "Scored frames"],
        [a["unique_train"], a["unique_val"], a["scored_frames"]],
    ):
        col.metric(label, value)
    st.image("evidence/historical.png")
    st.subheader("Lowest historical success AUC")
    st.dataframe(a["worst"])
    task = st.radio("History", ["enhancement", "tracking"], horizontal=True)
    data = pd.read_csv("evidence/" + task + ".csv")
    metric = st.selectbox(
        "Metric", [c for c in data if c.startswith(("val_", "train_"))]
    )
    st.line_chart(data.pivot(index="epoch", columns="segment", values=metric))
with quality:
    st.dataframe(pd.read_csv("evidence/sequence_audit.csv"))
    if Path("runs/audit/quality.json").exists():
        st.json(json.loads(Path("runs/audit/quality.json").read_text()))
        if Path("runs/audit/quality.png").exists():
            st.image("runs/audit/quality.png")
    else:
        st.info("Image-level audit requires source images.")
with comparison:
    files = sorted(Path("runs").glob("*/scores.csv"))
    if files:
        path = st.selectbox("Evaluation", files)
        df = pd.read_csv(path)
        st.dataframe(pd.read_csv(path.parent / "means.csv"))
        metric = st.selectbox("Distribution", df.select_dtypes("number").columns)
        st.vega_lite_chart(
            df,
            {
                "mark": "bar",
                "encoding": {
                    "x": {"field": metric, "type": "quantitative", "bin": True},
                    "y": {"aggregate": "count"},
                    "color": {"field": "method"},
                },
            },
        )
        idx = st.selectbox("Example", range(min(8, df.key.nunique())))
        for col, method in zip(st.columns(df.method.nunique()), df.method.unique()):
            col.image(str(path.parent / f"{idx}_{method}.png"), caption=method)
        if "ssim" in df:
            st.dataframe(df.nsmallest(10, "ssim"))
    else:
        st.info("No new comparisons recorded.")
    for path in Path("runs").glob("*/profile.json"):
        st.subheader(path.parent.name)
        st.dataframe(json.loads(path.read_text())["runs"])
with tracking:
    st.caption("Historical per-video tracking scores")
    st.dataframe(pd.read_csv("evidence/historical_tracking.csv"))
    for path in Path("runs").glob("*/tracking_scores.csv"):
        st.subheader(path.parent.name)
        data = pd.read_csv(path)
        st.bar_chart(data.pivot(index="condition", columns="method", values="miou"))
        st.dataframe(data)
