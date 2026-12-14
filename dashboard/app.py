import sys
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.main import Complaint, build_frame, classifier, resolution  # noqa: E402

st.set_page_config(page_title="Docket", layout="wide")
st.title("Docket")
st.caption("NYC 311 service requests, 2024 sample (about 560 requests per day).")

# Local runs use data/processed. On the hosted app that folder does not exist,
# so the committed copy in deploy/ is used instead.
DATA_PATH = ROOT / "data" / "processed" / "clean.parquet"
if not DATA_PATH.exists():
    DATA_PATH = ROOT / "deploy" / "clean.parquet"


@st.cache_data
def load_data():
    return pd.read_parquet(DATA_PATH)


df = load_data()
tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Hotspots", "Predictor", "Priority list"]
)

# ---------------------------------------------------------------- Overview
with tab1:
    closed = df[df["has_target"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Complaints", f"{len(df):,}")
    c2.metric("Median hours to close", f"{closed['resolution_hours'].median():.1f}")
    c3.metric("Open complaints", f"{(df['status'] != 'Closed').sum():,}")

    left, right = st.columns(2)
    left.subheader("Most common complaint types")
    left.bar_chart(df["complaint_type"].value_counts().head(10))

    right.subheader("Median hours to close, by agency")
    agg = closed.groupby("agency")["resolution_hours"].agg(["median", "count"])
    right.bar_chart(agg[agg["count"] >= 500]["median"].sort_values())

# ---------------------------------------------------------------- Hotspots
with tab2:
    types = df["complaint_type"].value_counts().head(15).index.tolist()
    col_a, col_b, col_c = st.columns(3)
    ctype = col_a.selectbox("Complaint type", types, index=0)
    eps = col_b.slider("Radius (metres)", 50, 400, 150, step=25)
    min_pts = col_c.slider("Minimum complaints per hotspot", 5, 60, 25, step=5)

    d = df[(df["complaint_type"] == ctype)].dropna(
        subset=["latitude", "longitude"]).copy()
    coords = np.radians(d[["latitude", "longitude"]].values)
    d["cluster"] = DBSCAN(eps=eps / 6371000, min_samples=min_pts,
                          metric="haversine",
                          algorithm="ball_tree").fit_predict(coords)
    d["color"] = np.where(d["cluster"] >= 0, "#d62728", "#b0b0b0")

    n_clusters = d.loc[d["cluster"] >= 0, "cluster"].nunique()
    noise = (d["cluster"] == -1).mean()
    m1, m2, m3 = st.columns(3)
    m1.metric("Complaints with coordinates", f"{len(d):,}")
    m2.metric("Hotspots found", n_clusters)
    m3.metric("Share not in a hotspot", f"{noise:.0%}")

    st.map(d, latitude="latitude", longitude="longitude",
           color="color", size=25)
    st.caption("Red points are inside a hotspot, grey points are not. "
               "Sparse complaint types give few or no hotspots in this sample.")

# --------------------------------------------------------------- Predictor
with tab3:
    st.subheader("Predict a new complaint")
    cats_r = resolution["cats"]

    top_agency = (df.groupby("complaint_type")["agency"]
                    .agg(lambda s: s.mode().iloc[0]))

    f1, f2 = st.columns(2)
    ctype_in = f1.selectbox("Complaint type", cats_r["complaint_type"],
                            key="p_type")
    default_agency = top_agency.get(ctype_in, cats_r["agency"][0])
    agency_in = f1.selectbox(
        "Agency", cats_r["agency"],
        index=cats_r["agency"].index(default_agency)
        if default_agency in cats_r["agency"] else 0)
    descr_in = f1.selectbox("Descriptor", cats_r["descriptor"])
    loc_in = f2.selectbox("Location type", cats_r["location_type"])
    boro_in = f2.selectbox("Borough", cats_r["borough"])
    date_in = f2.date_input("Date", datetime(2024, 12, 1))
    time_in = f2.time_input("Time", time(9, 30))

    if st.button("Predict"):
        c = Complaint(complaint_type=ctype_in, agency=agency_in,
                      descriptor=descr_in, location_type=loc_in,
                      borough=boro_in,
                      created_at=datetime.combine(date_in, time_in))
        hours = float(np.expm1(
            resolution["model"].predict(build_frame(resolution, c))[0]))
        model = classifier["model"]
        proba = model.predict_proba(build_frame(classifier, c))[0]

        r1, r2 = st.columns(2)
        r1.metric("Expected time to close", f"{hours:.1f} hours",
                  f"about {hours / 24:.1f} days", delta_color="off")
        r1.caption("Typical error on unseen months is about 8 hours (median), "
                   "but can be far larger for slow complaint types.")
        r2.write("Predicted group")
        r2.bar_chart(pd.Series(proba, index=model.classes_))
        r2.caption("Based mostly on location type. 'Other' is predicted poorly.")

# ----------------------------------------------------------- Priority list
with tab4:
    path = ROOT / "reports" / "top100_priority.csv"
    if not path.exists():
        st.warning("Run notebook 05_prioritization first.")
    else:
        pr = pd.read_csv(path)
        boroughs = ["All"] + sorted(pr["borough"].dropna().unique().tolist())
        pick = st.selectbox("Borough", boroughs)
        if pick != "All":
            pr = pr[pr["borough"] == pick]
        n = st.slider("Rows", 5, 50, 20)
        st.dataframe(pr.head(n), use_container_width=True)

        top = pr.head(10).copy()
        top["label"] = top["complaint_type"] + " (" + top["unique_key"].astype(str) + ")"
        pts = [c for c in top.columns if c.startswith("pts_")]
        st.subheader("What drove the top 10 scores")
        st.bar_chart(top.set_index("label")[pts])
        st.caption("Weights and impact values are my assumptions, so the score "
                   "is a decision aid, not a validated measure of urgency.")