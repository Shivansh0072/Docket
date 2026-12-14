from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="Docket API",
    description="Predictions and rankings built on NYC 311 data (2024 sample).",
    version="0.1.0",
)

MODEL_DIR = ROOT / "models"
if not (MODEL_DIR / "resolution_bundle.joblib").exists():
    MODEL_DIR = ROOT / "deploy"

resolution = joblib.load(MODEL_DIR / "resolution_bundle.joblib")
classifier = joblib.load(MODEL_DIR / "classifier_bundle.joblib")


class Complaint(BaseModel):
    complaint_type: str = Field(examples=["HEAT/HOT WATER"])
    agency: str = Field(examples=["HPD"])
    descriptor: str = Field(default="Unknown", examples=["ENTIRE BUILDING"])
    location_type: str = Field(examples=["RESIDENTIAL BUILDING"])
    borough: str = Field(examples=["BROOKLYN"])
    created_at: datetime = Field(examples=["2024-12-01T09:30:00"])


def build_frame(bundle, c: Complaint) -> pd.DataFrame:
    row = {
        "agency": c.agency,
        "complaint_type": c.complaint_type,
        "descriptor": c.descriptor,
        "location_type": c.location_type,
        "borough": c.borough.upper(),
        "created_hour": c.created_at.hour,
        "created_dow": c.created_at.weekday(),
        "created_month": c.created_at.month,
    }
    df = pd.DataFrame([row])
    for col, cats in bundle["cats"].items():
        value = df[col].iloc[0]
        # values never seen in training become missing, not an error
        df[col] = pd.Categorical([value if value in cats else None],
                                 categories=cats)
    return df[bundle["features"]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/resolution")
def predict_resolution(c: Complaint):
    X = build_frame(resolution, c)
    hours = float(np.expm1(resolution["model"].predict(X)[0]))
    unseen = [col for col in resolution["cats"] if pd.isna(X[col].iloc[0])]
    return {
        "expected_hours": round(hours, 1),
        "expected_days": round(hours / 24, 1),
        "unseen_values": unseen,
        "note": "Typical error on unseen months is about 8 hours (median) "
                "but can be far larger for slow complaint types.",
    }


@app.post("/predict/category")
def predict_category(c: Complaint):
    X = build_frame(classifier, c)
    model = classifier["model"]
    proba = model.predict_proba(X)[0]
    order = np.argsort(proba)[::-1]
    return {
        "predicted_group": str(model.classes_[order[0]]),
        "probabilities": {str(model.classes_[i]): round(float(proba[i]), 3)
                          for i in order},
        "note": "Based mostly on location type. 'Other' is predicted poorly.",
    }


@app.get("/priority/top")
def priority_top(limit: int = 20, borough: str | None = None):
    path = ROOT / "reports" / "top100_priority.csv"
    if not path.exists():
        raise HTTPException(404, "Run notebook 05_prioritization first.")
    df = pd.read_csv(path)
    if borough:
        df = df[df["borough"].str.upper() == borough.upper()]
    return df.head(max(1, min(limit, 100))).to_dict(orient="records")