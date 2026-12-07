"""FastAPI application for employee attrition risk scoring and explanation."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from schemas import (
    BatchResponse,
    CalibrationResponse,
    ComparisonResponse,
    HealthResponse,
    InsightsResponse,
    MetadataResponse,
    PredictRequest,
    PredictResponse,
)
from predictor import MAX_BATCH_ROWS, AttritionPredictor

STATE: dict[str, AttritionPredictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = AttritionPredictor()
    yield
    STATE.clear()


def get_predictor() -> AttritionPredictor:
    predictor = STATE.get("predictor")
    if predictor is None:  # pragma: no cover - defensive
        raise HTTPException(status_code=503, detail="Model artefacts are still loading.")
    return predictor


app = FastAPI(
    title="Employee Attrition Risk API",
    description=(
        "Probabilistic attrition-risk scoring with SHAP explanations. Predictions indicate risk, "
        "not certainty, and must only guide supportive retention actions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> dict:
    return get_predictor().health_payload()


@app.get("/metadata", response_model=MetadataResponse)
def metadata() -> dict:
    return get_predictor().metadata_payload()


@app.get("/model/comparison", response_model=ComparisonResponse)
def model_comparison() -> dict:
    return get_predictor().comparison_payload()


@app.get("/model/insights", response_model=InsightsResponse)
def model_insights() -> dict:
    return get_predictor().insights_payload()


@app.get("/model/calibration", response_model=CalibrationResponse)
def model_calibration() -> dict:
    calibration = get_predictor().calibration_payload()
    if calibration is None:
        raise HTTPException(
            status_code=503,
            detail="Calibration report is missing; re-run `python ml/evaluate.py`.",
        )
    return calibration


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> dict:
    employee = {
        key: value for key, value in payload.employee.model_dump().items() if value is not None
    }
    return get_predictor().predict(employee, payload.threshold)


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
) -> dict:
    predictor = get_predictor()
    if not (0.0 <= threshold <= 1.0):
        raise HTTPException(status_code=400, detail="threshold must be between 0.0 and 1.0.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if frame.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV has no data rows.")
    if len(frame) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"CSV has {len(frame)} rows; the maximum is {MAX_BATCH_ROWS}.",
        )

    lowered = {str(c).strip().lower(): c for c in frame.columns}
    missing = [
        column for column in predictor.metadata["core_signals"] if column.lower() not in lowered
    ]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "Missing required columns: "
                + ", ".join(missing)
                + ". Download the sample CSV to see the expected schema."
            )
        )  # noqa: RUF001

    frame = frame.rename(columns={original: original.strip() for original in lowered.values()})
    records = frame.to_dict("records")
    return predictor.predict_batch(records, threshold, file.filename or "uploaded.csv")


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
