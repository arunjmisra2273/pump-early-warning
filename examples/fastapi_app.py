from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from pump_engine import PumpEarlyWarningEngine, ReplayResponse, WindowScoreResponse

# Load from either a local bundle path OR a Hugging Face repo ID
MODEL_LOCAL_PATH = os.getenv("PUMP_MODEL_DIR", "artifacts/pump_cnn1d_v1")
MODEL_HF_REPO = os.getenv("PUMP_HF_REPO", "")

engine: PumpEarlyWarningEngine | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global engine
    if MODEL_HF_REPO:
        engine = PumpEarlyWarningEngine.from_pretrained(MODEL_HF_REPO)
    else:
        engine = PumpEarlyWarningEngine.from_local(MODEL_LOCAL_PATH)
    yield
    engine = None


app = FastAPI(title="Water Pump Early-Warning API", version="1.0.0", lifespan=lifespan)


class WindowScoreRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, description="Up to 60 minute-level sensor rows")
    alert_threshold: float | None = Field(default=None, ge=0.0, le=100.0)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_id": engine.manifest["model_id"], "model_type": engine.manifest["model_type"]}


@app.post("/pump/replay", response_model=ReplayResponse)
async def replay_csv(
    file: UploadFile = File(...),
    downsample_minutes: int = Query(default=15, ge=1, le=120),
    alert_threshold: float | None = Query(default=None, ge=0.0, le=100.0),
    persistence_minutes: int | None = Query(default=None, ge=1, le=240),
) -> ReplayResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    raw_bytes = await file.read()
    return engine.replay_csv(
        raw_bytes,
        downsample_minutes=downsample_minutes,
        alert_threshold=alert_threshold,
        persistence_minutes=persistence_minutes,
    )


@app.post("/pump/score-window", response_model=WindowScoreResponse)
def score_window(payload: WindowScoreRequest) -> WindowScoreResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame(payload.records)
    return engine.score_latest_window(df, alert_threshold=payload.alert_threshold, top_k=payload.top_k)