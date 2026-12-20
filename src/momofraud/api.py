"""FastAPI service for real-time scoring.  Run:  uvicorn momofraud.api:app --port 8000"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import load_config, resolve
from .scoring import FraudScorer

STATE: dict = {}


class Transaction(BaseModel):
    step: int = Field(..., ge=1, description="Hour index since the start of the log (1-based)")
    type: Literal["TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT", "PAYMENT"]
    amount: float = Field(..., ge=0)
    nameOrig: str | None = None
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest: str
    oldbalanceDest: float = Field(0.0, ge=0)
    newbalanceDest: float = Field(0.0, ge=0)

    model_config = {"json_schema_extra": {"example": {
        "step": 744, "type": "TRANSFER", "amount": 181000.0, "nameOrig": "C1305486145",
        "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "nameDest": "C553264065",
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0}}}


class ScoreResponse(BaseModel):
    score: float
    is_alert: bool
    threshold: float
    risk_level: Literal["low", "medium", "high"]
    scored: bool
    latency_ms: float
    reason: str | None = None
    top_factors: list[dict] | None = None


def _load():
    cfg = load_config(os.environ.get("MOMOFRAUD_CONFIG"))
    mdir = resolve(os.environ.get("MOMOFRAUD_MODEL_DIR", cfg["paths"]["model_dir"]))
    STATE["cfg"] = cfg
    STATE["scorer"] = FraudScorer(mdir / "xgb_fraud.json", mdir / "model_meta.json")
    if os.environ.get("MOMOFRAUD_WARM_START", "0") == "1":       # optional: rebuild recipient state
        from .data import load_paysim
        STATE["scorer"].warm_start(load_paysim(cfg))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    yield


app = FastAPI(title="Mobile Money Fraud Detection API", version=__version__, lifespan=lifespan)


def _scorer() -> FraudScorer:
    if "scorer" not in STATE:
        _load()
    return STATE["scorer"]


@app.get("/health")
def health():
    s = _scorer()
    return {"status": "ok", "model_version": s.meta["model_version"], "threshold": s.threshold,
            "scored": s.n_scored, "alerts": s.n_alerts}


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction, explain: bool = False):
    """Score one transaction. Transactions must be sent in chronological order."""
    return _scorer().score(tx.model_dump(), explain=explain)


@app.post("/score/batch")
def score_batch(txs: list[Transaction]):
    if len(txs) > 5000:
        raise HTTPException(413, "Batch limited to 5000 transactions")
    txs = sorted(txs, key=lambda t: t.step)
    return [_scorer().score(t.model_dump()) for t in txs]


@app.get("/metrics")
def metrics():
    p = resolve(STATE.get("cfg", load_config())["paths"]["report_dir"]) / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "metrics.json not found - run the training pipeline first")
    return json.loads(p.read_text())


@app.get("/dashboard")
def dashboard():
    p = resolve(STATE.get("cfg", load_config())["paths"]["report_dir"]) / "dashboard.html"
    if not p.exists():
        raise HTTPException(404, "dashboard.html not found - run `python -m momofraud dashboard`")
    return FileResponse(p, media_type="text/html")
