"""Data loading for the PaySim mobile-money log.

The raw CSV is ~490 MB / 6.36M rows. Only TRANSFER and CASH_OUT rows contain fraud, so we
stream the file in chunks, keep those rows, and replace the string account names by stable
64-bit hashes (small and consistent across chunks). The result is cached as parquet.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import resolve

TYPE_CODE = {"TRANSFER": 0, "CASH_OUT": 1}
RAW_DTYPES = {
    "step": "int16", "type": "category", "amount": "float64",
    "nameOrig": "string", "oldbalanceOrg": "float64", "newbalanceOrig": "float64",
    "nameDest": "string", "oldbalanceDest": "float64", "newbalanceDest": "float64",
    "isFraud": "int8", "isFlaggedFraud": "int8",
}
REQUIRED = list(RAW_DTYPES)


def _hash_names(s: pd.Series) -> np.ndarray:
    return pd.util.hash_array(s.astype(str).to_numpy(dtype=object))


def load_paysim(cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """Return the filtered, time-ordered transactions as a compact DataFrame."""
    cache = resolve(cfg["data"]["cache_dir"]) / "paysim_filtered.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    raw = resolve(cfg["data"]["paysim_path"])
    if not raw.exists():
        raise FileNotFoundError(
            f"PaySim file not found at {raw}. Download it from "
            "https://www.kaggle.com/ntnu-testimon/paysim1 and set data.paysim_path in the config."
        )
    keep_types = cfg["data"]["transaction_types"]
    parts = []
    for chunk in pd.read_csv(raw, dtype=RAW_DTYPES, chunksize=cfg["data"]["chunk_size"]):
        missing = set(REQUIRED) - set(chunk.columns)
        if missing:
            raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")
        chunk = chunk[chunk["type"].isin(keep_types)]
        out = pd.DataFrame({
            "step": chunk["step"].astype("int16").to_numpy(),
            "type": chunk["type"].astype(str).map(TYPE_CODE).astype("int8").to_numpy(),
            "amount": chunk["amount"].astype("float32").to_numpy(),
            "oldbalanceOrg": chunk["oldbalanceOrg"].astype("float32").to_numpy(),
            "newbalanceOrig": chunk["newbalanceOrig"].astype("float32").to_numpy(),
            "oldbalanceDest": chunk["oldbalanceDest"].astype("float32").to_numpy(),
            "newbalanceDest": chunk["newbalanceDest"].astype("float32").to_numpy(),
            "orig_id": _hash_names(chunk["nameOrig"]),
            "dest_id": _hash_names(chunk["nameDest"]),
            "isFlaggedFraud": chunk["isFlaggedFraud"].astype("int8").to_numpy(),
            "isFraud": chunk["isFraud"].astype("int8").to_numpy(),
        })
        parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)   # strict time order
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def hourly_aggregates(cfg: dict) -> pd.DataFrame:
    """Hourly time series over ALL transaction types (used for the time-series analysis)."""
    cache = resolve(cfg["data"]["cache_dir"]) / "hourly.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    raw = resolve(cfg["data"]["paysim_path"])
    frames = []
    usecols = ["step", "type", "amount", "isFraud"]
    for chunk in pd.read_csv(raw, usecols=usecols, chunksize=cfg["data"]["chunk_size"]):
        chunk["fraud_amount"] = chunk["amount"] * chunk["isFraud"]
        g = chunk.groupby(["step", "type"]).agg(
            n=("amount", "size"), amount=("amount", "sum"),
            n_fraud=("isFraud", "sum"), fraud_amount=("fraud_amount", "sum")).reset_index()
        frames.append(g)
    agg = pd.concat(frames).groupby(["step", "type"], as_index=False).sum()
    cache.parent.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(cache, index=False)
    return agg


def temporal_split(df: pd.DataFrame, cfg: dict):
    s = cfg["split"]
    tr = df[df["step"] <= s["train_end_step"]]
    va = df[(df["step"] > s["train_end_step"]) & (df["step"] <= s["valid_end_step"])]
    te = df[df["step"] > s["valid_end_step"]]
    return tr, va, te
