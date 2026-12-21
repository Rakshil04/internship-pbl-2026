"""Pandas-backed CSV prediction history logger for the Streamlit application."""

from __future__ import annotations

from datetime import datetime
from typing import Dict

import pandas as pd

from .config import PREDICTION_HISTORY_PATH, ensure_directories

HISTORY_COLUMNS = [
    "timestamp",
    "image_name",
    "predicted_class",
    "display_name",
    "crop",
    "condition",
    "status",
    "severity",
    "confidence_pct",
    "health_score",
    "affected_area_pct",
    "model_name",
]


def load_history() -> pd.DataFrame:
    """Load persisted prediction history CSV as a Pandas DataFrame."""
    ensure_directories()
    if not PREDICTION_HISTORY_PATH.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        df = pd.read_csv(PREDICTION_HISTORY_PATH)
        return df
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def append_prediction(image_name: str, result_dict: Dict[str, object]) -> pd.DataFrame:
    """Append a prediction entry to CSV history and return the updated DataFrame."""
    df = load_history()
    new_row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image_name": image_name,
                "predicted_class": result_dict["class_name"],
                "display_name": result_dict["display_name"],
                "crop": result_dict["crop"],
                "condition": result_dict["condition"],
                "status": result_dict["status"],
                "severity": result_dict["severity"],
                "confidence_pct": round(float(result_dict["confidence"]) * 100.0, 2),
                "health_score": result_dict["health_metrics"]["health_score"],
                "affected_area_pct": result_dict["health_metrics"]["affected_area_pct"],
                "model_name": result_dict["model_name"],
            }
        ]
    )
    updated = pd.concat([new_row, df], ignore_index=True)
    updated.to_csv(PREDICTION_HISTORY_PATH, index=False)
    return updated


def clear_history() -> None:
    """Reset the persisted prediction history CSV."""
    ensure_directories()
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(PREDICTION_HISTORY_PATH, index=False)
