from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model_v1.joblib"

FEATURE_COLUMNS: List[str] = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load a trained model/pipeline for inference."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def preprocess_input(data: Dict[str, Any]) -> np.ndarray:
    """Convert API JSON payload to model feature matrix in the training column order."""
    missing = [column for column in FEATURE_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    values = []
    for column in FEATURE_COLUMNS:
        try:
            values.append(float(data[column]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {column} must be numeric") from exc

    return np.array(values, dtype=float).reshape(1, -1)


def load_feature_example() -> Dict[str, float]:
    """Return a valid example payload for documentation/tests."""
    example_path = BASE_DIR / "models" / "example_request.json"
    if example_path.exists():
        return json.loads(example_path.read_text(encoding="utf-8"))
    return {column: 0.0 for column in FEATURE_COLUMNS}
