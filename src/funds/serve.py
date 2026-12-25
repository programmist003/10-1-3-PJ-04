"""Сервис скоринга закредитованности фонда (FastAPI) поверх models/model.joblib.

Запуск (из корня репозитория):
    uv run python src/funds/serve.py
    uv run uvicorn src.funds.serve:app --host 127.0.0.1 --port 8000

Модель загружается один раз при импорте модуля; работа полностью офлайн.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"
FEATURES_PATH = ROOT / "models" / "feature_columns.json"

# --- Модель загружается один раз при импорте ---
_bundle: dict[str, Any] = joblib.load(MODEL_PATH)
MODEL = _bundle["model"]
THRESHOLD = float(_bundle["threshold"])
ESTIMATOR_NAME = str(_bundle.get("estimator_name", type(MODEL).__name__))

if FEATURES_PATH.exists():
    FEATURE_COLUMNS: list[str] = list(
        json.loads(FEATURES_PATH.read_text(encoding="utf-8"))["feature_columns"]
    )
else:
    FEATURE_COLUMNS = list(_bundle["feature_columns"])

_bundle_cols = list(_bundle.get("feature_columns", FEATURE_COLUMNS))
if FEATURE_COLUMNS != _bundle_cols:
    raise RuntimeError(
        "порядок признаков в models/feature_columns.json не совпадает с моделью: "
        f"{FEATURE_COLUMNS} != {_bundle_cols}"
    )


class FundFeatures(BaseModel):
    """13 признаков фонда; лишние поля игнорируются, строки/NaN/Inf отвергаются."""

    model_config = ConfigDict(extra="ignore")

    log_income: float
    log_rest: float
    share_target_expenses: float
    share_admin_expenses: float
    log_share_rest: float
    okopf_70401: float
    okopf_70403: float
    okopf_other: float
    is_moscow: float
    year: float
    reported: float
    staff_mid: float
    staff_present: float

    @field_validator("*", mode="before")
    @classmethod
    def _number_only(cls, v: Any, info: Any) -> Any:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{info.field_name}: ожидается число")
        return v


def predict_row(row: dict[str, Any]) -> dict[str, Any]:
    """Скоринг одной строки признаков (JSON-совместимый словарь)."""
    missing = [c for c in FEATURE_COLUMNS if c not in row]
    if missing:
        raise ValueError("не хватает признаков: " + ", ".join(missing))
    values: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        raw = row[col]
        if isinstance(raw, bool):
            raise ValueError(f"{col}: ожидается число")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{col}: ожидается число") from exc
        if not math.isfinite(val):
            raise ValueError(f"{col}: ожидается конечное число")
        values[col] = val

    x = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    probability = float(MODEL.predict_proba(x)[0, 1])
    return {
        "probability": probability,
        "prediction": int(probability >= THRESHOLD),
        "threshold": THRESHOLD,
        "model": ESTIMATOR_NAME,
    }


app = FastAPI(
    title="Скоринг закредитованности фондов",
    description="Бинарная классификация «закредитован» по 13 признакам отчётности.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: FundFeatures) -> dict[str, Any]:
    values = payload.model_dump()
    bad = [name for name, val in values.items() if not math.isfinite(val)]
    if bad:
        # NaN/Inf отвергаем сами: стандартный 422 pydantic не сериализует NaN в теле ошибки
        raise HTTPException(
            status_code=422,
            detail="нечисловые значения (NaN/Inf): " + ", ".join(bad),
        )
    return predict_row(values)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
