"""Тесты сервиса и CLI скоринга (без поднятия реального сервера)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from funds.serve import ESTIMATOR_NAME, FEATURE_COLUMNS, THRESHOLD, app

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "src" / "funds" / "cli.py"

# Синтетические признаки (не реальный фонд): фонд 70400 из Москвы за 2021 год.
SYNTHETIC = {
    "log_income": 14.0,
    "log_rest": 12.0,
    "share_target_expenses": 0.85,
    "share_admin_expenses": 0.12,
    "log_share_rest": 0.13,
    "okopf_70401": 0,
    "okopf_70403": 0,
    "okopf_other": 1,
    "is_moscow": 1,
    "year": 2021,
    "reported": 1,
    "staff_mid": 10.0,
    "staff_present": 0,
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_feature_columns_from_models_json():
    meta = json.loads((ROOT / "models" / "feature_columns.json").read_text(encoding="utf-8"))
    assert FEATURE_COLUMNS == meta["feature_columns"]
    assert len(FEATURE_COLUMNS) == 13
    assert THRESHOLD == pytest.approx(float(meta["threshold"]))


def test_health(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid(client: TestClient):
    resp = client.post("/predict", json=SYNTHETIC)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"probability", "prediction", "threshold", "model"}
    assert isinstance(body["probability"], float)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["threshold"] == pytest.approx(THRESHOLD)
    assert body["threshold"] == pytest.approx(0.23)
    assert body["model"] == ESTIMATOR_NAME
    assert body["prediction"] in (0, 1)
    assert body["prediction"] == int(body["probability"] >= body["threshold"])


def test_predict_extra_field_ignored(client: TestClient):
    payload = {**SYNTHETIC, "unexpected_column": "что-то"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["probability"] == pytest.approx(
        client.post("/predict", json=SYNTHETIC).json()["probability"]
    )


def test_predict_missing_feature_422(client: TestClient):
    payload = {k: v for k, v in SYNTHETIC.items() if k != "log_income"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_string_value_422(client: TestClient):
    payload = {**SYNTHETIC, "log_income": "высокий"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422

    payload = {**SYNTHETIC, "log_income": "14.0"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_nan_422(client: TestClient):
    # httpx не сериализует NaN в json=, поэтому шлём сырое тело как у строгого клиента
    payload = {**SYNTHETIC, "log_rest": "NaN"}
    body = json.dumps(payload).replace('"NaN"', "NaN")
    resp = client.post(
        "/predict", content=body, headers={"content-type": "application/json"}
    )
    assert resp.status_code == 422


def test_cli_json_file(tmp_path: Path):
    path = tmp_path / "fund.json"
    path.write_text(json.dumps(SYNTHETIC, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(CLI), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "probability" in proc.stdout
    assert "prediction" in proc.stdout
    assert "threshold" in proc.stdout


def test_cli_jsonl_and_csv(tmp_path: Path):
    jsonl = tmp_path / "funds.jsonl"
    jsonl.write_text(
        json.dumps(SYNTHETIC, ensure_ascii=False) + "\n" + json.dumps(SYNTHETIC) + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(CLI), str(jsonl)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("probability") == 2

    csv_path = tmp_path / "funds.csv"
    header = ",".join(FEATURE_COLUMNS)
    row = ",".join(str(SYNTHETIC[c]) for c in FEATURE_COLUMNS)
    csv_path.write_text(header + "\n" + row + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(CLI), str(csv_path)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "probability" in proc.stdout


def test_cli_missing_feature_returns_2(tmp_path: Path):
    payload = {k: v for k, v in SYNTHETIC.items() if k != "year"}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(CLI), str(path)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 2
