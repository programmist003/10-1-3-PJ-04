"""CLI скоринга закредитованности фонда по сохранённой модели models/model.joblib.

Использование:
    uv run python src/funds/cli.py path/to/fund.json     # один объект
    uv run python src/funds/cli.py funds.json            # список объектов
    uv run python src/funds/cli.py funds.jsonl           # по строке на фонд
    uv run python src/funds/cli.py funds.csv             # колонки = 13 признаков

Печатает по одной строке на фонд: probability, prediction, threshold, model.
Код возврата 0 при успехе, 2 — при ошибке входа.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from serve import ESTIMATOR_NAME, FEATURE_COLUMNS, THRESHOLD, predict_row  # noqa: E402


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Читает JSON-объект, JSON-список, JSONL или CSV в список словарей."""
    if not path.exists():
        raise FileNotFoundError(f"файл не найден: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        for num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"строка {num}: ожидался JSON-объект")
            rows.append(obj)
        return rows
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if isinstance(data.get("rows"), list):
            data = data["rows"]
        else:
            data = [data]
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise ValueError("ожидался JSON-объект, список объектов, JSONL или CSV")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Скоринг закредитованности фонда по 13 признакам модели."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="файл: JSON-объект, JSON-список, .jsonl или .csv с признаками фонда",
    )
    args = parser.parse_args(argv)

    try:
        rows = load_rows(args.input)
    except Exception as exc:  # noqa: BLE001
        print(f"ошибка чтения входа: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print("ошибка: вход пуст", file=sys.stderr)
        return 2

    for idx, row in enumerate(rows, 1):
        try:
            res = predict_row(row)
        except ValueError as exc:
            print(f"фонд #{idx}: ошибка: {exc}", file=sys.stderr)
            return 2
        print(
            f"фонд #{idx}: probability={res['probability']:.6f} "
            f"prediction={res['prediction']} threshold={res['threshold']:.2f} "
            f"model={res['model']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
