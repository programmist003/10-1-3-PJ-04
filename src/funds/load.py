"""Загрузка выгрузки бухгалтерской отчётности российских фондов (бриф 4).

Скрипт читает два XLSX из ``data/buh_dump`` (лист ``report``, шапка в 4-й
строке), приводит имена колонок и типы, добавляет колонку источника и
сохраняет единый датафрейм в ``data/processed/funds.parquet``.

Запуск::

    uv run python src/funds/load.py
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "buh_dump"
PROCESSED_DIR = ROOT / "data" / "processed"

SHEET_NAME = "report"
HEADER_ROW = 3  # шапка лежит в 4-й строке листа (0-based индекс 3)
SOURCE_COLUMN = "Источник"
SOURCE_LABELS = ("Москва", "Регионы")
# файлы ищутся по началу имени в NFC-форме: в дампе имя московского файла
# записано в разложенной (NFD) юникод-форме, поэтому точное сравнение строк
# ненадёжно
SOURCE_PREFIXES = {"Москва": "Выборка", "Регионы": "Организации"}

RUB_RE = re.compile(r"^\d{4}, .*RUB$")
STAFF_RE = re.compile(r"^\d{4}, Среднесписочная численность работников$")
INT_COLUMNS = (
    "Регистрационный номер",
    "Код налогоплательщика",
    "Код ОКАТО",
    "Код ОКТМО",
    "Код ОКОПФ",
)
DATE_COLUMN = "Дата регистрации"
# даты раньше этой отсечки — артефакт Excel-серий (нулевая дата 30.12.1899)
MIN_VALID_DATE = pd.Timestamp("1900-01-01")


def clean_column_names(columns: pd.Index) -> list[str]:
    """Убрать переводы строк, лишние пробелы и пронумеровать дубликаты."""
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    for raw in columns:
        name = " ".join(str(raw).replace("\r", " ").replace("\n", " ").split())
        name = re.sub(r"\s+,", ",", name).strip()
        if not name or name.startswith("Unnamed:"):
            name = "без_названия"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        cleaned.append(name)
    return cleaned


def find_source_files(data_dir: Path) -> dict[str, Path]:
    """Найти оба XLSX по началу имени (в NFC-форме)."""
    found: dict[str, Path] = {}
    if not data_dir.is_dir():
        raise FileNotFoundError(f"нет каталога с данными: {data_dir}")
    for entry in sorted(os.listdir(data_dir)):
        nfc = unicodedata.normalize("NFC", entry)
        if not nfc.lower().endswith(".xlsx") or "Описание" in nfc:
            continue
        for label, prefix in SOURCE_PREFIXES.items():
            if nfc.startswith(prefix):
                found[label] = data_dir / entry
    missing = [label for label in SOURCE_PREFIXES if label not in found]
    if missing:
        raise FileNotFoundError(f"в {data_dir} не найдены файлы для: {', '.join(missing)}")
    return found


def read_report(path: Path) -> pd.DataFrame:
    """Прочитать лист report: шапка в 4-й строке, данные с 5-й."""
    df = pd.read_excel(path, sheet_name=SHEET_NAME, header=HEADER_ROW)
    df = df.dropna(how="all")
    df.columns = clean_column_names(df.columns)
    return df.reset_index(drop=True)


def to_nullable_int(series: pd.Series, column: str) -> pd.Series:
    """Числовой код в nullable Int64, если все значения целые."""
    numeric = pd.to_numeric(series, errors="coerce")
    fractional = numeric.dropna() % 1 != 0
    if fractional.any():
        raise ValueError(f"колонка {column!r} содержит нецелые значения")
    return numeric.round().astype("Int64")


def normalize(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Привести типы одного источника и добавить колонку источника."""
    df = df.copy()
    stats: dict[str, int] = {}

    if "№" in df.columns:
        df = df.rename(columns={"№": "№ в источнике"})

    # ОГРН / ИНН / ОКАТО / ОКТМО / ОКОПФ — целочисленные коды
    for column in INT_COLUMNS:
        if column in df.columns:
            df[column] = to_nullable_int(df[column], column)

    # даты: Excel-серии и строки -> datetime64, артефакты (до 1900 г.) -> NaT
    if DATE_COLUMN in df.columns:
        raw = df[DATE_COLUMN]
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=True)
        artifact = parsed < MIN_VALID_DATE
        stats["дат_артефактов_Excel"] = int(artifact.sum())
        stats["дат_не_распознано"] = int((parsed.isna() & raw.notna()).sum())
        parsed = parsed.mask(artifact)
        df[DATE_COLUMN] = parsed

    # финансовые колонки вида "2017, Доходы, RUB" -> float
    failed_cells = 0
    for column in [c for c in df.columns if RUB_RE.match(c)]:
        raw = df[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        failed_cells += int((numeric.isna() & raw.notna()).sum())
        df[column] = numeric
    stats["руб_колонок"] = sum(1 for c in df.columns if RUB_RE.match(c))
    stats["руб_не_распознано"] = failed_cells

    # численность работников хранится диапазонами-строками ("0 - 5") — не трогаем числами
    for column in [c for c in df.columns if STAFF_RE.match(c)]:
        values = df[column].astype("string").str.strip()
        df[column] = values.mask(values == "")
    stats["численность_колонок"] = sum(1 for c in df.columns if STAFF_RE.match(c))

    source = pd.Series(label, index=df.index, name=SOURCE_COLUMN)
    df = pd.concat([source, df], axis=1)
    return df, stats


def save_frame(df: pd.DataFrame, processed_dir: Path) -> Path:
    """Сохранить датафрейм: parquet, при отсутствии pyarrow — csv.gz."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / "funds.parquet"
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except (ImportError, ModuleNotFoundError, ValueError) as exc:  # нет pyarrow
        csv_path = processed_dir / "funds.csv.gz"
        df.to_csv(csv_path, index=False, compression="gzip")
        print(f"parquet недоступен ({exc}); сохранено в {csv_path.name}")
        return csv_path


def print_summary(funds: pd.DataFrame, out_path: Path, per_source: dict[str, tuple[int, int]]) -> None:
    """Краткая сводка: размеры, пропуски, типы, путь результата."""
    print("\n=== Загрузка данных фондов ===")
    for label in SOURCE_LABELS:
        if label in per_source:
            rows, cols = per_source[label]
            print(f"  {label:<8} строк: {rows:>6}  колонок: {cols:>4}")
    print(f"  Итого    строк: {len(funds):>6}  колонок: {funds.shape[1]:>4}")
    print(f"  Колонка источника: {SOURCE_COLUMN} — {' / '.join(SOURCE_LABELS)}")

    missing_share = funds.isna().mean().sort_values(ascending=False)
    print("\n  Топ-10 колонок по доле пропусков:")
    for column, share in missing_share.head(10).items():
        print(f"    {share * 100:6.1f}%  {column}")

    dtypes = funds.dtypes.astype(str).value_counts()
    print("\n  Типы колонок:")
    for dtype, count in dtypes.items():
        print(f"    {dtype:<14} {count:>4}")

    size_mb = out_path.stat().st_size / 1e6
    print(f"\n  Файл: {out_path} ({size_mb:.2f} МБ)")


def main() -> int:
    files = find_source_files(DATA_DIR)
    frames: list[pd.DataFrame] = []
    per_source: dict[str, tuple[int, int]] = {}

    for label in SOURCE_LABELS:
        path = files[label]
        raw = read_report(path)
        normalized, stats = normalize(raw, label)
        per_source[label] = (len(normalized), raw.shape[1])
        print(f"[{label}] {path.name}: {len(raw)} строк x {raw.shape[1]} колонок")
        for key, value in stats.items():
            print(f"    {key}: {value}")
        frames.append(normalized)

    columns = [list(frame.columns) for frame in frames]
    if columns[0] != columns[1]:
        raise ValueError("набор колонок в файлах не совпадает")

    funds = pd.concat(frames, ignore_index=True)
    out_path = save_frame(funds, PROCESSED_DIR)
    print_summary(funds, out_path, per_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
