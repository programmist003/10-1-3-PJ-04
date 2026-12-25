"""Признаки и цели для ML-части проекта (итоговый проект, бриф 4).

Собирает панельный датасет «фонд × год» из ``data/processed/funds.parquet``:
признаки — экзогенный профиль фонда за отчётный год (суммы формы о целевом
использовании средств, доли расходов, ОКОПФ, регион, год, признак сдачи
отчётности, численность за 2017–2018), цели — закредитованность и доля
кредиторки.

Жёсткое правило: компоненты целей (пассивы, заёмные средства, кредиторская
задолженность) и производные от них (долговая нагрузка, кредиторка/пассивы)
в признаки не входят — они перечислены в ``LEAK_COLUMNS`` и используются
только для расчёта целей.

Запуск как модуля не требуется: ``build_panel()`` вызывается из
``src/funds/train.py``.

Идентификаторы (наименования, ИНН, ОГРН, адреса) в датасет признаков не
попадают; внутренний ключ фонда ``_fund_key`` нужен только для групповой
проверки утечки между годами и в признаки/отчёт не выводится.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed" / "funds.parquet"

YEARS = tuple(range(2017, 2022))
EXCLUDED_OKOPF = 20200  # 5 строк «общественных организаций» — не фонды
MOSCOW_SOURCE = "Москва"
# Экономически осмысленный диапазон доли кредиторки (цель B): [0, 1].
# Значения < 0 (кредиторка отрицательная) и > 1 (кредиторка больше пассивов —
# аномалия данных/баланса) в регрессию не идут; см. regression_dataset.
TARGET_REG_RANGE = (0.0, 1.0)

# Показатели-источники (одна колонка на год).
SRC = {
    "income": "Всего поступило средств, RUB",
    "used": "Всего использовано средств, RUB",
    "rest": "Остаток средств на конец отчетного года, RUB",
    "target_exp": "Расходы на целевые мероприятия, RUB",
    "admin_exp": "Расходы на содержание аппарата управления, RUB",
    "staff": "Среднесписочная численность работников",
    # --- только для расчёта целей, в признаки не входят ---
    "liabilities": "Пассивы всего, RUB",
    "borrowings": "Заёмные средства (краткосрочные), RUB",
    "payables": "Кредиторская задолженность, RUB",
}

# Итоговый упорядоченный список признаков модели.
FEATURE_COLUMNS: list[str] = [
    "log_income",            # signed log1p(«Всего поступило средств»)
    "log_rest",              # signed log1p(«Остаток средств на конец года»)
    "share_target_expenses", # целевые расходы / всего использовано (клип [0, 1])
    "share_admin_expenses",  # расходы на аппарат / всего использовано (клип [0, 1])
    "log_share_rest",        # sign(x)·log1p(остаток / поступления)
    "okopf_70401",           # благотворительный фонд (база)
    "okopf_70403",           # общественный фонд
    "okopf_other",           # 70400 / 70404
    "is_moscow",             # зарегистрирован в Москве
    "year",                  # отчётный год
    "reported",              # «сдал отчётность»: заполнено поступило или использовано
    "staff_mid",             # середина диапазона численности (только 2017–2018)
    "staff_present",         # индикатор «численность есть»
]

# Колонки, исключённые из признаков из-за утечки (компоненты целей и их производные).
LEAK_COLUMNS: list[str] = [
    "Пассивы всего, RUB — знаменатель обеих целей",
    "Заёмные средства (краткосрочные), RUB — компонент целевой переменной классификации",
    "Кредиторская задолженность, RUB — компонент обеих целей",
    "долговая нагрузка (Заёмные средства (краткосрочные) + Кредиторская задолженность) / Пассивы всего — цель (A)",
    "доля кредиторки / кредиторка-к-пассивам (Кредиторская задолженность / Пассивы всего) — цель (B)",
]

# Текстовые диапазоны численности: «0 - 5», «501 - 1 000» -> середина интервала.
_RANGE_RE = re.compile(r"^\s*([\d\s]+?)\s*-\s*([\d\s]+?)\s*$")


def _col(year: int, name: str) -> str:
    return f"{year}, {name}"


def _signed_log1p(x: pd.Series) -> pd.Series:
    """log1p с сохранением знака: sign(x) * log1p(|x|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def _parse_staff(value: object) -> float:
    """Середина диапазона численности работников ('51 - 100' -> 75.5)."""
    if pd.isna(value):
        return np.nan
    m = _RANGE_RE.match(str(value))
    if not m:
        return np.nan
    lo = int(m.group(1).replace(" ", "").replace("\u00a0", ""))
    hi = int(m.group(2).replace(" ", "").replace("\u00a0", ""))
    return (lo + hi) / 2.0


def load_raw(path: Path | str = PROCESSED) -> pd.DataFrame:
    """Читает funds.parquet и исключает 5 строк с ОКОПФ 20200."""
    raw = pd.read_parquet(path)
    raw = raw.loc[raw["Код ОКОПФ"] != EXCLUDED_OKOPF].copy()
    return raw.reset_index(drop=True)


def build_panel(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Панель «фонд × год»: признаки ``FEATURE_COLUMNS`` + цели.

    Цели:
    - ``target_clf``: (заёмные краткосрочные + кредиторка) / пассивы > 1.0,
      определима, когда известны все три компонента и пассивы > 0; иначе NaN.
    - ``target_reg``: кредиторка / пассивы, определима при известной
      кредиторке и пассивах > 0; иначе NaN.

    Служебные колонки (в признаки не входят): ``_fund_key`` (номер строки
    фонда — только для групповой проверки CV), ``target_clf``, ``target_reg``.
    """
    if raw is None:
        raw = load_raw()

    okopf = raw["Код ОКОПФ"].astype("Int64")
    okopf_arr = okopf.fillna(-1).astype(int).to_numpy()
    is_moscow = raw["Источник"].eq(MOSCOW_SOURCE).to_numpy()
    fund_key = pd.Series(np.arange(len(raw)), name="_fund_key").to_numpy()

    frames: list[pd.DataFrame] = []
    for year in YEARS:
        income = raw[_col(year, SRC["income"])].astype(float)
        used = raw[_col(year, SRC["used"])].astype(float)
        rest = raw[_col(year, SRC["rest"])].astype(float)
        target_exp = raw[_col(year, SRC["target_exp"])].astype(float)
        admin_exp = raw[_col(year, SRC["admin_exp"])].astype(float)

        # --- только для расчёта целей (в признаки не идут) ---
        liabilities = raw[_col(year, SRC["liabilities"])].astype(float)
        borrowings = raw[_col(year, SRC["borrowings"])].astype(float)
        payables = raw[_col(year, SRC["payables"])].astype(float)

        staff = raw[_col(year, SRC["staff"])].map(_parse_staff).astype(float)

        d = pd.DataFrame(index=raw.index)
        d["year"] = year
        d["log_income"] = _signed_log1p(income)
        d["log_rest"] = _signed_log1p(rest)
        d["share_target_expenses"] = np.clip(
            np.where(used > 0, target_exp / used.where(used > 0), np.nan), 0.0, 1.0)
        d["share_admin_expenses"] = np.clip(
            np.where(used > 0, admin_exp / used.where(used > 0), np.nan), 0.0, 1.0)
        share_rest = np.where(
            income > 0, rest / income.where(income > 0), np.nan)
        d["log_share_rest"] = _signed_log1p(share_rest)

        d["okopf_70401"] = (okopf_arr == 70401).astype(int)
        d["okopf_70403"] = (okopf_arr == 70403).astype(int)
        d["okopf_other"] = ((okopf_arr != 70401) & (okopf_arr != 70403)).astype(int)
        d["is_moscow"] = is_moscow.astype(int)
        d["reported"] = (income.notna() | used.notna()).astype(int)
        d["staff_mid"] = staff
        d["staff_present"] = staff.notna().astype(int)

        # --- цели ---
        liab_ok = liabilities.notna() & (liabilities > 0)
        clf_ok = liab_ok & payables.notna() & borrowings.notna()
        load = (borrowings + payables) / liabilities.where(liab_ok)
        d["target_clf"] = np.where(clf_ok, (load > 1.0).astype(float), np.nan)

        reg_ok = liab_ok & payables.notna()
        ratio = payables / liabilities.where(liab_ok)
        d["target_reg"] = np.where(reg_ok, ratio, np.nan)

        d["_fund_key"] = fund_key
        frames.append(d)

    panel = pd.concat(frames, ignore_index=True)
    return panel


def classification_dataset(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Строки, где определима цель (A) — закредитованность."""
    if panel is None:
        panel = build_panel()
    return panel.loc[panel["target_clf"].notna()].reset_index(drop=True)


def regression_dataset(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Строки, где определима цель (B) — доля кредиторки в диапазоне [0, 1].

    Определима при известной кредиторке и пассивах > 0; затем ограничивается
    экономически осмысленным диапазоном ``TARGET_REG_RANGE``: отрицательные
    значения и значения > 1 (кредиторка больше пассивов — аномалия данных)
    исключаются, чтобы тяжёлые хвосты не определяли регрессию.
    """
    if panel is None:
        panel = build_panel()
    d = panel.loc[panel["target_reg"].notna()].reset_index(drop=True)
    lo, hi = TARGET_REG_RANGE
    return d.loc[d["target_reg"].between(lo, hi)].reset_index(drop=True)


__all__ = [
    "FEATURE_COLUMNS",
    "LEAK_COLUMNS",
    "EXCLUDED_OKOPF",
    "YEARS",
    "load_raw",
    "build_panel",
    "classification_dataset",
    "regression_dataset",
]
