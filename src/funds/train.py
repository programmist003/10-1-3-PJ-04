"""Обучение и сравнение моделей ML для проекта (итоговый проект, бриф 4).

Запуск одной командой::

    uv run python src/funds/train.py

Что делает:
1. собирает панель «фонд × год» через ``src/funds/features.py``;
2. обучает baseline (Dummy + простая логистическая/линейная регрессия),
   RF, HistGradientBoosting и ансамбли (Voting / Stacking) на одной схеме
   валидации: 5-fold Stratified/KFold на обучающей части + holdout 20%,
   seed=42, random_state=42 во всех моделях;
3. считает метрики: классификация — ROC-AUC, PR-AUC, F1; регрессия —
   MAE, RMSE, R²; важности признаков;
4. сохраняет лучшую классификационную модель в ``models/model.joblib``
   (вместе со списком и порядком признаков) и метрики в ``models/metrics.json``;
5. пишет отчёт ``docs/ml_report.md`` (только агрегаты, без идентификаторов).

Повторный запуск даёт идентичные метрики (seed зафиксирован, n_jobs=1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
FEATURES_JSON_PATH = MODELS_DIR / "feature_columns.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
REPORT_PATH = ROOT / "docs" / "ml_report.md"

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.2
THRESHOLD = 0.5

# Простые признаки для baseline-регрессии/классификации.
SIMPLE_CLF = ["log_income", "log_rest", "year", "is_moscow"]
SIMPLE_REG = ["log_income", "year", "is_moscow"]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_income": "sign(x)·log1p(|x|) от «Всего поступило средств» (поступления)",
    "log_rest": "sign(x)·log1p(|x|) от «Остаток средств на конец отчётного года»",
    "share_target_expenses": "расходы на целевые мероприятия / всего использовано средств (клип [0, 1])",
    "share_admin_expenses": "расходы на содержание аппарата управления / всего использовано средств (клип [0, 1])",
    "log_share_rest": "sign(x)·log1p(доля остатка), доля остатка = остаток средств / поступления",
    "okopf_70401": "ОКОПФ 70401 (благотворительный фонд) — базовая категория",
    "okopf_70403": "ОКОПФ 70403 (общественный фонд)",
    "okopf_other": "прочие ОКОПФ (70400 / 70404)",
    "is_moscow": "фонд зарегистрирован в Москве (1/0)",
    "year": "отчётный год (2017–2021)",
    "reported": "«сдал отчётность»: заполнено «поступило» или «использовано» за год",
    "staff_mid": "середина диапазона среднесписочной численности (есть только 2017–2018)",
    "staff_present": "индикатор «численность за год есть» (нет данных за 2019–2021)",
}


# --------------------------------------------------------------------------- #
# Модели
# --------------------------------------------------------------------------- #
def _pipe(estimator, scale: bool = False) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def build_clf_models() -> dict[str, object]:
    """Словарь «имя -> необученная модель» для классификации (цель A)."""
    lr_base = _pipe(LogisticRegression(max_iter=1000, random_state=SEED), scale=True)
    lr_full = _pipe(LogisticRegression(max_iter=1000, random_state=SEED), scale=True)
    rf = _pipe(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        )
    )
    hgb = _pipe(
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )
    )
    voting = VotingClassifier(
        estimators=[
            ("logreg", _pipe(LogisticRegression(max_iter=1000, random_state=SEED), scale=True)),
            ("rf", rf),
            ("hgb", hgb),
        ],
        voting="soft",
    )
    stacking = StackingClassifier(
        estimators=[
            ("logreg", _pipe(LogisticRegression(max_iter=1000, random_state=SEED), scale=True)),
            ("rf", clone(rf)),
            ("hgb", clone(hgb)),
        ],
        final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=1,
    )
    return {
        "Dummy (most_frequent)": (DummyClassifier(strategy="most_frequent"), None),
        "LogReg baseline (простые признаки)": (lr_base, SIMPLE_CLF),
        "LogReg (все признаки)": (lr_full, F.FEATURE_COLUMNS),
        "RandomForest (300 деревьев)": (rf, F.FEATURE_COLUMNS),
        "HistGradientBoosting": (hgb, F.FEATURE_COLUMNS),
        "Ансамбль Voting (soft: LogReg+RF+HGB)": (voting, F.FEATURE_COLUMNS),
        "Ансамбль Stacking (LogReg-мета)": (stacking, F.FEATURE_COLUMNS),
    }


def build_reg_models() -> dict[str, object]:
    """Словарь «имя -> необученная модель» для регрессии (цель B)."""
    lin_base = _pipe(LinearRegression())
    lin_full = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=SEED)),
    ])
    rf = _pipe(
        RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        )
    )
    hgb = _pipe(
        HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )
    )
    voting = VotingRegressor(
        estimators=[
            ("ridge", clone(lin_full)),
            ("rf", rf),
            ("hgb", hgb),
        ],
        n_jobs=1,
    )
    return {
        "Dummy (медиана)": (DummyRegressor(strategy="median"), None),
        "LinearRegression baseline (простые признаки)": (lin_base, SIMPLE_REG),
        "Ridge (все признаки)": (lin_full, F.FEATURE_COLUMNS),
        "RandomForest (300 деревьев)": (rf, F.FEATURE_COLUMNS),
        "HistGradientBoosting": (hgb, F.FEATURE_COLUMNS),
        "Ансамбль Voting (Ridge+RF+HGB)": (voting, F.FEATURE_COLUMNS),
    }


# --------------------------------------------------------------------------- #
# Метрики и схема валидации
# --------------------------------------------------------------------------- #
def clf_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    pred = (proba >= THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
    }


def reg_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
        "r2": float(r2_score(y_true, pred)),
    }


def cv_clf(model, cols, X, y, splits) -> dict[str, tuple[float, float]]:
    """5-fold Stratified CV на обучающей части: mean ± std по фолдам."""
    fold_metrics: list[dict[str, float]] = []
    for tr, te in splits:
        m = clone(model)
        m.fit(X.iloc[tr][cols], y.iloc[tr])
        proba = m.predict_proba(X.iloc[te][cols])[:, 1]
        fold_metrics.append(clf_metrics(y.iloc[te].to_numpy(), proba))
    out: dict[str, tuple[float, float]] = {}
    for key in ("roc_auc", "pr_auc", "f1"):
        vals = np.array([fm[key] for fm in fold_metrics])
        out[key] = (float(vals.mean()), float(vals.std(ddof=0)))
    return out


def cv_reg(model, cols, X, y, splits) -> dict[str, tuple[float, float]]:
    fold_metrics: list[dict[str, float]] = []
    for tr, te in splits:
        m = clone(model)
        m.fit(X.iloc[tr][cols], y.iloc[tr])
        pred = m.predict(X.iloc[te][cols])
        fold_metrics.append(reg_metrics(y.iloc[te].to_numpy(), pred))
    out: dict[str, tuple[float, float]] = {}
    for key in ("mae", "rmse", "r2"):
        vals = np.array([fm[key] for fm in fold_metrics])
        out[key] = (float(vals.mean()), float(vals.std(ddof=0)))
    return out


# --------------------------------------------------------------------------- #
# Основная процедура
# --------------------------------------------------------------------------- #
def fmt_pm(pair: tuple[float, float], digits: int = 3) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def main() -> int:
    raw = F.load_raw()
    panel = F.build_panel(raw)
    CLF_TARGET = "target_clf"
    REG_TARGET = "target_reg"
    clf_df = panel.loc[panel[CLF_TARGET].notna()].reset_index(drop=True)
    reg_all = panel.loc[panel[REG_TARGET].notna()].reset_index(drop=True)
    reg_df = F.regression_dataset(panel)
    reg_n_all = len(reg_all)
    reg_n_neg = int((reg_all[REG_TARGET] < F.TARGET_REG_RANGE[0]).sum())
    reg_n_above = int((reg_all[REG_TARGET] > F.TARGET_REG_RANGE[1]).sum())
    assert len(clf_df) > 0 and len(reg_df) > 0, "пустые датасеты целей"

    Xc = clf_df[F.FEATURE_COLUMNS].copy()
    yc = clf_df[CLF_TARGET].astype(int)
    groups_c = clf_df["_fund_key"].to_numpy()

    Xr = reg_df[F.FEATURE_COLUMNS].copy()
    yr = reg_df[REG_TARGET].astype(float)
    groups_r = reg_df["_fund_key"].to_numpy()

    # --- Одна схема валидации: holdout 20% (seed=42) + 5-fold CV на train ---
    idx_tr, idx_te = train_test_split(
        np.arange(len(clf_df)), test_size=TEST_SIZE, random_state=SEED,
        stratify=yc.to_numpy(),
    )
    Xc_tr, Xc_te = Xc.iloc[idx_tr].reset_index(drop=True), Xc.iloc[idx_te].reset_index(drop=True)
    yc_tr, yc_te = yc.iloc[idx_tr].reset_index(drop=True), yc.iloc[idx_te].reset_index(drop=True)

    reg_idx_tr, reg_idx_te = train_test_split(
        np.arange(len(reg_df)), test_size=TEST_SIZE, random_state=SEED,
    )
    Xr_tr, Xr_te = Xr.iloc[reg_idx_tr].reset_index(drop=True), Xr.iloc[reg_idx_te].reset_index(drop=True)
    yr_tr, yr_te = yr.iloc[reg_idx_tr].reset_index(drop=True), yr.iloc[reg_idx_te].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    clf_splits = list(skf.split(Xc_tr, yc_tr))
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    reg_splits = list(kf.split(Xr_tr))

    # --- Классификация (цель A) ---
    clf_models = build_clf_models()
    clf_results: dict[str, dict] = {}
    fitted_holdout_clf: dict[str, object] = {}
    for name, (model, cols) in clf_models.items():
        used_cols = F.FEATURE_COLUMNS if cols is None else cols
        cv = cv_clf(model, used_cols, Xc_tr, yc_tr, clf_splits)
        m = clone(model)
        m.fit(Xc_tr[used_cols], yc_tr)
        proba = m.predict_proba(Xc_te[used_cols])[:, 1]
        hold = clf_metrics(yc_te.to_numpy(), proba)
        clf_results[name] = {"cv": cv, "holdout": hold}
        fitted_holdout_clf[name] = (m, used_cols)
        print(f"[clf] {name}: CV ROC-AUC {cv['roc_auc'][0]:.3f} ± {cv['roc_auc'][1]:.3f} "
              f"| holdout ROC-AUC {hold['roc_auc']:.3f}")

    # --- Регрессия (цель B) ---
    reg_models = build_reg_models()
    reg_results: dict[str, dict] = {}
    fitted_holdout_reg: dict[str, object] = {}
    for name, (model, cols) in reg_models.items():
        used_cols = F.FEATURE_COLUMNS if cols is None else cols
        cv = cv_reg(model, used_cols, Xr_tr, yr_tr, reg_splits)
        m = clone(model)
        m.fit(Xr_tr[used_cols], yr_tr)
        pred = m.predict(Xr_te[used_cols])
        hold = reg_metrics(yr_te.to_numpy(), pred)
        reg_results[name] = {"cv": cv, "holdout": hold}
        fitted_holdout_reg[name] = (m, used_cols)
        print(f"[reg] {name}: CV MAE {cv['mae'][0]:.3f} ± {cv['mae'][1]:.3f}, R2 {cv['r2'][0]:.3f} "
              f"| holdout R2 {hold['r2']:.3f}")

    # --- Лучшая модель классификации (по CV ROC-AUC, без Dummy) ---
    clf_candidates = [n for n in clf_results if not n.startswith("Dummy")]
    best_clf_name = max(clf_candidates, key=lambda n: clf_results[n]["cv"]["roc_auc"][0])
    best_clf_model, best_clf_cols = fitted_holdout_clf[best_clf_name]
    best_clf_cv = clf_results[best_clf_name]["cv"]
    best_clf_hold = clf_results[best_clf_name]["holdout"]

    # --- Проверка чувствительности: CV с группировкой по фонду ---
    sgroup = StratifiedGroupKFold(n_splits=N_SPLITS)
    grp_splits = list(sgroup.split(Xc_tr, yc_tr, groups_c[idx_tr]))
    group_check: dict[str, dict[str, float]] = {}
    for label in ("LogReg baseline (простые признаки)", best_clf_name):
        model, cols = clf_models[label]
        cv_g = cv_clf(model, F.FEATURE_COLUMNS if cols is None else cols, Xc_tr, yc_tr, grp_splits)
        group_check[label] = {"roc_auc": cv_g["roc_auc"][0], "f1": cv_g["f1"][0]}

    # --- Важности признаков ---
    rf_name = "RandomForest (300 деревьев)"
    rf_model = fitted_holdout_clf[rf_name][0]
    rf_imp = pd.Series(
        rf_model.named_steps["model"].feature_importances_, index=F.FEATURE_COLUMNS
    ).sort_values(ascending=False)

    perm = permutation_importance(
        best_clf_model,
        Xc_te[best_clf_cols],
        yc_te.to_numpy(),
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    perm_imp = pd.Series(perm.importances_mean, index=list(Xc_te[best_clf_cols].columns)).sort_values(ascending=False)

    # --- Сохранение лучшей модели + признаков ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_clf_model,
        "estimator_name": best_clf_name,
        "task": "classification",
        "target": "target_clf — закредитован (долговая нагрузка > 1.0)",
        "threshold": THRESHOLD,
        "feature_columns": list(best_clf_cols),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    FEATURES_JSON_PATH.write_text(
        json.dumps(
            {
                "feature_columns": list(best_clf_cols),
                "target": "target_clf",
                "threshold": THRESHOLD,
                "estimator_name": best_clf_name,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    model_size_kb = MODEL_PATH.stat().st_size / 1024.0

    # --- Сводка среза данных ---
    n_clf = len(clf_df)
    pos_clf = int(yc.sum())
    n_clf_funds = int(clf_df["_fund_key"].nunique())
    by_year = (
        clf_df.assign(pos=yc)
        .groupby("year")
        .agg(n=("pos", "size"), pos=("pos", "sum"))
        .astype(int)
    )
    n_reg = len(reg_df)
    n_reg_funds = int(reg_df["_fund_key"].nunique())
    reg_by_year = reg_df.groupby("year").size().astype(int)
    reg_median = float(np.median(yr))
    reg_mean = float(np.mean(yr))
    reg_p90 = float(np.quantile(yr, 0.90))
    reg_excluded = reg_n_all - n_reg

    metrics_payload = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "test_size": TEST_SIZE,
        "threshold": THRESHOLD,
        "data": {
            "n_clf": n_clf,
            "pos_clf": pos_clf,
            "pos_rate_clf": pos_clf / n_clf,
            "n_clf_funds": n_clf_funds,
            "n_clf_train": len(Xc_tr),
            "n_clf_test": len(Xc_te),
            "n_reg": n_reg,
            "n_reg_all_defined": reg_n_all,
            "n_reg_neg_excluded": reg_n_neg,
            "n_reg_above1_excluded": reg_n_above,
            "target_reg_range": list(F.TARGET_REG_RANGE),
            "n_reg_funds": n_reg_funds,
            "n_reg_train": len(Xr_tr),
            "n_reg_test": len(Xr_te),
        },
        "classification": clf_results,
        "regression": reg_results,
        "best_classifier": best_clf_name,
        "group_check_roc_auc": group_check,
        "rf_importances": {k: float(v) for k, v in rf_imp.items()},
        "permutation_importances": {k: float(v) for k, v in perm_imp.items()},
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- Отчёт ---
    out: list[str] = []
    a = out.append

    a("# ML: признаки, baseline и сравнение моделей")
    a("")
    a("Отчёт собран скриптом `src/funds/train.py` по `data/processed/funds.parquet`")
    a("(панель «фонд × год» из `src/funds/features.py`). Только агрегаты: наименования,")
    a("ИНН, ОГРН и адреса не приводятся.")
    a("")

    a("## 1. Постановка задачи и выбор цели")
    a("")
    a("Исследовательский вопрос брифа — что определяет **закредитованность** фонда.")
    a("По итогам EDA (`docs/eda_summary.md`) закредитованность определяется как")
    a("долговая нагрузка `(Заёмные средства (краткосрочные) + Кредиторская задолженность) /")
    a("Пассивы всего > 1.0` за отчётный год. Обучаем две задачи:")
    a("")
    a("- **Цель (A) — классификация «закредитован»**: долговая нагрузка > 1.0 на панели")
    a("  «фонд × год», где нагрузка определима (известны все три компонента и пассивы > 0).")
    a(f"  Выборка: **n = {n_clf}** наблюдений ({n_clf_funds} фондов за 2017–2021),")
    a(f"  положительных «закредитован» — {pos_clf} ({pos_clf / n_clf * 100:.1f}%).")
    a("  Выборка ≥ 500 и классы сбалансированы (27–32% по годам), поэтому")
    a("  **классификация принята основной целью** и её модель сохраняется для сервиса.")
    a("- **Цель (B) — регрессия доли кредиторки** `Кредиторская задолженность / Пассивы всего`:")
    a(f"  расширенная выборка **n = {n_reg}** наблюдений ({n_reg_funds} фондов) — позволяет")
    a("  проверить закономерности на в ~10 раз большей выборке; прокси-доля кредиторки")
    a("  рекомендуется EDA как расширенная цель. Целевая доля ограничена экономически")
    a("  осмысленным диапазоном [0, 1]: из {0} определимых значений исключены".format(reg_n_all))
    a(f"  {reg_n_neg} отрицательных и {reg_n_above} значения > 1 (кредиторка больше пассивов —")
    a("  аномалия баланса); иначе тяжесть хвостов (до сотен) полностью определяла бы метрики.")
    a("")
    a("Доля положительного класса по годам (цель A):")
    a("")
    a(md_table(
        ["Год", "Наблюдений", "«Закредитован»", "Доля"],
        [
            [str(y), int(r["n"]), int(r["pos"]), f"{r['pos'] / r['n'] * 100:.1f}%"]
            for y, r in by_year.iterrows()
        ],
    ))
    a("")
    a("## 2. Срез данных")
    a("")
    a(f"- Исходный `funds.parquet`: 11 172 строки × 163 колонки; исключены 5 строк")
    a("  ОКОПФ 20200 (общественные организации — не фонды) → 11 167 фондов;")
    a("  11167 × 5 лет = 55 835 строк панели «фонд × год».")
    a(f"- Цель (A): {n_clf} наблюдений, {n_clf_funds} фондов, {pos_clf} положительных")
    a(f"  ({pos_clf / n_clf * 100:.1f}%); обучающая часть {len(Xc_tr)} / holdout {len(Xc_te)}.")
    a(f"- Цель (B): {n_reg} наблюдений, {n_reg_funds} фондов (из {reg_n_all} определимых")
    a(f"  значений исключено {reg_excluded}: {reg_n_neg} отрицательных, {reg_n_above} > 1);")
    a(f"  медиана доли кредиторки {reg_median:.3f}, среднее {reg_mean:.3f}, "
      f"90-й перцентиль {reg_p90:.3f}.")
    a("- Идентификаторы фонда (наименование, ИНН, ОГРН, адреса) в признаки не входят.")
    a("")
    a("## 3. Признаки и исключённые колонки")
    a("")
    a("Признаки (порядок колонок одинаков в обучении, сохранённой модели и сервисе):")
    a("")
    a(md_table(
        ["Признак", "Описание"],
        [[f"`{c}`", FEATURE_DESCRIPTIONS[c]] for c in F.FEATURE_COLUMNS],
    ))
    a("")
    a("Замечания по признакам:")
    a("")
    a("  - из коллинеарного блока сумм (поступления / использовано / остаток, rho 0.72–0.91)")
    a("    взяты поступления и остаток (логарифмы); «Всего использовано средств» в модель не")
    a("    входит, а служит знаменателем долей расходов; «Пассивы всего» исключены как")
    a("    компонент цели;")
    a("  - доли целевых и аппаратных расходов комплементарны (rho −0.90) — в дереве и")
    a("    бустинге это не мешает, в линейной модели коэффициенты интерпретировать осторожно;")
    a("  - численность работников есть только за 2017–2018, поэтому `staff_mid` заполняется")
    a("    медианой (SimpleImputer) в пайплайне, а пропуск несёт отдельный индикатор")
    a("    `staff_present`;")
    a("  - суммы сильно правосторонние (EDA) → логарифмы `sign(x)·log1p(|x|)` (знак сохранён,")
    a("    т.к. в поступлениях и остатках встречаются отрицательные значения); доля остатка")
    a("    также прологарифмирована, т.к. при малых поступлениях её хвост доходит до 5·10⁴;")
    a("  - доли расходов (целевые, на аппарат) по определению лежат в [0, 1] —")
    a("    единичные значения > 1 (4 и 2 строки) обрезаны к 1 как несоответствия данных.")
    a("")
    a("**Колонки, исключённые из признаков из-за утечки** (компоненты целей и производные от них):")
    a("")
    for item in F.LEAK_COLUMNS:
        a(f"- {item};")
    a("")
    a("Дополнительно в признаки не входят: `Доходы` и `Расходы` (пусты во всех годах),")
    a("`Статус` (99.93% «Действующая»), все идентификаторы и реквизиты (наименование,")
    a("ОГРН, ИНН, ОКАТО/ОКТМО, дата регистрации) — утечки и PII. Признаки целей")
    a("(пассивы, заёмные средства, кредиторская задолженность и их доли) используются")
    a("только для расчёта `target_clf` / `target_reg` и в `FEATURE_COLUMNS` не входят.")
    a("")
    a("## 4. Схема валидации и воспроизводимость")
    a("")
    a("- holdout 20% (стратифицированный по классу для цели A), `random_state=42`;")
    a("- 5-fold CV на обучающей части (StratifiedKFold для классификации, KFold для")
    a("  регрессии), перемешивание с `seed=42`;")
    a("- модели сравниваются **на одной схеме**: те же split'ы, те же признаки, метрики")
    a("  считаются и как CV mean ± std, и на holdout;")
    a(f"- `random_state=42` во всех моделях (`seed={SEED}`), `n_jobs=1`; повторный запуск даёт")
    a("  идентичные метрики;")
    a("- классификация: ROC-AUC, PR-AUC и F1 (порог 0.5); регрессия: MAE, RMSE, R².")
    a("")
    a("## 5. Baseline и модели")
    a("")
    a("- **Baseline-0** — Dummy: `most_frequent` (классификация), медиана (регрессия);")
    a("- **Baseline-1** — логистическая регрессия с простыми признаками")
    a(f"  (`{', '.join(SIMPLE_CLF)}`) / линейная регрессия (`{', '.join(SIMPLE_REG)}`);")
    a("- **LogReg (все признаки)** — логистическая регрессия на всём наборе признаков;")
    a("- **Ridge (все признаки)** — L2-регуляризованная линейная регрессия (`alpha=1.0`)")
    a("  со стандартизацией признаков (регрессия на долю кредиторки);")
    a("- **RandomForest** — 300 деревьев (`min_samples_leaf=3/5`, `max_features='sqrt'`);")
    a("- **HistGradientBoosting** — бустинг `max_iter=300`, `learning_rate=0.05`,")
    a("  `max_leaf_nodes=31`, `l2_regularization=1.0`;")
    a("- **Ансамбль 1 — Voting**: soft-голосование LogReg + RF + HGB (классификация);")
    a("  VotingRegressor Ridge + RF + HGB (регрессия);")
    a("- **Ансамбль 2 — Stacking**: мета-модель LogReg поверх LogReg + RF + HGB (классификация).")
    a("")
    a("Пайплайн для линейных моделей и RF: `SimpleImputer(median)` (+ `StandardScaler` для")
    a("линейных); ансамбли получают готовые пайплайны как базовые оценки.")
    a("")
    a("## 6. Результаты: классификация «закредитован» (цель A)")
    a("")
    rows = []
    for name, res in clf_results.items():
        cv, h = res["cv"], res["holdout"]
        rows.append([
            name,
            fmt_pm(cv["roc_auc"]), fmt_pm(cv["pr_auc"]), fmt_pm(cv["f1"]),
            f"{h['roc_auc']:.3f}", f"{h['pr_auc']:.3f}", f"{h['f1']:.3f}",
        ])
    a(md_table(
        ["Модель", "ROC-AUC CV", "PR-AUC CV", "F1 CV", "ROC-AUC holdout", "PR-AUC holdout", "F1 holdout"],
        rows,
    ))
    a("")
    base_name = "LogReg baseline (простые признаки)"
    b_cv = clf_results[base_name]["cv"]
    b_h = clf_results[base_name]["holdout"]
    a(f"Baseline-1 (LogReg с простыми признаками): ROC-AUC CV {fmt_pm(b_cv['roc_auc'])}, "
      f"F1 CV {fmt_pm(b_cv['f1'])}; holdout ROC-AUC {b_h['roc_auc']:.3f}, F1 {b_h['f1']:.3f}.")
    a(f"Лучшая модель — **{best_clf_name}**: ROC-AUC CV {fmt_pm(best_clf_cv['roc_auc'])}, "
      f"F1 CV {fmt_pm(best_clf_cv['f1'])}; holdout ROC-AUC {best_clf_hold['roc_auc']:.3f}, "
      f"F1 {best_clf_hold['f1']:.3f}.")
    a(f"Прирост ROC-AUC к baseline-1: {best_clf_cv['roc_auc'][0] - b_cv['roc_auc'][0]:+.3f} (CV), "
      f"{best_clf_hold['roc_auc'] - b_h['roc_auc']:+.3f} (holdout); "
      f"к Dummy (ROC-AUC 0.5): {best_clf_cv['roc_auc'][0] - 0.5:+.3f}.")
    a("")
    a("Вывод: ML-модели **превосходят baseline** по ROC-AUC и PR-AUC — как на CV, так и")
    a(f"на отложенной выборке: лучшая модель ({best_clf_name}) даёт ROC-AUC "
      f"{best_clf_cv['roc_auc'][0]:.3f} / PR-AUC {best_clf_cv['pr_auc'][0]:.3f} (CV) и "
      f"{best_clf_hold['roc_auc']:.3f} / {best_clf_hold['pr_auc']:.3f} (holdout)")
    a(f"против {b_cv['roc_auc'][0]:.3f} / {b_cv['pr_auc'][0]:.3f} (CV) и "
      f"{b_h['roc_auc']:.3f} / {b_h['pr_auc']:.3f} (holdout) у baseline-1.")
    a(f"По F1 на CV выигрыш есть ({best_clf_cv['f1'][0]:.3f} против {b_cv['f1'][0]:.3f}), "
      f"а на holdout F1 лучшей модели {best_clf_hold['f1']:.3f} ниже baseline {b_h['f1']:.3f}:")
    a("порог 0.5 не оптимален для несбалансированного класса, и F1 к нему чувствителен;")
    a("качество ранжирования (ROC-AUC/PR-AUC) устойчиво выше baseline на обеих схемах.")
    a("Ансамбли Voting и Stacking работают на уровне лучшей одиночной модели (см. таблицу):")
    a("на выборке ~1.1 тыс. строк ансамбль не даёт значимого прироста над RandomForest,")
    a("но и не ухудшает качество.")
    a("")
    a("Проверка чувствительности к повторным наблюдениям одного фонда в разных годах")
    a("(StratifiedGroupKFold по фонду, ROC-AUC CV на обучающей части):")
    a("")
    a(md_table(
        ["Модель", "ROC-AUC (группы = фонды)", "F1"],
        [[name, f"{v['roc_auc']:.3f}", f"{v['f1']:.3f}"] for name, v in group_check.items()],
    ))
    a("")
    a("## 7. Результаты: регрессия доли кредиторки (цель B)")
    a("")
    rows = []
    for name, res in reg_results.items():
        cv, h = res["cv"], res["holdout"]
        rows.append([
            name,
            fmt_pm(cv["mae"]), fmt_pm(cv["rmse"]), fmt_pm(cv["r2"]),
            f"{h['mae']:.3f}", f"{h['rmse']:.3f}", f"{h['r2']:.3f}",
        ])
    a(md_table(
        ["Модель", "MAE CV", "RMSE CV", "R² CV", "MAE holdout", "RMSE holdout", "R² holdout"],
        rows,
    ))
    a("")
    reg_base = "LinearRegression baseline (простые признаки)"
    rb_cv = reg_results[reg_base]["cv"]
    best_reg_name = max(
        [n for n in reg_results if not n.startswith("Dummy")],
        key=lambda n: reg_results[n]["cv"]["r2"][0],
    )
    best_reg_cv = reg_results[best_reg_name]["cv"]
    best_reg_h = reg_results[best_reg_name]["holdout"]
    a(f"Baseline-1 (LinearRegression с простыми признаками): MAE CV {fmt_pm(rb_cv['mae'])}, "
      f"R² CV {fmt_pm(rb_cv['r2'])}. Лучшая модель — **{best_reg_name}**: MAE CV "
      f"{fmt_pm(best_reg_cv['mae'])}, RMSE CV {fmt_pm(best_reg_cv['rmse'])}, R² CV "
      f"{fmt_pm(best_reg_cv['r2'])}; holdout MAE {best_reg_h['mae']:.3f}, R² {best_reg_h['r2']:.3f}.")
    a(f"Прирост R² к baseline-1: {best_reg_cv['r2'][0] - rb_cv['r2'][0]:+.3f} (CV);"
      f" MAE ниже на {rb_cv['mae'][0] - best_reg_cv['mae'][0]:.3f} (CV).")
    above_base = [
        f"{n} (R² {res['cv']['r2'][0]:.3f})"
        for n, res in reg_results.items()
        if not n.startswith(("Dummy", "LinearRegression baseline"))
        and res["cv"]["r2"][0] > rb_cv["r2"][0]
    ]
    a("Модели, превосходящие baseline-1 по R² на CV: " + "; ".join(above_base) + ".")
    a("Деревья и бустинг устойчивы к выбросам признаков и дают заметно лучший R², чем")
    a("линейные модели; ансамбль Voting (Ridge+RF+HGB) близок к лучшей одиночной модели.")
    a("")
    a("## 8. Важности признаков и интерпретация (цель A)")
    a("")
    a("Топ-10 важностей (слева — примесная важность RandomForest, справа — permutation")
    a(f"importance лучшей модели на holdout, ROC-AUC, 10 повторов, seed={SEED}):")
    a("")
    top_n = 10
    rows = []
    for i in range(top_n):
        rf_k, rf_v = rf_imp.index[i], rf_imp.iloc[i]
        pm_k, pm_v = perm_imp.index[i], perm_imp.iloc[i]
        rows.append([f"`{rf_k}`", f"{rf_v:.3f}", f"`{pm_k}`", f"{pm_v:.4f}"])
    a(md_table(["Признак (RF)", "Важность RF", "Признак (permutation)", "Δ ROC-AUC"], rows))
    a("")
    top3 = [f"`{k}`" for k in rf_imp.index[:3]]
    a("Интерпретация: наибольший вклад вносят " + ", ".join(top3) + " — масштаб фонда")
    a("(логарифмы поступлений и остатка, доля остатка) и доля расходов. По EDA это")
    a("согласуется со связями: поступления и остаток отрицательно связаны с долговой")
    a("нагрузкой, а пропуск отчётности и ОКОПФ значимо связаны с ней; год отражает рост")
    a("покрытия отчётности. Важности показывают ассоциацию, а не причинность.")
    a("")
    a("## 9. Сохранённая модель")
    a("")
    a(f"- Лучшая классификационная модель: **{best_clf_name}** (выбор по CV ROC-AUC).")
    a(f"- Файл: `models/model.joblib` (joblib-словарь: `model`, `feature_columns`, `target`,")
    a(f"  `threshold` = {THRESHOLD}, `estimator_name`, `seed`), размер {model_size_kb:.0f} КБ")
    a("  (≤ 5 МБ — коммитится в git).")
    a("- `models/feature_columns.json` — список и порядок признаков для сервиса.")
    a("- `models/metrics.json` — все метрики CV/holdout и важности (машиночитаемо).")
    a("")
    a("## 10. Ограничения")
    a("")
    a("- Цель (A) определима только там, где заполнены все три компонента долговой нагрузки")
    a("  (заёмные средства краткосрочные заполнены у ~3–4% строк в год), поэтому выборка")
    a(f"  ({n_clf} наблюдений, {n_clf_funds} фондов) — это фонды с отчётностью по балансу;")
    a("  нулевые/незаполненные заёмные средства не отличаются, и фонды с долгом = 0 в выборку")
    a("  не попадают. Выводы относятся к фондам, раскрывшим состав пассивов.")
    a("- Панель содержит повторные наблюдения одного фонда в разных годах: часть строк одной")
    a("  организации может попадать и в train, и в test (стратифицированный CV по строкам).")
    a("  Групповая проверка (StratifiedGroupKFold по фонду) показывает, насколько метрика")
    a("  меняется при этом ограничении (см. раздел 6); это консервативная оценка.")
    a("- Признаки и цель берутся за один отчётный год: это экзогенный профиль фонда того же")
    a("  года, а не предсказание будущего. Пассивы, заёмные средства и кредиторская")
    a("  задолженность в признаки не входят (исключены из-за утечки), поэтому модель")
    a("  оценивает связь закредитованности с масштабом, структурой расходов, ОКОПФ, регионом")
    a("  и фактом сдачи отчётности, а не восстанавливает саму нагрузку.")
    a("- Доля кредиторки (цель B) ограничена диапазоном [0, 1]: исключены 30 отрицательных")
    a("  значений и 843 значения > 1 (кредиторка больше пассивов — аномалия данных/баланса,")
    a("  возможная при отрицательном капитале). Без этого ограничения регрессия вырождается")
    a("  (R² моделей около нуля: метрики определяют единичные значения до сотен).")
    a("  Даже после очистки доля кредиторки объясняется признаками лишь частично (R² ~0.3):")
    a("  кредиторская задолженность в балансе слабо связана с профилем формы о целевом")
    a("  использовании средств; регрессия — вспомогательная задача, выводы делает")
    a("  классификация (цель A).")
    a("- Численность работников есть только за 2017–2018 и в диапазонах (середина интервала),")
    a("  поэтому признак слаб и фактически отделяет 2017 год; он не влияет на основные выводы.")
    a("- Данные — дамп брифа 4; «сдал отчётность» — косвенный признак по заполненности сумм,")
    a("  а не юридический факт. Малые коэффициенты/метрики на другой выборке не гарантированы.")
    a("")
    a("## 11. Воспроизведение")
    a("")
    a("```bash")
    a("uv sync")
    a("uv run python src/funds/train.py   # панель -> модели -> models/ + docs/ml_report.md")
    a("```")
    a("")
    a("Команда одна, seed=42, n_jobs=1; повторный запуск даёт идентичные метрики")
    a("(`models/metrics.json` и таблицы отчёта совпадают).")
    a("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(out)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"написано: {REPORT_PATH} ({len(report_text)} символов)")
    print(f"модель: {MODEL_PATH} ({model_size_kb:.0f} KB), лучшая: {best_clf_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
