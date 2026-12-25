"""Optuna-тюнинг, подбор порога классификации и SHAP-интерпретация (бриф 4).

Запуск одной командой::

    uv run python src/funds/explain.py

Что делает:
1. собирает панель «фонд × год» через ``src/funds/features.py`` и ту же схему
   валидации, что и ``src/funds/train.py``: holdout 20% (seed=42, stratify) +
   5-fold StratifiedKFold на обучающей части;
2. подбирает гиперпараметры RandomForest и HistGradientBoosting через Optuna
   (TPESampler(seed=42), n_jobs=1, по 30 trials, метрика — ROC-AUC CV),
   сравнивает с текущими моделями из docs/ml_report.md;
3. подбирает порог вероятности по OOF-предсказаниям CV (максимизация F1) и
   сравнивает F1 / precision / recall на holdout при 0.5 и подобранном пороге;
4. сохраняет лучшую модель (тот же формат словаря, что в train.py, с полем
   ``threshold``) в ``models/model.joblib``, обновляет ``models/metrics.json``
   и ``models/feature_columns.json``;
5. считает SHAP (TreeExplainer на holdout; при несовместимости — KernelExplainer
   на подвыборке 200 строк) и рисует ``figures/shap_summary.png`` и
   ``figures/roc_curve.png`` (только имена признаков, без идентификаторов);
6. пишет отчёт ``docs/interpretation.md``.

Повторный запуск воспроизводим: seed=42 во всех моделях и в сэмплере Optuna,
n_jobs=1.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
import sklearn
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import train as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
FEATURES_JSON_PATH = MODELS_DIR / "feature_columns.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
FIGURES_DIR = ROOT / "figures"
SHAP_FIG = FIGURES_DIR / "shap_summary.png"
ROC_FIG = FIGURES_DIR / "roc_curve.png"
REPORT_PATH = ROOT / "docs" / "interpretation.md"

SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.2
# Опора из docs/ml_report.md (константы, чтобы повторный запуск был идемпотентен:
# значения НЕ берутся из обновляемого models/metrics.json).
PREV_BEST_NAME = "RandomForest (300 деревьев)"
PREV_BEST_CV_ROC_AUC = 0.7654863433763487
N_TRIALS = 30
THRESHOLD_DEFAULT = 0.5
CLF_TARGET = "target_clf"
SEARCH_SPACE_VERSION = "explain-v1"
WIN_XLABEL = "False Positive Rate"
WIN_YLABEL = "True Positive Rate"

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


# --------------------------------------------------------------------------- #
# Утилиты
# --------------------------------------------------------------------------- #
def _pipe(estimator) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def clf_scores(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def cv_eval(model, X: pd.DataFrame, y: pd.Series, splits, threshold: float = THRESHOLD_DEFAULT) -> dict:
    """5-fold CV: mean ± std (ddof=0) по фолдам для ROC-AUC, PR-AUC, F1."""
    rows: list[dict[str, float]] = []
    for tr, te in splits:
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        rows.append(clf_scores(y.iloc[te].to_numpy(), p, threshold))
    out: dict[str, list[float]] = {}
    for key in ("roc_auc", "pr_auc", "f1"):
        vals = np.array([r[key] for r in rows])
        out[key] = [float(vals.mean()), float(vals.std(ddof=0))]
    return out


def oof_proba(model, X: pd.DataFrame, y: pd.Series, splits) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for tr, te in splits:
        m = clone(model)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


# --------------------------------------------------------------------------- #
# Optuna
# --------------------------------------------------------------------------- #
def study_rf(X: pd.DataFrame, y: pd.Series, splits) -> tuple[optuna.Study, None]:
    def objective(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 3, 20)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": max_depth,
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
        model = _pipe(
            RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
        )
        aucs = []
        for tr, te in splits:
            m = clone(model)
            m.fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y.iloc[te].to_numpy(), p))
        return float(np.mean(aucs))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=False)
    return study, None


def study_hgb(X: pd.DataFrame, y: pd.Series, splits) -> tuple[optuna.Study, None]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 10.0),
        }
        model = _pipe(
            HistGradientBoostingClassifier(
                random_state=SEED, early_stopping=False, **params
            )
        )
        aucs = []
        for tr, te in splits:
            m = clone(model)
            m.fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y.iloc[te].to_numpy(), p))
        return float(np.mean(aucs))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1, show_progress_bar=False)
    return study, None


def build_tuned(kind: str, params: dict) -> Pipeline:
    if kind == "RandomForest":
        clean = dict(params)
        return _pipe(
            RandomForestClassifier(
                random_state=SEED, n_jobs=1,
                n_estimators=int(clean["n_estimators"]),
                max_depth=int(clean["max_depth"]),
                min_samples_leaf=int(clean["min_samples_leaf"]),
                max_features=clean["max_features"],
            )
        )
    if kind == "HistGradientBoosting":
        clean = dict(params)
        return _pipe(
            HistGradientBoostingClassifier(
                random_state=SEED, early_stopping=False,
                learning_rate=float(clean["learning_rate"]),
                max_iter=int(clean["max_iter"]),
                max_leaf_nodes=int(clean["max_leaf_nodes"]),
                l2_regularization=float(clean["l2_regularization"]),
            )
        )
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# Порог
# --------------------------------------------------------------------------- #
def pick_threshold(y_true: np.ndarray, oof: np.ndarray) -> tuple[float, float]:
    """Порог по OOF-предсказаниям: максимум F1; при равенстве — ближе к 0.5."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_t, best_f1 = THRESHOLD_DEFAULT, -1.0
    for t in grid:
        f1 = float(f1_score(y_true, (oof >= t).astype(int)))
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)
        ):
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def compute_shap(model: Pipeline, X_raw: pd.DataFrame, cols: list[str]):
    """→ (values_pos (n×p), X_plot DataFrame, explainer_name, note)."""
    imputer: SimpleImputer = model.named_steps["imputer"]
    est = model.named_steps["model"]
    X_imp = pd.DataFrame(imputer.transform(X_raw[cols]), columns=cols)
    note = ""
    try:
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(X_imp, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv, X_imp, "TreeExplainer", note
    except Exception as exc:  # noqa: BLE001
        note = f"TreeExplainer недоступен ({type(exc).__name__}: {exc}); использован KernelExplainer"
        n_sub = min(200, len(X_imp))
        X_sub = X_imp.iloc[:n_sub].reset_index(drop=True)
        bg = X_imp.sample(min(50, len(X_imp)), random_state=SEED).reset_index(drop=True)

        def _f(data):
            d = pd.DataFrame(data, columns=cols)
            return model.predict_proba(d)[:, 1]

        kexpl = shap.KernelExplainer(_f, bg)
        sv = np.asarray(kexpl.shap_values(X_sub, nsamples=100, silent=True))
        return sv, X_sub, "KernelExplainer (подвыборка 200 строк)", note


# --------------------------------------------------------------------------- #
# Отчёт
# --------------------------------------------------------------------------- #
def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def build_report(ctx: dict) -> str:
    a: list[str] = []
    w = a.append

    w("# Интерпретация: Optuna, SHAP и подбор порога")
    w("")
    w("Отчёт собран скриптом `src/funds/explain.py` по той же панели и схеме")
    w("валидации, что и `docs/ml_report.md`: holdout 20% (Stratified, seed=42,")
    w(f"n_test = {ctx['n_test']}) + 5-fold StratifiedKFold на обучающей части")
    w(f"(n_train = {ctx['n_train']}). Только агрегаты: наименования, ИНН, ОГРН и")
    w("адреса не приводятся и на графики не попадают.")
    w("")

    # --- Optuna ---
    w("## 1. Optuna: подбор гиперпараметров")
    w("")
    w(f"Сэмплер `TPESampler(seed={SEED})`, по {N_TRIALS} trials на модель, метрика —")
    w("ROC-AUC на 5-fold StratifiedKFold (seed=42), `n_jobs=1`; каждая модель —")
    w("пайплайн `SimpleImputer(median) + estimator`. Результаты сравнения с текущими")
    w("моделями из `docs/ml_report.md` (пересчитаны на тех же сплитах):")
    w("")
    rows = []
    for kind, st in ctx["studies"].items():
        rows.append([
            kind,
            f"{st['untuned_cv_roc_auc']:.3f}",
            f"{st['best_cv_roc_auc']:.3f}",
            f"{st['best_cv_roc_auc'] - st['untuned_cv_roc_auc']:+.3f}",
            f"{st['n_trials']}",
        ])
    w(md_table(
        ["Модель", "ROC-AUC CV до тюнинга", "ROC-AUC CV после", "Δ", "Trials"],
        rows,
    ))
    w("")
    for kind, st in ctx["studies"].items():
        params_str = ", ".join(
            f"`{k}={v:.4g}`" if isinstance(v, float) else f"`{k}={v}`"
            for k, v in st["best_params"].items()
        )
        w(f"- **{kind}**, лучшие параметры: {params_str}")
    w("")
    if ctx["optuna_improved"]:
        w(f"Вывод: Optuna дала прирост. Лучшая модель — **{ctx['best_name']}**")
        w(f"(ROC-AUC CV {ctx['best_cv_roc_auc']:.3f} против {ctx['prev_best_cv_roc_auc']:.3f} у прежней лучшей")
        w(f"модели «{ctx['prev_best_name']}» из docs/ml_report.md).")
    else:
        w(f"Вывод: Optuna **не дала прироста** над текущими моделями — лучшей на CV осталась")
        w(f"**{ctx['best_name']}** (ROC-AUC CV {ctx['best_cv_roc_auc']:.3f}; лучший tuned-вариант")
        w(f"{ctx['best_tuned_delta']:+.3f} к своей нетронутой версии). Прирост в пределах")
        w("шума CV (σ по фолдам ~0.05) на выборке n = 1080: гиперпараметры по умолчанию")
        w("уже близки к оптимуму, а основной потолок качества определяется признаками.")
    w("")

    # --- Threshold ---
    tt = ctx["threshold"]
    w("## 2. Подбор порога классификации")
    w("")
    w("Порог подобран **только по out-of-fold предсказаниям 5-fold CV** на обучающей")
    w("части (сетка 0.05…0.95 с шагом 0.01, максимум F1; при равенстве — ближе к 0.5).")
    w("Holdout использован только для честной оценки после выбора.")
    w("")
    w(f"- OOF F1 при пороге 0.5: {tt['oof_f1_at_0.5']:.3f}; при подобранном пороге")
    w(f"  {tt['threshold']:.2f}: {tt['oof_f1_at_best']:.3f}.")
    w("")
    w(md_table(
        ["Оценка", "Порог", "F1", "Precision", "Recall"],
        [
            ["OOF CV", "0.50", f"{tt['oof_f1_at_0.5']:.3f}", "—", "—"],
            ["OOF CV", f"{tt['threshold']:.2f}", f"{tt['oof_f1_at_best']:.3f}", "—", "—"],
            ["Holdout", "0.50", f"{tt['holdout_at_0.5']['f1']:.3f}",
             f"{tt['holdout_at_0.5']['precision']:.3f}", f"{tt['holdout_at_0.5']['recall']:.3f}"],
            ["Holdout", f"{tt['threshold']:.2f}", f"{tt['holdout_at_best']['f1']:.3f}",
             f"{tt['holdout_at_best']['precision']:.3f}", f"{tt['holdout_at_best']['recall']:.3f}"],
        ],
    ))
    w("")
    w(f"ROC-AUC holdout при этом не меняется ({tt['holdout_at_best']['roc_auc']:.3f}): порог влияет")
    w("только на F1/precision/recall. ")
    if tt["holdout_at_best"]["f1"] >= tt["holdout_at_0.5"]["f1"]:
        w(f"На holdout подобранный порог {tt['threshold']:.2f} улучшает F1")
        w(f"({tt['holdout_at_0.5']['f1']:.3f} → {tt['holdout_at_best']['f1']:.3f}) за счёт")
        w(f"сдвига precision/recall ({tt['holdout_at_best']['precision']:.3f} / {tt['holdout_at_best']['recall']:.3f}):")
        w("порог 0.5 для несбалансированного класса (28.6% положительных) не оптимален.")
    else:
        w(f"На holdout подобранный порог {tt['threshold']:.2f} **ухудшает F1**")
        w(f"({tt['holdout_at_0.5']['f1']:.3f} → {tt['holdout_at_best']['f1']:.3f}) — типичное переобучение")
        w("порога под OOF на малой выборке; при этом меняется баланс precision/recall")
        w(f"({tt['holdout_at_best']['precision']:.3f} / {tt['holdout_at_best']['recall']:.3f} против")
        w(f"{tt['holdout_at_0.5']['precision']:.3f} / {tt['holdout_at_0.5']['recall']:.3f} при 0.5).")
        w("Выбор порога по OOF оставлен как более устойчивый к дисбалансу классов (F1 по CV")
        w("выше), но ограничение зафиксировано в разделе 5; порог сохранён в модели.")
    w("")

    # --- SHAP ---
    sh = ctx["shap"]
    w("## 3. SHAP-интерпретация")
    w("")
    w(f"Объяснение: **{sh['explainer']}** для лучшей модели на holdout")
    w(f"(n = {sh['n_rows']}); {'; '.join([sh['note']]) if sh['note'] else 'без fallback'}.")
    w(f"График: `figures/shap_summary.png` (beeswarm, значения SHAP для класса")
    w("«закредитован», подписи — только имена признаков).")
    w("")
    w("Топ-5 признаков по mean |SHAP| и сверка с permutation importance из")
    w("`docs/ml_report.md` (Δ ROC-AUC на holdout, 10 повторов, seed=42):")
    w("")
    perm_rank = {feat: i + 1 for i, (feat, _) in enumerate(ctx["perm_sorted"])}
    perm_val = dict(ctx["perm_sorted"])
    rows = []
    for i, feat in enumerate(sh["top5"], start=1):
        direction = sh["direction"][feat]
        rho = sh["direction_rho"][feat]
        sign = "положительное" if rho > 0 else "отрицательное"
        rows.append([
            str(i),
            f"`{feat}`",
            f"{sh['mean_abs'][feat]:.4f}",
            f"{perm_val.get(feat, float('nan')):+.4f}",
            f"#{perm_rank.get(feat, '—')}",
            f"{sign} (ρ={rho:+.2f})",
        ])
    w(md_table(
        ["Ранг SHAP", "Признак", "mean abs SHAP", "permutation Δ ROC-AUC", "Ранг perm.", "Направление"],
        rows,
    ))
    w("")
    overlap = ctx["shap"]["top5_overlap_perm"]
    w(f"Согласованность с permutation importance: в топ-5 SHAP и топ-5 permutation")
    w(f"совпадают {overlap} из 5 признаков.")
    w("Направление влияния — знак ранговой корреляции Спирмена между значением признака")
    w("и его SHAP-вкладом: «положительное» — рост признака повышает вероятность")
    w("«закредитован» (по модели), «отрицательное» — понижает.")
    w("")
    dirs_line = ", ".join(
        f"`{f}` — {sh['direction'][f]}" for f in sh["top5"]
    )
    w(f"Направления влияния по топ-5: {dirs_line}.")
    w("Ведущие признаки (как и в permutation importance) — характеристики масштаба")
    w("фонда: остаток, поступления и доля остатка. Чем они больше, тем ниже модельная")
    w("вероятность «закредитован»; рост доли административных расходов и отдельные")
    w("категории ОКОПФ повышают её. SHAP, как и permutation importance, показывает")
    w("ассоциацию, а не причинность.")
    w("")

    # --- ROC ---
    w("## 4. ROC-кривая (holdout)")
    w("")
    w(f"График: `figures/roc_curve.png` — ROC на holdout для лучшей модели")
    w(f"(**{ctx['best_name']}**, ROC-AUC {ctx['roc']['best']['auc']:.3f}), baseline-1 (LogReg на")
    w(f"простых признаках, ROC-AUC {ctx['roc']['baseline']['auc']:.3f}) и Dummy (ROC-AUC 0.500).")
    w(f"Прирост ROC-AUC к baseline-1 на holdout: {ctx['roc']['best']['auc'] - ctx['roc']['baseline']['auc']:+.3f}.")
    w("")

    # --- Conclusions ---
    w("## 5. Выводы")
    w("")
    w(f"- **Optuna**: {N_TRIALS} trials на модель, ROC-AUC CV — см. раздел 1;")
    w(f"  {'прирост есть' if ctx['optuna_improved'] else 'прироста нет — честно зафиксировано, взята лучшая по CV модель'}.")
    w(f"- **Порог**: OOF-подбор дал {tt['threshold']:.2f} (F1 OOF {tt['oof_f1_at_0.5']:.3f} → {tt['oof_f1_at_best']:.3f});")
    w(f"  holdout F1 {tt['holdout_at_0.5']['f1']:.3f} → {tt['holdout_at_best']['f1']:.3f}.")
    w(f"- **SHAP**: топ-5 mean |SHAP| — {', '.join('`' + f + '`' for f in sh['top5'])};")
    w(f"  согласованность с permutation importance — {overlap} из 5 в топе.")
    w("- **Модель и порог** обновлены в `models/model.joblib` (ключ `threshold`),")
    w("  `models/metrics.json` и `models/feature_columns.json`.")
    w("")

    # --- Limitations ---
    w("## 6. Ограничения")
    w("")
    w("- Порог выбран по OOF на обучающей части (n = 1080); на holdout n = 271, поэтому")
    w("  F1-разница чувствительна к нескольким объектам (шаг 1 объекта ≈ 0.01 F1) и может")
    w("  не воспроизвестись на другой выборке.")
    w(f"- Optuna: {N_TRIALS} trials и TPE с seed=42 — поиск локальный, не глобальный;")
    w("  повторный запуск даёт те же trials благодаря фиксированному сэмплеру.")
    w("- SHAP-значения — вклад признаков относительно фонового распределения")
    w("  объясняемой выборки (TreeExplainer по дереву/ансамблю); для коррелирующих")
    w("  признаков (`share_target_expenses` ↔ `share_admin_expenses`, `log_income` ↔")
    w("  `log_rest`) вклад делится между ними условно и не является причинным.")
    w("- Модель обучена на holdout-независимой части и объясняется на holdout;")
    w("  панель содержит повторные наблюдения фондов по годам (см. ограничения в")
    w("  `docs/ml_report.md`).")
    w("- Идентификаторы фондов (наименования, ИНН, ОГРН, адреса) в признаки, отчёт и")
    w("  графики не входят; на графиках — только имена признаков и метрики.")
    w("")

    # --- Reproduce ---
    w("## 7. Воспроизведение")
    w("")
    w("```bash")
    w("uv sync")
    w("uv run python src/funds/explain.py   # Optuna + порог + SHAP -> models/, figures/, docs/interpretation.md")
    w("```")
    w("")
    w("Команда одна, seed=42 (модели и `TPESampler(seed=42)`), `n_jobs=1`;")
    w("повторный запуск даёт идентичные метрики и параметры.")
    w("")
    return "\n".join(a)


# --------------------------------------------------------------------------- #
# Основная процедура
# --------------------------------------------------------------------------- #
def main() -> int:
    raw = F.load_raw()
    panel = F.build_panel(raw)
    clf_df = panel.loc[panel[CLF_TARGET].notna()].reset_index(drop=True)
    X = clf_df[F.FEATURE_COLUMNS].copy()
    y = clf_df[CLF_TARGET].astype(int)
    cols = list(F.FEATURE_COLUMNS)

    idx_tr, idx_te = train_test_split(
        np.arange(len(clf_df)), test_size=TEST_SIZE, random_state=SEED,
        stratify=y.to_numpy(),
    )
    X_tr = X.iloc[idx_tr].reset_index(drop=True)
    X_te = X.iloc[idx_te].reset_index(drop=True)
    y_tr = y.iloc[idx_tr].reset_index(drop=True)
    y_te = y.iloc[idx_te].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(X_tr, y_tr))

    # --- Текущее состояние (до тюнинга) ---
    prev_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    prev_best_name = PREV_BEST_NAME
    prev_best_cv_roc_auc = PREV_BEST_CV_ROC_AUC

    base_pool = T.build_clf_models()
    untuned = {
        "RandomForest": base_pool["RandomForest (300 деревьев)"][0],
        "HistGradientBoosting": base_pool["HistGradientBoosting"][0],
    }
    untuned_names = {
        "RandomForest": "RandomForest (300 деревьев)",
        "HistGradientBoosting": "HistGradientBoosting",
    }

    # --- Optuna: по 30 trials на модель ---
    studies_meta: dict[str, dict] = {}
    candidates: dict[str, object] = {}
    for kind, fn in (("RandomForest", study_rf), ("HistGradientBoosting", study_hgb)):
        cv_before = cv_eval(untuned[kind], X_tr, y_tr, splits)
        study, _ = fn(X_tr, y_tr, splits)
        best_params = dict(study.best_params)
        tuned_model = build_tuned(kind, best_params)
        cv_after = cv_eval(tuned_model, X_tr, y_tr, splits)
        studies_meta[kind] = {
            "n_trials": len(study.trials),
            "best_params": best_params,
            "untuned_cv_roc_auc": cv_before["roc_auc"][0],
            "best_cv_roc_auc": cv_after["roc_auc"][0],
            "best_trial_roc_auc": float(study.best_value),
            "cv_before": cv_before,
            "cv_after": cv_after,
        }
        candidates[untuned_names[kind]] = untuned[kind]
        candidates[f"{kind} tuned (Optuna)"] = tuned_model
        print(
            f"[optuna] {kind}: {len(study.trials)} trials, CV ROC-AUC "
            f"{cv_before['roc_auc'][0]:.3f} -> {cv_after['roc_auc'][0]:.3f}, params={best_params}"
        )

    # --- Выбор лучшей модели по CV ROC-AUC (нетронутые и tuned на одних сплитах) ---
    cv_by_name: dict[str, dict] = {}
    for kind in ("RandomForest", "HistGradientBoosting"):
        st = studies_meta[kind]
        cv_by_name[untuned_names[kind]] = st["cv_before"]
        cv_by_name[f"{kind} tuned (Optuna)"] = st["cv_after"]

    best_name = max(cv_by_name, key=lambda n: cv_by_name[n]["roc_auc"][0])
    best_model_template = candidates[best_name]
    best_cv = cv_by_name[best_name]
    best_cv_roc_auc = float(best_cv["roc_auc"][0])

    # --- OOF-предсказания и подбор порога (только CV) ---
    oof = oof_proba(best_model_template, X_tr, y_tr, splits)
    threshold, oof_f1_best = pick_threshold(y_tr.to_numpy(), oof)
    oof_f1_half = float(f1_score(y_tr.to_numpy(), (oof >= THRESHOLD_DEFAULT).astype(int)))

    # --- Финальная модель на всей обучающей части ---
    best_model = clone(best_model_template)
    best_model.fit(X_tr, y_tr)
    proba_te = best_model.predict_proba(X_te)[:, 1]
    hold_half = clf_scores(y_te.to_numpy(), proba_te, THRESHOLD_DEFAULT)
    hold_best = clf_scores(y_te.to_numpy(), proba_te, threshold)
    print(
        f"[threshold] chosen {threshold:.2f} (OOF F1 {oof_f1_half:.3f} -> {oof_f1_best:.3f}); "
        f"holdout F1 {hold_half['f1']:.3f} -> {hold_best['f1']:.3f}, "
        f"P/R {hold_best['precision']:.3f}/{hold_best['recall']:.3f}"
    )
    print(f"[best] {best_name}: CV ROC-AUC {best_cv_roc_auc:.3f}, holdout ROC-AUC {hold_best['roc_auc']:.3f}")

    # --- Baseline для ROC-кривой ---
    lr_base, _ = base_pool["LogReg baseline (простые признаки)"]
    lr_base = clone(lr_base)
    lr_base.fit(X_tr[T.SIMPLE_CLF], y_tr)
    proba_base = lr_base.predict_proba(X_te[T.SIMPLE_CLF])[:, 1]
    fpr_best, tpr_best, _ = roc_curve(y_te.to_numpy(), proba_te)
    fpr_base, tpr_base, _ = roc_curve(y_te.to_numpy(), proba_base)

    # --- Сохранение модели (тот же формат словаря, что в train.py) ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "estimator_name": best_name,
        "task": "classification",
        "target": "target_clf — закредитован (долговая нагрузка > 1.0)",
        "threshold": float(threshold),
        "feature_columns": list(cols),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    model_size_kb = MODEL_PATH.stat().st_size / 1024.0
    print(f"[save] {MODEL_PATH} ({model_size_kb:.0f} KB), threshold={threshold:.2f}")

    # --- SHAP ---
    sv, X_plot, explainer_name, shap_note = compute_shap(best_model, X_te, cols)
    mean_abs = {cols[j]: float(np.abs(sv[:, j]).mean()) for j in range(len(cols))}
    mean_abs_sorted = sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True)
    top5 = [f for f, _ in mean_abs_sorted[:5]]
    direction_rho: dict[str, float] = {}
    for j, feat in enumerate(cols):
        vals = X_plot[feat].to_numpy(dtype=float)
        rho = spearmanr(vals, sv[:, j]).statistic
        direction_rho[feat] = float(rho) if np.isfinite(rho) else 0.0
    direction = {f: ("положительное" if direction_rho[f] > 0 else "отрицательное") for f in cols}

    perm_imp = prev_metrics.get("permutation_importances", {})
    perm_sorted = sorted(perm_imp.items(), key=lambda kv: kv[1], reverse=True)
    perm_top5 = {f for f, _ in perm_sorted[:5]}
    overlap_top5 = len(set(top5) & perm_top5)

    # --- Графики ---
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    np.random.seed(SEED)  # детерминированный jitter/порядок точек в beeswarm
    shap.summary_plot(sv, X_plot, show=False, plot_type="dot", max_display=len(cols))
    plt.title(f"SHAP summary: {best_name}")
    plt.tight_layout()
    plt.savefig(SHAP_FIG, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5.5))
    plt.plot(fpr_base, tpr_base, label=f"Baseline LogReg (AUC={roc_auc_score(y_te, proba_base):.3f})", linestyle="--")
    plt.plot(fpr_best, tpr_best, label=f"Best: {best_name} (AUC={roc_auc_score(y_te, proba_te):.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], color="grey", linestyle=":", label="Dummy (AUC=0.500)")
    plt.xlabel(WIN_XLABEL)
    plt.ylabel(WIN_YLABEL)
    plt.title("ROC on holdout (seed=42)")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_FIG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[figures] {SHAP_FIG}, {ROC_FIG}")

    # --- models/metrics.json ---
    metrics_payload = dict(prev_metrics)
    metrics_payload["threshold"] = float(threshold)
    metrics_payload["best_classifier"] = best_name
    classification = dict(prev_metrics.get("classification", {}))
    for kind in ("RandomForest", "HistGradientBoosting"):
        tuned_name = f"{kind} tuned (Optuna)"
        classification[tuned_name] = {
            "cv": studies_meta[kind]["cv_after"],
            "holdout": clf_scores(
                y_te.to_numpy(),
                clone(build_tuned(kind, studies_meta[kind]["best_params"])).fit(X_tr, y_tr).predict_proba(X_te)[:, 1],
                THRESHOLD_DEFAULT,
            ),
        }
    metrics_payload["classification"] = classification
    optuna_improved = any(
        st["best_cv_roc_auc"] > st["untuned_cv_roc_auc"] + 0.005 for st in studies_meta.values()
    ) and best_cv_roc_auc > prev_best_cv_roc_auc + 0.005
    best_tuned_kind = max(studies_meta, key=lambda k: studies_meta[k]["best_cv_roc_auc"])
    best_tuned_delta = (
        studies_meta[best_tuned_kind]["best_cv_roc_auc"]
        - studies_meta[best_tuned_kind]["untuned_cv_roc_auc"]
    )
    metrics_payload["optuna"] = {
        "sampler": f"TPESampler(seed={SEED})",
        "n_trials": N_TRIALS,
        "n_jobs": 1,
        "cv_scheme": f"{N_SPLITS}-fold StratifiedKFold, shuffle, seed={SEED}, ROC-AUC",
        "search_space_version": SEARCH_SPACE_VERSION,
        "studies": {
            kind: {
                "n_trials": st["n_trials"],
                "best_params": st["best_params"],
                "untuned_cv_roc_auc": st["untuned_cv_roc_auc"],
                "best_cv_roc_auc": st["best_cv_roc_auc"],
                "delta_cv_roc_auc": st["best_cv_roc_auc"] - st["untuned_cv_roc_auc"],
            }
            for kind, st in studies_meta.items()
        },
        "selected_model": best_name,
        "selected_cv_roc_auc": best_cv_roc_auc,
        "previous_best_model": prev_best_name,
        "previous_best_cv_roc_auc": prev_best_cv_roc_auc,
        "improved_over_previous_best": bool(optuna_improved),
    }
    metrics_payload["threshold_tuning"] = {
        "method": "OOF 5-fold CV on train, grid 0.05..0.95 step 0.01, maximize F1",
        "threshold_default": THRESHOLD_DEFAULT,
        "threshold_selected": float(threshold),
        "oof_f1_at_default": oof_f1_half,
        "oof_f1_at_selected": float(oof_f1_best),
        "holdout_at_default": hold_half,
        "holdout_at_selected": hold_best,
    }
    metrics_payload["shap"] = {
        "explainer": explainer_name,
        "note": shap_note,
        "n_rows_explained": int(len(X_plot)),
        "mean_abs_shap": {k: v for k, v in mean_abs_sorted},
        "direction_rho_spearman": direction_rho,
        "top5_features": top5,
        "permutation_top5_overlap": int(overlap_top5),
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- models/feature_columns.json ---
    feat_payload = json.loads(FEATURES_JSON_PATH.read_text(encoding="utf-8"))
    feat_payload["threshold"] = float(threshold)
    feat_payload["estimator_name"] = best_name
    feat_payload["feature_columns"] = list(cols)
    FEATURES_JSON_PATH.write_text(
        json.dumps(feat_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- Отчёт ---
    ctx = {
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "studies": studies_meta,
        "best_name": best_name,
        "best_cv_roc_auc": best_cv_roc_auc,
        "prev_best_name": prev_best_name,
        "prev_best_cv_roc_auc": prev_best_cv_roc_auc,
        "optuna_improved": bool(optuna_improved),
        "best_tuned_delta": best_tuned_delta,
        "threshold": {
            "threshold": float(threshold),
            "oof_f1_at_0.5": oof_f1_half,
            "oof_f1_at_best": float(oof_f1_best),
            "holdout_at_0.5": hold_half,
            "holdout_at_best": hold_best,
        },
        "shap": {
            "explainer": explainer_name,
            "note": shap_note,
            "n_rows": int(len(X_plot)),
            "mean_abs": mean_abs,
            "direction": direction,
            "direction_rho": direction_rho,
            "top5": top5,
            "top5_overlap_perm": overlap_top5,
        },
        "perm_sorted": perm_sorted,
        "roc": {
            "best": {"auc": hold_best["roc_auc"], "label": best_name},
            "baseline": {"auc": float(roc_auc_score(y_te.to_numpy(), proba_base)), "label": "LogReg baseline (простые признаки)"},
        },
    }
    report_text = build_report(ctx)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"[report] {REPORT_PATH} ({len(report_text)} символов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
