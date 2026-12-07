"""Phase 1b - held-out evaluation, SHAP, permutation importance, threshold
sweep, FP/FN case studies and primary-model selection.

Run with:  python ml/evaluate.py   (after ml/train.py)

Writes ml/artifacts/evaluation_report.json, primary_model.joblib and
shap_explainer.joblib.  Every number the web app shows comes from here.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# Reuse train.py's own loader and constants so the training split is rebuilt
# exactly (same steps, same seed) instead of being duplicated or persisted.
from train import DROP_COLUMNS, RANDOM_STATE, TARGET, load_dataset

warnings.filterwarnings("ignore")

ML_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = ML_DIR / "artifacts"
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90
DEFAULT_THRESHOLD = 0.50

MODEL_FILES = {
    "Logistic Regression": "logistic_baseline.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}

KEY_ATTRIBUTES = [
    "Age",
    "Department",
    "JobRole",
    "MonthlyIncome",
    "JobSatisfaction",
    "OverTime",
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "WorkLifeBalance",
    "EnvironmentSatisfaction",
    "MaritalStatus",
    "DistanceFromHome",
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def original_feature_for(name: str, numeric_features: list[str], categorical_features: list[str]) -> str:
    """Map a ColumnTransformer output column back to its source feature."""
    if name.startswith("num__"):
        return name[len("num__"):]
    if name.startswith("cat__"):
        rest = name[len("cat__"):]
        for col in sorted(categorical_features, key=len, reverse=True):
            if rest == col or rest.startswith(col + "_"):
                return col
        return rest
    return name


def normalise_shap(raw) -> np.ndarray:
    """TreeExplainer returns different shapes across shap/xgboost versions."""
    if isinstance(raw, list):
        raw = raw[1] if len(raw) > 1 else raw[0]
    if hasattr(raw, "values"):
        raw = raw.values
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:  # (rows, features, outputs)
        arr = arr[:, :, -1]
    return arr


def build_explainer(primary) -> tuple[object, str]:
    """Prefer a TreeExplainer; fall back to a model-agnostic explainer."""
    model = primary.named_steps["model"]
    try:
        return shap.TreeExplainer(model), "TreeExplainer(model)"
    except Exception as exc:  # noqa: BLE001
        print(f"[shap] TreeExplainer(model) failed: {exc}")
    try:
        return shap.TreeExplainer(model.get_booster()), "TreeExplainer(model.get_booster())"
    except Exception as exc:  # noqa: BLE001
        print(f"[shap] TreeExplainer(booster) failed: {exc}")
    masker = shap.maskers.Independent(np.zeros((1, 1)), max_samples=1)
    return shap.Explainer(model.predict_proba, masker), "Explainer(predict_proba) fallback"


def probs(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def binary_metrics(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_attrition": int(tp + fp),
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def brier_skill_score(brier: float, reference: float) -> float:
    """1 - Brier/reference: <=0 means no better than the reference forecast."""
    if reference <= 0:
        return 0.0
    return round(1.0 - brier / reference, 4)


def calibration_points(y_true, probabilities, n_bins: int = 10) -> list[dict]:
    """Binned reliability points: mean predicted vs observed rate, with a
    Wilson interval.

    ``calibration_curve`` supplies the curve; bins are quantile-based so every
    bin holds rows even though only 47 of the 294 test rows are positives.
    The interval is what makes a borderline score honest: a bin holding 25 rows
    observed at 0.40 has a 95% interval around 0.23-0.59, i.e. "about a third,
    give or take" rather than "exactly 40%".
    """
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return []

    prob_true, prob_pred = calibration_curve(
        truth, scores, n_bins=len(edges) - 1, strategy="quantile"
    )
    counts, _ = np.histogram(scores, bins=edges)
    populated = [index for index, count in enumerate(counts) if count > 0]
    size = min(len(prob_true), len(prob_pred), len(populated))
    bucket = np.clip(np.searchsorted(edges, scores, side="left") - 1, 0, len(counts) - 1)

    points: list[dict] = []
    for position, bin_index in enumerate(populated[:size]):
        mask = bucket == bin_index
        n = int(mask.sum())
        k = int(truth[mask].sum())
        lower, upper = wilson_interval(k, n)
        points.append(
            {
                "mean_predicted": round(float(prob_pred[position]), 4),
                "actual_rate": round(float(prob_true[position]), 4),
                "count": n,
                "actual_lower": round(lower, 4),
                "actual_upper": round(upper, 4),
            }
        )
    return points


def build_calibrator(estimator, method: str, cv) -> CalibratedClassifierCV:
    """Post-hoc sigmoid / isotonic calibration with out-of-fold predictions.

    ``CalibratedClassifierCV`` refits the base pipeline inside each fold and
    fits the mapping on predictions it made for rows it did not train on.  That
    keeps the calibration honest: no row's own label is used to calibrate its
    own score, and the final test split is never touched.
    """
    return CalibratedClassifierCV(estimator, method=method, cv=cv)


def training_split() -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild the exact training rows train.py used (same steps, same seed)."""
    df, _ = load_dataset()
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = df.dropna(subset=[TARGET])
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype) in {"str", "string"}:
            df[col] = df[col].astype(object)
    y = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET])
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, y_train


def local_drivers(
    row_shap: np.ndarray,
    transformed_names: list[str],
    original_map: list[str],
    row: pd.Series,
    top_k: int = 6,
) -> list[dict]:
    """Aggregate transformed-column SHAP values into human-readable drivers."""
    aggregated: dict[str, float] = {}
    for value, original in zip(row_shap, original_map):
        aggregated[original] = aggregated.get(original, 0.0) + float(value)

    ranked = sorted(aggregated.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    drivers = []
    for feature, contribution in ranked:
        value = row[feature]
        value_str = f"{value:g}" if isinstance(value, (int, float, np.integer, np.floating)) else str(value)
        direction = "increases" if contribution > 0 else "reduces"
        drivers.append(
            {
                "feature": feature,
                "value": value_str,
                "shap_value": round(float(contribution), 4),
                "direction": direction,
                "explanation": f"{feature} = {value_str} {direction} the predicted attrition risk.",
            }
        )
    return drivers


def case_record(
    df_test: pd.DataFrame,
    row_index: int,
    probability: float,
    drivers: list[dict],
    kind: str,
) -> dict:
    row = df_test.loc[row_index]
    attributes = {
        key: (float(row[key]) if isinstance(row[key], (int, float, np.integer, np.floating)) else str(row[key]))
        for key in KEY_ATTRIBUTES
        if key in df_test.columns
    }
    if kind == "false_positive":
        reason = (
            "Model predicted attrition, but the employee stayed. The highest-signal drivers "
            "were: " + "; ".join(f"{d['feature']}={d['value']}" for d in drivers[:3]) + "."
        )
        cost = (
            "Unnecessary manager check-ins, pulse-survey fatigue and a stay-interview cycle spent "
            "on an employee who was not leaving - roughly 3-5 hours of management time, plus the "
            "relationship cost of being treated as a flight risk."
        )
    else:
        reason = (
            "Model predicted the employee would stay, but they left. Attrition-reducing signals in "
            "the row masked risk - the top opposing drivers were: "
            + "; ".join(f"{d['feature']}={d['value']}" for d in drivers[:3])
            + "."
        )
        cost = (
            "Unexpected turnover: lost institutional knowledge, an unplanned backfill (often 50-200% "
            "of annual salary once recruiting and ramp-up are counted) and workload spikes for the "
            "remaining team - and no retention conversation was ever opened."
        )
    return {
        "kind": kind,
        "label": "False Positive" if kind == "false_positive" else "False Negative",
        "employee_index": int(row_index),
        "actual_attrition": "Yes" if kind == "false_negative" else "No",
        "predicted_attrition": "Yes" if kind == "false_positive" else "No",
        "attrition_probability": round(float(probability), 4),
        "key_attributes": attributes,
        "top_drivers": drivers,
        "reason": reason,
        "business_cost": cost,
    }


def main() -> int:
    metadata_path = ARTIFACT_DIR / "feature_metadata.json"
    required = [
        metadata_path,
        ARTIFACT_DIR / "test_split.joblib",
        ARTIFACT_DIR / "cv_results.json",
        *[ARTIFACT_DIR / name for name in MODEL_FILES.values()],
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise SystemExit(f"Missing artefacts {missing}. Run `python ml/train.py` first.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    audit = json.loads((ARTIFACT_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    cv_results = json.loads((ARTIFACT_DIR / "cv_results.json").read_text(encoding="utf-8"))
    split = joblib.load(ARTIFACT_DIR / "test_split.joblib")
    X_test, y_test = split["X_test"], split["y_test"]

    numeric_features = metadata["numeric_features"]
    categorical_features = metadata["categorical_features"]

    models = {
        name: joblib.load(ARTIFACT_DIR / filename) for name, filename in MODEL_FILES.items()
    }

    # ------------------------------------------------------------------
    # Held-out metrics for all four models
    # ------------------------------------------------------------------
    probabilities: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}
    for name, model in models.items():
        probability = probs(model, X_test)
        probabilities[name] = probability
        metrics = binary_metrics(y_test, probability, DEFAULT_THRESHOLD)
        metrics["roc_auc"] = round(float(roc_auc_score(y_test, probability)), 4)
        metrics["cv"] = {
            key: cv_results[name][key]
            for key in ("roc_auc_mean", "roc_auc_std", "f1_mean", "precision_mean", "recall_mean", "folds")
        }
        metrics["best_params"] = cv_results[name]["best_params"]
        metrics["model_file"] = MODEL_FILES[name]
        results[name] = metrics

    print("\n================ HELD-OUT TEST METRICS (threshold 0.50) ================")
    header = f"{'model':<22}{'prec':>7}{'rec':>7}{'f1':>7}{'auc':>7}{'cv-auc':>9}"
    print(header)
    for name, m in results.items():
        print(
            f"{name:<22}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1_score']:>7.3f}"
            f"{m['roc_auc']:>7.3f}{m['cv']['roc_auc_mean']:>9.3f}"
        )
    print("=======================================================================\n")

    # ------------------------------------------------------------------
    # Primary model: best of XGBoost vs Random Forest (ROC-AUC, then F1)
    # ------------------------------------------------------------------
    candidates = ["XGBoost", "Random Forest"]
    primary_name = max(
        candidates,
        key=lambda n: (results[n]["roc_auc"], results[n]["f1_score"]),
    )
    primary = models[primary_name]
    primary_probabilities = probabilities[primary_name]

    selection = {
        "primary_model": primary_name,
        "compared_on": "held-out test ROC-AUC, tie-broken by F1-Score",
        "candidates": {
            name: {
                "roc_auc": results[name]["roc_auc"],
                "f1_score": results[name]["f1_score"],
                "precision": results[name]["precision"],
                "recall": results[name]["recall"],
            }
            for name in candidates
        },
        "reason": (
            f"{primary_name} scored the strongest held-out ROC-AUC "
            f"({results[primary_name]['roc_auc']:.4f}) and F1 "
            f"({results[primary_name]['f1_score']:.4f}) among the ensemble candidates, so it "
            "powers live predictions and explanations. All four models are kept so the app can "
            "show the full comparison."
        ),
    }

    # ------------------------------------------------------------------
    # SHAP (global + per-feature mapping reused by the API)
    # ------------------------------------------------------------------
    preprocess = primary.named_steps["preprocess"]
    transformed_names = [str(n) for n in preprocess.get_feature_names_out()]
    original_map = [
        original_feature_for(n, numeric_features, categorical_features) for n in transformed_names
    ]

    explainer, explainer_kind = build_explainer(primary)
    transformed_test = preprocess.transform(X_test)
    shap_row_values = normalise_shap(explainer.shap_values(transformed_test))
    if shap_row_values.shape[0] != transformed_test.shape[0]:
        shap_row_values = shap_row_values.T
    mean_abs = np.abs(shap_row_values).mean(axis=0)

    aggregated: dict[str, float] = {}
    for value, original in zip(mean_abs, original_map):
        aggregated[original] = aggregated.get(original, 0.0) + float(value)

    global_shap = [
        {"feature": feature, "mean_abs_shap": round(value, 5), "rank": rank + 1}
        for rank, (feature, value) in enumerate(
            sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
        )
    ]
    print(f"[shap] explainer = {explainer_kind}")
    print("[shap] top global drivers:",
          ", ".join(f"{d['feature']} ({d['mean_abs_shap']:.4f})" for d in global_shap[:8]))

    # ------------------------------------------------------------------
    # Permutation importance on the test set (roc_auc)
    # ------------------------------------------------------------------
    permutation = permutation_importance(
        primary,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=metadata.get("random_state", 42),
        n_jobs=-1,
    )
    feature_columns = list(X_test.columns)
    permutation_rows = [
        {
            "feature": feature_columns[i],
            "importance_mean": round(float(permutation.importances_mean[i]), 5),
            "importance_std": round(float(permutation.importances_std[i]), 5),
        }
        for i in np.argsort(permutation.importances_mean)[::-1]
    ]
    for rank, row in enumerate(permutation_rows, start=1):
        row["rank"] = rank
    print("[permutation] top drivers:",
          ", ".join(f"{r['feature']} ({r['importance_mean']:.4f})" for r in permutation_rows[:8]))

    # ------------------------------------------------------------------
    # Threshold sweep 0.10 -> 0.90
    # ------------------------------------------------------------------
    threshold_sweep = []
    for threshold in THRESHOLDS:
        point = binary_metrics(y_test, primary_probabilities, threshold)
        cm = point["confusion_matrix"]
        threshold_sweep.append(
            {
                "threshold": point["threshold"],
                "precision": point["precision"],
                "recall": point["recall"],
                "f1": point["f1_score"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
            }
        )

    best_f1 = max(threshold_sweep, key=lambda p: p["f1"])
    print(f"[threshold] best F1 {best_f1['f1']:.4f} at threshold {best_f1['threshold']:.2f}")

    # ------------------------------------------------------------------
    # FP / FN case studies
    # ------------------------------------------------------------------
    pred_at_default = (primary_probabilities >= DEFAULT_THRESHOLD).astype(int)
    df_test = X_test.copy()
    df_test["_y"] = np.asarray(y_test)
    df_test["_p"] = primary_probabilities

    fp_candidates = df_test[(df_test["_y"] == 0) & (pred_at_default == 1)]
    fn_candidates = df_test[(df_test["_y"] == 1) & (pred_at_default == 0)]

    def pick(frame: pd.DataFrame, ascending: bool) -> int | None:
        if frame.empty:
            return None
        ordered = frame.sort_values("_p", ascending=ascending)
        return int(ordered.index[0])

    fp_index = pick(fp_candidates, ascending=False)  # most confident wrong "will leave"
    fn_index = pick(fn_candidates, ascending=True)  # most confident wrong "will stay"

    row_position = {index: pos for pos, index in enumerate(X_test.index)}

    def drivers_for(index: int) -> list[dict]:
        row_shap = shap_row_values[row_position[index]]
        return local_drivers(row_shap, transformed_names, original_map, X_test.loc[index])

    error_analysis: dict[str, dict | None] = {"false_positive": None, "false_negative": None}
    if fp_index is not None:
        error_analysis["false_positive"] = case_record(
            df_test, fp_index, float(df_test.loc[fp_index, "_p"]), drivers_for(fp_index), "false_positive"
        )
        print(f"[cases] FP index={fp_index} p={df_test.loc[fp_index, '_p']:.4f}")
    if fn_index is not None:
        error_analysis["false_negative"] = case_record(
            df_test, fn_index, float(df_test.loc[fn_index, "_p"]), drivers_for(fn_index), "false_negative"
        )
        print(f"[cases] FN index={fn_index} p={df_test.loc[fn_index, '_p']:.4f}")

    # ------------------------------------------------------------------
    # Probability calibration: Brier score + binned reliability curve
    # ------------------------------------------------------------------
    # The calibrator is fitted on training rows only.  A stratified 20% slice
    # of those rows picks the smoothing, then the chosen calibrator is refitted
    # on all training rows.  The held-out test split is only ever scored.
    X_train, y_train = training_split()
    if len(X_train) != metadata["train_rows"]:
        raise SystemExit(
            f"Rebuilt training split has {len(X_train)} rows, artefacts expect "
            f"{metadata['train_rows']}. Re-run `python ml/train.py`."
        )

    y_test_array = np.asarray(y_test, dtype=int)
    base_rate = float(y_test_array.mean())
    base_rate_brier = float(
        brier_score_loss(y_test_array, np.full(len(y_test_array), base_rate))
    )

    model_calibration: dict[str, dict] = {}
    for name, probability in probabilities.items():
        brier = float(brier_score_loss(y_test_array, probability))
        model_calibration[name] = {
            "brier_score": round(brier, 5),
            "brier_skill_score": brier_skill_score(brier, base_rate_brier),
            "roc_auc": round(float(roc_auc_score(y_test_array, probability)), 4),
            "mean_predicted": round(float(np.mean(probability)), 4),
        }

    raw_brier = float(brier_score_loss(y_test_array, primary_probabilities))
    seed = int(metadata.get("random_state", 42))
    fold_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    X_cal_fit, X_cal_valid, y_cal_fit, y_cal_valid = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed
    )

    candidates: list[dict] = []
    fitted: dict[str, tuple[object, np.ndarray]] = {}
    for method in ("sigmoid", "isotonic"):
        trial = build_calibrator(primary, method, fold_cv).fit(X_cal_fit, y_cal_fit)
        validation_probability = trial.predict_proba(X_cal_valid)[:, 1]
        final = build_calibrator(primary, method, fold_cv).fit(X_train, y_train)
        test_probability = final.predict_proba(X_test)[:, 1]
        fitted[method] = (final, test_probability)
        candidates.append(
            {
                "method": method,
                "validation_brier": round(
                    float(brier_score_loss(y_cal_valid, validation_probability)), 5
                ),
                "validation_roc_auc": round(
                    float(roc_auc_score(y_cal_valid, validation_probability)), 4
                ),
                "test_brier_score": round(
                    float(brier_score_loss(y_test_array, test_probability)), 5
                ),
                "test_roc_auc": round(
                    float(roc_auc_score(y_test_array, test_probability)), 4
                ),
            }
        )

    # Selection uses the inner validation split, never the test split.
    chosen_candidate = min(candidates, key=lambda row: (row["validation_brier"], row["method"]))
    chosen_method = str(chosen_candidate["method"])
    chosen_model, chosen_test_probability = fitted[chosen_method]

    # Out-of-fold probabilities on the training rows: honest for those rows.
    oof_raw = cross_val_predict(
        primary, X_train, y_train, cv=fold_cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    oof_calibrated = cross_val_predict(
        chosen_model, X_train, y_train, cv=fold_cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    raw_oof_brier = float(brier_score_loss(y_train, oof_raw))
    calibrated_oof_brier = float(brier_score_loss(y_train, oof_calibrated))

    chosen_brier = float(brier_score_loss(y_test_array, chosen_test_probability))
    calibration = {
        "primary_model": primary_name,
        "test_rows": int(len(y_test_array)),
        "test_positives": int(y_test_array.sum()),
        "base_rate": round(base_rate, 4),
        "base_rate_brier": round(base_rate_brier, 5),
        "selection": (
            "The post-hoc calibrator is fitted on training rows only. Its smoothing is chosen "
            "by Brier score on a stratified 20% slice of the training split, then refitted on "
            "all training rows; the held-out test split is only ever scored."
        ),
        "selection_rows": int(len(X_cal_valid)),
        "models": model_calibration,
        "raw": {
            "brier_score": round(raw_brier, 5),
            "brier_skill_score": brier_skill_score(raw_brier, base_rate_brier),
            "roc_auc": round(
                float(roc_auc_score(y_test_array, primary_probabilities)), 4
            ),
            "mean_predicted": round(float(np.mean(primary_probabilities)), 4),
            "oof_brier_score": round(raw_oof_brier, 5),
            "curve": calibration_points(y_test_array, primary_probabilities),
        },
        "calibrated": {
            "method": chosen_method,
            "brier_score": round(chosen_brier, 5),
            "brier_skill_score": brier_skill_score(chosen_brier, base_rate_brier),
            "roc_auc": round(
                float(roc_auc_score(y_test_array, chosen_test_probability)), 4
            ),
            "mean_predicted": round(float(np.mean(chosen_test_probability)), 4),
            "oof_brier_score": round(calibrated_oof_brier, 5),
            "curve": calibration_points(y_test_array, chosen_test_probability),
        },
        "candidates": candidates,
        "note": (
            "A Brier score is the mean squared error of the probability itself: predicting "
            f"the base rate ({base_rate:.1%}) for every employee already scores "
            f"{base_rate_brier:.4f}, so a useful score must beat that. Bins are quantile-based "
            "so each holds enough rows, and the 95% Wilson intervals show how wide the "
            "uncertainty is around borderline scores: a 0.30 bin observed at 0.20 is not "
            "distinguishable from 0.45."
        ),
    }

    print("\n============ CALIBRATION (held-out test set) ============")
    print(f"blind forecast Brier : {base_rate_brier:.4f} (base rate {base_rate:.3f})")
    for name, row in model_calibration.items():
        print(
            f"{name:<22} Brier {row['brier_score']:.4f}  "
            f"skill {row['brier_skill_score']:+.3f}  AUC {row['roc_auc']:.4f}"
        )
    print(
        f"calibrator           : {chosen_method} "
        f"(validation Brier {chosen_candidate['validation_brier']:.4f})"
    )
    print(
        f"primary raw ->        Brier {raw_brier:.4f} -> {chosen_brier:.4f} | "
        f"AUC {calibration['raw']['roc_auc']:.4f} -> {calibration['calibrated']['roc_auc']:.4f}"
    )
    print(
        f"out-of-fold (train)  : Brier {raw_oof_brier:.4f} -> {calibrated_oof_brier:.4f}"
    )
    print("=====================================================")

    # ------------------------------------------------------------------
    # Persist primary model + explainer
    # ------------------------------------------------------------------
    joblib.dump(primary, ARTIFACT_DIR / "primary_model.joblib")
    joblib.dump(
        {
            "explainer": explainer,
            "kind": explainer_kind,
            "transformed_feature_names": transformed_names,
            "original_feature_map": original_map,
            "primary_model": primary_name,
        },
        ARTIFACT_DIR / "shap_explainer.joblib",
    )

    metadata["transformed_feature_names"] = transformed_names
    metadata["transformed_original_feature"] = original_map
    metadata["primary_model"] = primary_name
    metadata["shap_explainer_kind"] = explainer_kind
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": audit,
        "split": {
            "train_rows": metadata["train_rows"],
            "test_rows": metadata["test_rows"],
            "test_positives": int(np.asarray(y_test).sum()),
            "test_negatives": int(len(y_test) - np.asarray(y_test).sum()),
        },
        "primary_model": primary_name,
        "primary_model_file": "primary_model.joblib",
        "primary_selection": selection,
        "models": results,
        "global_shap_importance": global_shap,
        "permutation_importance": permutation_rows,
        "threshold_sweep": threshold_sweep,
        "best_threshold_by_f1": best_f1,
        "calibration": calibration,
        "default_threshold": DEFAULT_THRESHOLD,
        "error_analysis": error_analysis,
        "responsible_ai": {
            "headline": "Risk, not certainty.",
            "statement": (
                "These predictions indicate probabilistic risk based on a small, synthetic IBM "
                "sample. The model cannot observe personal life events, health, compensation "
                "changes elsewhere or sudden external offers, and it is not a measure of an "
                "employee's worth or loyalty. Use it only to guide supportive retention "
                "conversations - never for punitive, disciplinary or termination decisions."
            ),
        },
    }
    (ARTIFACT_DIR / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n[evaluate] wrote ml/artifacts/evaluation_report.json, primary_model.joblib, "
          "shap_explainer.joblib")
    print(f"[evaluate] primary model: {primary_name} "
          f"(test ROC-AUC {results[primary_name]['roc_auc']:.4f}, "
          f"F1 {results[primary_name]['f1_score']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
