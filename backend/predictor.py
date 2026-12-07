"""Model + SHAP artefact loading, single/batch inference and risk tiers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
DATA_PATH = ROOT / "data" / "hr_employee_attrition.csv"

RISK_DISCLAIMER = (
    "This prediction indicates probabilistic risk, not certainty about an employee's decision. "
    "The model cannot observe personal life events, health, or sudden external offers. Use it only "
    "to guide supportive retention conversations - never for punitive or disciplinary HR action."
)

MODEL_FILES = {
    "Logistic Regression": "logistic_baseline.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}

MAX_BATCH_ROWS = 5000


def risk_tier(probability: float, low_cut: float, high_cut: float) -> str:
    if probability > high_cut:
        return "High Risk"
    if probability >= low_cut:
        return "Moderate Risk"
    return "Low Risk"


def _normalise_shap(raw) -> np.ndarray:
    if isinstance(raw, list):
        raw = raw[1] if len(raw) > 1 else raw[0]
    if hasattr(raw, "values"):
        raw = raw.values
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


class AttritionPredictor:
    """Loads every artefact once and serves inference for the API."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        self.artifact_dir = artifact_dir
        self.metadata: dict = json.loads(
            (artifact_dir / "feature_metadata.json").read_text(encoding="utf-8")
        )
        self.report: dict = json.loads(
            (artifact_dir / "evaluation_report.json").read_text(encoding="utf-8")
        )
        self.primary_name: str = self.report["primary_model"]
        self.primary = joblib.load(artifact_dir / "primary_model.joblib")
        self.models = {
            name: joblib.load(artifact_dir / filename)
            for name, filename in MODEL_FILES.items()
        }
        shap_bundle = joblib.load(artifact_dir / "shap_explainer.joblib")
        self.explainer = shap_bundle["explainer"]
        self.transformed_names: list[str] = shap_bundle["transformed_feature_names"]
        self.original_map: list[str] = shap_bundle["original_feature_map"]

        self.feature_names: list[str] = self.metadata["feature_names"]
        self.numeric_features: list[str] = self.metadata["numeric_features"]
        self.categorical_features: list[str] = self.metadata["categorical_features"]
        self.numeric_defaults: dict = self.metadata["numeric_defaults"]
        self.categorical_defaults: dict = self.metadata["categorical_defaults"]
        self.risk_boundaries = self.metadata["risk_tiers"]
        self.preprocess = self.primary.named_steps["preprocess"]

        # Aggregation groups: transformed column -> original feature.
        self.groups: dict[str, list[int]] = {}
        for index, original in enumerate(self.original_map):
            self.groups.setdefault(original, []).append(index)

        self.artifacts_loaded = [
            "primary_model.joblib",
            "shap_explainer.joblib",
            "feature_metadata.json",
            "evaluation_report.json",
            *MODEL_FILES.values(),
        ]
        self.presets = self._build_presets()

    # ------------------------------------------------------------------
    # Row construction
    # ------------------------------------------------------------------
    def defaults_for(self, feature: str):
        if feature in self.numeric_defaults:
            return self.numeric_defaults[feature]
        return self.categorical_defaults.get(feature)

    def complete_record(self, record: dict) -> tuple[dict, list[str]]:
        """Fill omitted / unknown attributes with training defaults."""
        lowered = {str(k).strip().lower(): v for k, v in record.items()}
        completed: dict = {}
        applied: list[str] = []
        for feature in self.feature_names:
            raw = lowered.get(feature.lower())
            if raw is None or (isinstance(raw, float) and math.isnan(raw)) or raw == "":
                completed[feature] = self.defaults_for(feature)
                applied.append(feature)
                continue
            if feature in self.categorical_features:
                value = str(raw)
                allowed = self.metadata["category_values"].get(feature, [])
                completed[feature] = value if value in allowed else self.categorical_defaults[feature]
            else:
                try:
                    completed[feature] = float(raw)
                except (TypeError, ValueError):
                    completed[feature] = self.numeric_defaults[feature]
        return completed, applied

    def frame_from_records(self, records: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(records, columns=self.feature_names)
        for col in self.numeric_features:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        for col in self.categorical_features:
            frame[col] = frame[col].astype(object)
        return frame

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _score_frame(self, frame: pd.DataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        probabilities = self.primary.predict_proba(frame)[:, 1]
        transformed = self.preprocess.transform(frame)
        contributions = _normalise_shap(self.explainer.shap_values(transformed))
        if contributions.shape[0] != len(frame):
            contributions = contributions.T
        return probabilities, contributions

    def _drivers(self, contribution_row: np.ndarray, row: dict, top_k: int = 6) -> list[dict]:
        aggregated = {
            feature: float(contribution_row[indices].sum())
            for feature, indices in self.groups.items()
        }
        ranked = sorted(aggregated.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        drivers = []
        for feature, value in ranked:
            raw = row[feature]
            value_str = f"{raw:g}" if isinstance(raw, (int, float, np.floating)) else str(raw)
            direction = "increases" if value > 0 else "reduces"
            drivers.append(
                {
                    "feature": feature,
                    "value": value_str,
                    "shap_value": round(value, 4),
                    "direction": direction,
                    "explanation": f"{feature} = {value_str} {direction} the predicted attrition risk.",
                }
            )
        return drivers

    def predict(self, employee: dict, threshold: float = 0.5) -> dict:
        completed, _ = self.complete_record(employee)
        frame = self.frame_from_records([completed])
        probabilities, contributions = self._score_frame(frame, threshold)
        probability = float(probabilities[0])
        predicted = "Yes" if probability >= threshold else "No"
        return {
            "attrition_probability": round(probability, 4),
            "predicted_attrition": predicted,
            "risk_tier": risk_tier(
                probability, self.risk_boundaries["low"], self.risk_boundaries["high"]
            ),
            "threshold_used": round(float(threshold), 2),
            "top_local_drivers": self._drivers(contributions[0], completed),
            "risk_disclaimer": RISK_DISCLAIMER,
        }

    def predict_batch(self, records: list[dict], threshold: float, filename: str) -> dict:
        completed_rows, defaults_applied = [], set()
        for record in records:
            completed, applied = self.complete_record(record)
            completed_rows.append(completed)
            defaults_applied.update(applied)

        frame = self.frame_from_records(completed_rows)
        probabilities, contributions = self._score_frame(frame, threshold)

        rows = []
        counts = {"High Risk": 0, "Moderate Risk": 0, "Low Risk": 0}
        predicted_attrition = 0
        for position, (completed, probability) in enumerate(zip(completed_rows, probabilities)):
            probability = float(probability)
            tier = risk_tier(
                probability, self.risk_boundaries["low"], self.risk_boundaries["high"]
            )
            counts[tier] += 1
            predicted = "Yes" if probability >= threshold else "No"
            predicted_attrition += int(predicted == "Yes")
            above_threshold = [
                (feature, float(contributions[position][indices].sum()))
                for feature, indices in self.groups.items()
            ]
            top_feature = max(above_threshold, key=lambda kv: abs(kv[1]))
            rows.append(
                {
                    "row_index": position,
                    "attrition_probability": round(probability, 4),
                    "predicted_attrition": predicted,
                    "risk_tier": tier,
                    "top_driver": top_feature[0],
                }
            )

        total = len(rows)
        summary = {
            "total_rows": total,
            "predicted_attrition": predicted_attrition,
            "predicted_stay": total - predicted_attrition,
            "high_risk": counts["High Risk"],
            "moderate_risk": counts["Moderate Risk"],
            "low_risk": counts["Low Risk"],
            "average_probability": round(float(np.mean(probabilities)) if total else 0.0, 4),
            "threshold_used": round(float(threshold), 2),
        }
        return {
            "filename": filename,
            "columns_used": list(records[0].keys()) if records else [],
            "defaults_applied": sorted(defaults_applied),
            "summary": summary,
            "rows": rows,
            "risk_disclaimer": RISK_DISCLAIMER,
        }

    # ------------------------------------------------------------------
    # Presets, comparison and insights payloads
    # ------------------------------------------------------------------
    def _build_presets(self) -> list[dict]:
        """Real dataset rows scored by the primary model, one per risk tier."""
        medians = dict(self.numeric_defaults) | dict(self.categorical_defaults)
        presets = [
            {
                "id": "medians",
                "label": "Medians",
                "description": "Every field set to its training-set median / mode.",
                "employee": medians,
            }
        ]
        if not DATA_PATH.exists():
            return presets

        frame = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        frame = frame[[c for c in self.feature_names if c in frame.columns]]
        frame = frame[self.feature_names]
        completed = [self.complete_record(row)[0] for row in frame.to_dict("records")]
        scored = self.frame_from_records(completed)
        probabilities = self.primary.predict_proba(scored)[:, 1]

        low_cut, high_cut = self.risk_boundaries["low"], self.risk_boundaries["high"]
        highest = int(np.argmax(probabilities))
        lowest = int(np.argmin(probabilities))
        moderate_indices = np.where((probabilities >= low_cut) & (probabilities <= high_cut))[0]
        moderate = (
            int(moderate_indices[np.argmin(np.abs(probabilities[moderate_indices] - 0.5))])
            if len(moderate_indices)
            else int(np.argmin(np.abs(probabilities - 0.5)))
        )

        for identifier, label, description, index in (
            (
                "high",
                "High-Risk Profile",
                f"A real dataset employee scored {probabilities[highest]:.0%} - high predicted attrition risk.",
                highest,
            ),
            (
                "moderate",
                "Moderate-Risk Profile",
                f"A real dataset employee scored {probabilities[moderate]:.0%} - borderline risk.",
                moderate,
            ),
            (
                "low",
                "Low-Risk Profile",
                f"A real dataset employee scored {probabilities[lowest]:.0%} - low predicted attrition risk.",
                lowest,
            ),
        ):
            presets.append(
                {
                    "id": identifier,
                    "label": label,
                    "description": description,
                    "employee": completed[index],
                }
            )
        return presets

    def metadata_payload(self) -> dict:
        risk_boundaries = self.risk_boundaries
        return {
            "primary_model": self.primary_name,
            "target": self.metadata["target"],
            "feature_names": self.feature_names,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "core_signals": self.metadata["core_signals"],
            "numeric_defaults": self.numeric_defaults,
            "categorical_defaults": self.categorical_defaults,
            "category_values": self.metadata["category_values"],
            "numeric_ranges": self.metadata["numeric_ranges"],
            "risk_tiers": risk_boundaries,
            "train_rows": self.metadata["train_rows"],
            "test_rows": self.metadata["test_rows"],
            "presets": self.presets,
        }

    def comparison_payload(self) -> dict:
        return {
            "primary_model": self.primary_name,
            "primary_selection": self.report["primary_selection"],
            "models": self.report["models"],
        }

    def insights_payload(self) -> dict:
        audit = self.report["dataset"]
        return {
            "primary_model": self.primary_name,
            "dataset": {
                "shape": audit["shape"],
                "target_distribution": audit["target_distribution"],
                "missing_values": audit["missing_values"],
                "total_missing_values": audit["total_missing_values"],
                "duplicate_rows": audit["duplicate_rows"],
                "constant_columns": audit["constant_columns"],
                "dropped_columns": audit["dropped_columns"],
                "source": audit["source"],
            },
            "global_shap_importance": self.report["global_shap_importance"],
            "permutation_importance": self.report["permutation_importance"],
            "threshold_sweep": self.report["threshold_sweep"],
            "best_threshold_by_f1": self.report["best_threshold_by_f1"],
            "default_threshold": self.report["default_threshold"],
            "error_analysis": self.report["error_analysis"],
            "responsible_ai": self.report["responsible_ai"],
        }

    def calibration_payload(self) -> dict | None:
        """Brier scores and reliability curves written by ml/evaluate.py."""
        return self.report.get("calibration")

    def health_payload(self) -> dict:
        return {
            "status": "ok",
            "primary_model": self.primary_name,
            "artifacts_loaded": self.artifacts_loaded,
        }
