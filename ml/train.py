"""Phase 1a - dataset audit, leak-free preprocessing, 5-fold CV training.

Run with:  python ml/train.py

Everything that touches the data before the hold-out split is fitted on the
training split only.  The artefacts written here are consumed by
ml/evaluate.py, which adds the held-out test metrics, SHAP, permutation
importance, the threshold sweep and the FP/FN case studies.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ML_DIR = Path(__file__).resolve().parent
ROOT = ML_DIR.parent
DATA_PATH = ROOT / "data" / "hr_employee_attrition.csv"
ARTIFACT_DIR = ML_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "Attrition"
# Non-predictive identifiers / zero-variance columns are dropped before modelling.
DROP_COLUMNS = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]

RAW_URL = (
    "https://raw.githubusercontent.com/mrc03/"
    "IBM-HR-Analytics-Employee-Attrition-Performance/master/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

# The 13 core workplace signals the product is built around.  They are
# guaranteed to be present and are required by the batch-scoring validator.
CORE_SIGNALS = [
    "Age",
    "MonthlyIncome",
    "JobSatisfaction",
    "OverTime",
    "TotalWorkingYears",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "WorkLifeBalance",
    "EnvironmentSatisfaction",
    "Department",
    "JobRole",
    "MaritalStatus",
    "DistanceFromHome",
]


# --------------------------------------------------------------------------
# Data acquisition
# --------------------------------------------------------------------------
def generate_synthetic_dataset(path: Path, n_rows: int = 1470) -> pd.DataFrame:
    """Deterministic fallback generator with realistic IBM-HR-like distributions.

    Only used when the real CSV is unavailable and there is no network access.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    age = np.clip(rng.normal(37, 9, n_rows), 18, 60).round().astype(int)
    department = rng.choice(
        ["Research & Development", "Sales", "Human Resources"], n_rows, p=[0.65, 0.30, 0.05]
    )
    job_role_by_dept = {
        "Research & Development": [
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Research Director",
            "Manager",
        ],
        "Sales": ["Sales Executive", "Sales Representative", "Manager"],
        "Human Resources": ["Human Resources", "Manager"],
    }
    job_role = np.array(
        [rng.choice(job_role_by_dept[d]) for d in department], dtype=object
    )
    marital = rng.choice(["Single", "Married", "Divorced"], n_rows, p=[0.32, 0.46, 0.22])
    overtime = rng.choice(["Yes", "No"], n_rows, p=[0.28, 0.72])
    business_travel = rng.choice(
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n_rows, p=[0.71, 0.19, 0.10]
    )
    education_field = rng.choice(
        ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"],
        n_rows,
        p=[0.41, 0.32, 0.11, 0.09, 0.05, 0.02],
    )

    total_working_years = np.clip(np.round(age - 18 - rng.integers(0, 6, n_rows)), 0, 40).astype(int)
    years_at_company = np.clip(
        np.minimum(total_working_years, rng.integers(0, 11, n_rows)), 0, 40
    ).astype(int)
    years_in_role = np.clip(rng.integers(0, np.maximum(years_at_company, 1) + 1), 0, 18).astype(int)
    years_since_promo = np.clip(
        rng.integers(0, np.maximum(years_at_company, 1) + 1), 0, 15
    ).astype(int)
    years_with_manager = np.clip(
        rng.integers(0, np.maximum(years_at_company, 1) + 1), 0, 17
    ).astype(int)

    base_salary = 2500 + total_working_years * 320 + rng.normal(0, 1800, n_rows)
    monthly_income = np.clip(np.round(base_salary), 1009, 19999).astype(int)

    job_satisfaction = rng.choice([1, 2, 3, 4], n_rows, p=[0.19, 0.19, 0.31, 0.31])
    environment_satisfaction = rng.choice([1, 2, 3, 4], n_rows, p=[0.19, 0.19, 0.30, 0.32])
    work_life_balance = rng.choice([1, 2, 3, 4], n_rows, p=[0.06, 0.23, 0.61, 0.10])
    job_involvement = rng.choice([1, 2, 3, 4], n_rows, p=[0.06, 0.14, 0.59, 0.21])
    performance = rng.choice([3, 4], n_rows, p=[0.85, 0.15])
    relationship = rng.choice([1, 2, 3, 4], n_rows, p=[0.06, 0.14, 0.50, 0.30])

    # Latent logit drives realistic, imbalanced attrition (~16%).
    logit = (
        -2.35
        + 0.95 * (overtime == "Yes")
        - 0.32 * (job_satisfaction - 3)
        - 0.26 * (environment_satisfaction - 3)
        - 0.24 * (work_life_balance - 3)
        - 0.000045 * (monthly_income - 6500)
        + 0.42 * (marital == "Single")
        + 0.30 * (business_travel == "Travel_Frequently")
        - 0.035 * years_at_company
        + 0.09 * years_since_promo
        + 0.02 * (age - 37)
        + rng.normal(0, 0.9, n_rows)
    )
    prob = 1 / (1 + np.exp(-logit))
    attrition = np.where(rng.random(n_rows) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "Age": age,
            "Attrition": attrition,
            "BusinessTravel": business_travel,
            "DailyRate": rng.integers(102, 1500, n_rows),
            "Department": department,
            "DistanceFromHome": np.clip(rng.geometric(0.14, n_rows), 1, 29),
            "Education": rng.choice([1, 2, 3, 4, 5], n_rows, p=[0.12, 0.19, 0.39, 0.25, 0.05]),
            "EducationField": education_field,
            "EmployeeCount": 1,
            "EmployeeNumber": np.arange(1, n_rows + 1),
            "EnvironmentSatisfaction": environment_satisfaction,
            "Gender": rng.choice(["Male", "Female"], n_rows, p=[0.60, 0.40]),
            "HourlyRate": rng.integers(30, 101, n_rows),
            "JobInvolvement": job_involvement,
            "JobLevel": np.clip(1 + (total_working_years // 8), 1, 5),
            "JobRole": job_role,
            "JobSatisfaction": job_satisfaction,
            "MaritalStatus": marital,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": rng.integers(2094, 26999, n_rows),
            "NumCompaniesWorked": rng.integers(0, 10, n_rows),
            "Over18": "Y",
            "OverTime": overtime,
            "PercentSalaryHike": rng.integers(11, 26, n_rows),
            "PerformanceRating": performance,
            "RelationshipSatisfaction": relationship,
            "StandardHours": 80,
            "StockOptionLevel": rng.choice([0, 1, 2, 3], n_rows, p=[0.43, 0.40, 0.13, 0.04]),
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": rng.integers(0, 7, n_rows),
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_role,
            "YearsSinceLastPromotion": years_since_promo,
            "YearsWithCurrManager": years_with_manager,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_dataset() -> tuple[pd.DataFrame, str]:
    """Return the raw dataframe plus a note describing where it came from."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        if TARGET in df.columns and len(df) > 100:
            return df, "local file data/hr_employee_attrition.csv"

    source = f"real dataset downloaded from {RAW_URL}"
    try:
        import urllib.request

        with urllib.request.urlopen(RAW_URL, timeout=45) as response:
            payload = response.read()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATA_PATH.write_bytes(payload)
        df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
        if TARGET in df.columns and len(df) > 100:
            print(f"[data] downloaded {len(df)} rows -> {DATA_PATH}")
            return df, source
    except Exception as exc:  # noqa: BLE001 - network is optional
        print(f"[data] download failed ({exc}); using synthetic fallback", file=sys.stderr)

    df = generate_synthetic_dataset(DATA_PATH)
    print(f"[data] generated synthetic fallback -> {DATA_PATH}")
    return df, "deterministic synthetic generator (ml/train.py)"


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------
def audit_dataset(df: pd.DataFrame, source: str) -> dict:
    target_counts = df[TARGET].value_counts()
    total = int(len(df))
    yes = int(target_counts.get("Yes", 0))
    no = int(target_counts.get("No", 0))

    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicates = int(df.duplicated().sum())
    constant_columns = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    constant_and_drop = sorted(set(constant_columns) | set(DROP_COLUMNS))

    audit = {
        "source": source,
        "shape": {"rows": total, "columns": int(df.shape[1])},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target_distribution": {
            "yes": yes,
            "no": no,
            "yes_pct": round(100 * yes / total, 2),
            "no_pct": round(100 * no / total, 2),
            "minority_class": "Yes",
        },
        "missing_values": missing,
        "total_missing_values": int(sum(missing.values())),
        "duplicate_rows": duplicates,
        "constant_columns": constant_columns,
        "id_columns": ["EmployeeNumber"],
        "dropped_columns": constant_and_drop,
        "dropped_rationale": (
            "EmployeeCount, Over18 and StandardHours are constant; EmployeeNumber is an "
            "identifier with no predictive signal. Keeping them would add noise (or a "
            "memorisation shortcut) without generalisable value."
        ),
        "core_signals_present": [c for c in CORE_SIGNALS if c in df.columns],
        "core_signals_missing": [c for c in CORE_SIGNALS if c not in df.columns],
    }

    print("\n==================== DATASET AUDIT ====================")
    print(f"source                : {source}")
    print(f"shape                 : {total} rows x {df.shape[1]} columns")
    print("target distribution   : "
          f"Yes={yes} ({audit['target_distribution']['yes_pct']}%), "
          f"No={no} ({audit['target_distribution']['no_pct']}%)")
    print(f"missing values (total): {audit['total_missing_values']}")
    print(f"duplicate rows        : {duplicates}")
    print(f"constant columns      : {constant_columns or 'none'}")
    print(f"dropped before model  : {constant_and_drop}")
    print(f"core signals present  : {len(audit['core_signals_present'])}/13")
    print("=====================================================\n")
    return audit


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------
def split_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    features = [c for c in df.columns if c != TARGET and c not in DROP_COLUMNS]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return features, numeric, categorical


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str], scale_numeric: bool
) -> ColumnTransformer:
    """Impute + encode inside the pipeline so nothing leaks from test -> train.

    StandardScaler is only used for Logistic Regression: L1/L2 regularisation
    penalises the raw coefficients, so features on wildly different scales
    (MonthlyIncome in the thousands vs JobSatisfaction 1-4) would otherwise be
    penalised unevenly.  Tree ensembles split on thresholds and are therefore
    scale-invariant, so they get no scaler.

    Ordinal 1-4 ratings (JobSatisfaction, WorkLifeBalance,
    EnvironmentSatisfaction, JobInvolvement, PerformanceRating, Education) are
    passed through as numeric columns, preserving their ordering.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def build_models(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_pos_weight: float,
) -> dict[str, tuple[Pipeline, dict]]:
    """Four models, each with a small tuning grid (tuned with 5-fold CV)."""
    cv_folds = 5
    models: dict[str, tuple[Pipeline, dict]] = {}

    models["Logistic Regression"] = (
        Pipeline(
            [
                ("preprocess", build_preprocessor(numeric_features, categorical_features, True)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3000,
                        solver="liblinear",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    )

    models["Decision Tree"] = (
        Pipeline(
            [
                ("preprocess", build_preprocessor(numeric_features, categorical_features, False)),
                (
                    "model",
                    DecisionTreeClassifier(
                        class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        {
            "model__max_depth": [3, 4, 5, 7, 10, None],
            "model__min_samples_leaf": [5, 10, 20, 40],
        },
    )

    models["Random Forest"] = (
        Pipeline(
            [
                ("preprocess", build_preprocessor(numeric_features, categorical_features, False)),
                (
                    "model",
                    RandomForestClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [2, 5, 10],
        },
    )

    models["XGBoost"] = (
        Pipeline(
            [
                ("preprocess", build_preprocessor(numeric_features, categorical_features, False)),
                (
                    "model",
                    XGBClassifier(
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        {
            "model__n_estimators": [150, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        },
    )
    return models


def main() -> int:
    df, source = load_dataset()
    audit = audit_dataset(df, source)
    (ARTIFACT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = df.dropna(subset=[TARGET])
    # Encode categorical columns as plain objects so the OHE is dtype-safe.
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype) in {"str", "string"}:
            df[col] = df[col].astype(object)

    y = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET])
    feature_names, numeric_features, categorical_features = split_feature_columns(df)

    print(f"[features] {len(feature_names)} inputs "
          f"({len(numeric_features)} numeric / {len(categorical_features)} categorical)")
    print(f"[features] numeric     : {numeric_features}")
    print(f"[features] categorical : {categorical_features}")

    # Stratified split BEFORE any imputer/scaler/encoder is fitted.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[split] train={len(X_train)} test={len(X_test)} "
          f"(train positives={int(y_train.sum())}, test positives={int(y_test.sum())})")

    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = float(neg / pos)
    print(f"[imbalance] train ratio neg/pos = {scale_pos_weight:.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(numeric_features, categorical_features, scale_pos_weight)

    file_names = {
        "Logistic Regression": "logistic_baseline.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
    }

    cv_results: dict[str, dict] = {}
    for name, (pipeline, grid) in models.items():
        print(f"\n[train] {name} - tuning {len(grid)} parameter group(s) with 5-fold CV ...")
        search = GridSearchCV(
            pipeline, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True, verbose=0
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_

        scores = cross_validate(
            best,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1", "precision", "recall"],
            n_jobs=-1,
        )
        cv_results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "best_cv_roc_auc": round(float(search.best_score_), 4),
            "roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
            "f1_mean": round(float(np.mean(scores["test_f1"])), 4),
            "f1_std": round(float(np.std(scores["test_f1"])), 4),
            "precision_mean": round(float(np.mean(scores["test_precision"])), 4),
            "recall_mean": round(float(np.mean(scores["test_recall"])), 4),
            "folds": [round(float(v), 4) for v in scores["test_roc_auc"]],
        }
        joblib.dump(best, ARTIFACT_DIR / file_names[name])
        print(f"[train] {name} best params={cv_results[name]['best_params']}")
        print(f"        CV ROC-AUC={cv_results[name]['roc_auc_mean']:.4f} "
              f"+/-{cv_results[name]['roc_auc_std']:.4f} | "
              f"F1={cv_results[name]['f1_mean']:.4f} | "
              f"Precision={cv_results[name]['precision_mean']:.4f} | "
              f"Recall={cv_results[name]['recall_mean']:.4f}")

    (ARTIFACT_DIR / "cv_results.json").write_text(
        json.dumps(cv_results, indent=2), encoding="utf-8"
    )

    # Training-derived defaults so the API can accept partially specified employees.
    numeric_defaults = {
        col: float(X_train[col].astype(float).median()) for col in numeric_features
    }
    categorical_defaults = {
        col: str(X_train[col].astype(str).mode().iloc[0]) for col in categorical_features
    }
    category_values = {
        col: sorted(X_train[col].astype(str).unique().tolist()) for col in categorical_features
    }
    numeric_ranges = {
        col: {
            "min": float(X_train[col].astype(float).min()),
            "max": float(X_train[col].astype(float).max()),
            "median": float(X_train[col].astype(float).median()),
        }
        for col in numeric_features
    }

    metadata = {
        "target": TARGET,
        "positive_class": "Yes (left the company)",
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "ordinal_features": [
            "Education",
            "EnvironmentSatisfaction",
            "JobInvolvement",
            "JobLevel",
            "JobSatisfaction",
            "PerformanceRating",
            "RelationshipSatisfaction",
            "StockOptionLevel",
            "WorkLifeBalance",
        ],
        "core_signals": [c for c in CORE_SIGNALS if c in feature_names],
        "dropped_columns": DROP_COLUMNS,
        "numeric_defaults": numeric_defaults,
        "categorical_defaults": categorical_defaults,
        "category_values": category_values,
        "numeric_ranges": numeric_ranges,
        "risk_tiers": {"low": 0.35, "high": 0.65},
        "model_files": file_names,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
    }
    (ARTIFACT_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "X_train_rows": int(len(X_train))},
        ARTIFACT_DIR / "test_split.joblib",
    )

    print("\n[train] artefacts written to ml/artifacts/:")
    for name in file_names.values():
        print(f"  - {name}")
    print("  - feature_metadata.json\n  - cv_results.json\n  - test_split.joblib")
    print("\nNext: python ml/evaluate.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
