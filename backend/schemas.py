"""Strict Pydantic request/response schemas for the attrition API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RiskTier = Literal["Low Risk", "Moderate Risk", "High Risk"]

RISK_DISCLAIMER = (
    "This prediction indicates probabilistic risk, not certainty about an employee's decision. "
    "The model cannot observe personal life events, health, or sudden external offers. Use it only "
    "to guide supportive retention conversations - never for punitive or disciplinary HR action."
)


class EmployeeFeatures(BaseModel):
    """Employee attributes.

    Every field is optional: omitted values fall back to training-set defaults so a
    partially specified employee can still be scored.
    """

    model_config = ConfigDict(extra="ignore")

    Age: int | None = Field(default=None, ge=16, le=75)
    MonthlyIncome: float | None = Field(default=None, ge=0, le=100_000)
    JobSatisfaction: int | None = Field(default=None, ge=1, le=4)
    OverTime: Literal["Yes", "No"] | None = None
    TotalWorkingYears: float | None = Field(default=None, ge=0, le=60)
    YearsAtCompany: float | None = Field(default=None, ge=0, le=60)
    YearsSinceLastPromotion: float | None = Field(default=None, ge=0, le=40)
    WorkLifeBalance: int | None = Field(default=None, ge=1, le=4)
    EnvironmentSatisfaction: int | None = Field(default=None, ge=1, le=4)
    Department: str | None = None
    JobRole: str | None = None
    MaritalStatus: str | None = None
    DistanceFromHome: float | None = Field(default=None, ge=0, le=100)

    # Remaining informative HR columns (also defaulted when omitted).
    BusinessTravel: str | None = None
    DailyRate: float | None = None
    Education: int | None = Field(default=None, ge=1, le=5)
    EducationField: str | None = None
    Gender: str | None = None
    HourlyRate: float | None = None
    JobInvolvement: int | None = Field(default=None, ge=1, le=4)
    JobLevel: int | None = Field(default=None, ge=1, le=5)
    MonthlyRate: float | None = None
    NumCompaniesWorked: float | None = None
    PercentSalaryHike: float | None = None
    PerformanceRating: int | None = Field(default=None, ge=1, le=4)
    RelationshipSatisfaction: int | None = Field(default=None, ge=1, le=4)
    StockOptionLevel: int | None = Field(default=None, ge=0, le=3)
    TrainingTimesLastYear: float | None = None
    YearsInCurrentRole: float | None = None
    YearsWithCurrManager: float | None = None


class PredictRequest(BaseModel):
    employee: EmployeeFeatures = Field(default_factory=EmployeeFeatures)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class LocalDriver(BaseModel):
    feature: str
    value: str | float
    shap_value: float
    direction: Literal["increases", "reduces"]
    explanation: str


class PredictResponse(BaseModel):
    attrition_probability: float
    predicted_attrition: Literal["Yes", "No"]
    risk_tier: RiskTier
    threshold_used: float
    top_local_drivers: list[LocalDriver]
    risk_disclaimer: str = RISK_DISCLAIMER


class ScoredRow(BaseModel):
    row_index: int
    attrition_probability: float
    predicted_attrition: Literal["Yes", "No"]
    risk_tier: RiskTier
    top_driver: str


class BatchSummary(BaseModel):
    total_rows: int
    predicted_attrition: int
    predicted_stay: int
    high_risk: int
    moderate_risk: int
    low_risk: int
    average_probability: float
    threshold_used: float


class BatchResponse(BaseModel):
    filename: str
    columns_used: list[str]
    defaults_applied: list[str]
    summary: BatchSummary
    rows: list[ScoredRow]
    risk_disclaimer: str = RISK_DISCLAIMER


class HealthResponse(BaseModel):
    status: Literal["ok"]
    primary_model: str
    artifacts_loaded: list[str]


class Preset(BaseModel):
    id: str
    label: str
    description: str
    employee: dict[str, Any]


class MetadataResponse(BaseModel):
    primary_model: str
    target: str
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    core_signals: list[str]
    numeric_defaults: dict[str, float]
    categorical_defaults: dict[str, str]
    category_values: dict[str, list[str]]
    numeric_ranges: dict[str, dict[str, float]]
    risk_tiers: dict[str, float]
    train_rows: int
    test_rows: int
    presets: list[Preset]


class ModelScore(BaseModel):
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: dict[str, int]
    cv: dict[str, Any]
    best_params: dict[str, Any]
    model_file: str


class ComparisonResponse(BaseModel):
    primary_model: str
    primary_selection: dict[str, Any]
    models: dict[str, ModelScore]


class DatasetSummary(BaseModel):
    shape: dict[str, int]
    target_distribution: dict[str, Any]
    missing_values: dict[str, int]
    total_missing_values: int
    duplicate_rows: int
    constant_columns: list[str]
    dropped_columns: list[str]
    source: str


class ThresholdPoint(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int


class CaseStudy(BaseModel):
    kind: str
    label: str
    employee_index: int
    actual_attrition: str
    predicted_attrition: str
    attrition_probability: float
    key_attributes: dict[str, Any]
    top_drivers: list[dict[str, Any]]
    reason: str
    business_cost: str


class CalibrationPoint(BaseModel):
    mean_predicted: float
    actual_rate: float
    count: int
    actual_lower: float
    actual_upper: float


class ModelCalibration(BaseModel):
    brier_score: float
    brier_skill_score: float
    roc_auc: float
    mean_predicted: float


class CalibrationCurve(BaseModel):
    brier_score: float
    brier_skill_score: float
    roc_auc: float
    mean_predicted: float
    oof_brier_score: float
    curve: list[CalibrationPoint]


class CalibratedCurve(CalibrationCurve):
    method: str


class CalibrationCandidate(BaseModel):
    method: str
    validation_brier: float
    validation_roc_auc: float
    test_brier_score: float
    test_roc_auc: float


class CalibrationResponse(BaseModel):
    primary_model: str
    test_rows: int
    test_positives: int
    base_rate: float
    base_rate_brier: float
    selection: str
    selection_rows: int
    models: dict[str, ModelCalibration]
    raw: CalibrationCurve
    calibrated: CalibratedCurve
    candidates: list[CalibrationCandidate]
    note: str


class InsightsResponse(BaseModel):
    primary_model: str
    dataset: DatasetSummary
    global_shap_importance: list[dict[str, Any]]
    permutation_importance: list[dict[str, Any]]
    threshold_sweep: list[ThresholdPoint]
    best_threshold_by_f1: ThresholdPoint
    default_threshold: float
    error_analysis: dict[str, CaseStudy | None]
    responsible_ai: dict[str, str]
