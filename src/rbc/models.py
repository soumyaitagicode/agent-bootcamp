"""Data Profile Agent - Input/Output Models."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DataType(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    TEXT = "text"
    BOOLEAN = "boolean"
    UNKNOWN = "unknown"


class ProfileStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# INPUT
# ---------------------------------------------------------------------------


class DataProfilingInput(BaseModel):
    """Input contract for the Data Profile Agent.

    Passed as JSON to ``run_code`` / the agent turn.
    """

    # ---- data source (one of the three must be provided) ------------------
    dataset_name: str = Field(
        ...,
        description="Human-readable dataset identifier, e.g. 'transactions_2024'.",
    )
    kaggle_dataset_url: str | None = Field(
        None,
        description=(
            "Kaggle dataset URL, e.g. "
            "'https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets'."
        ),
    )
    csv_file_path: str | None = Field(
        None,
        description="Path to a local CSV file already uploaded to the sandbox.",
    )
    dataframe_variable: str | None = Field(
        None,
        description=(
            "Name of a pandas DataFrame already in scope (used when chaining agents)."
        ),
    )

    # ---- profiling options ------------------------------------------------
    sample_rows: int | None = Field(
        None,
        description="If set, profile only the first N rows (faster for large files).",
    )
    target_columns: list[str] | None = Field(
        None,
        description="Subset of columns to profile. Profiles all columns when None.",
    )
    compute_correlations: bool = Field(
        True,
        description="Whether to compute pairwise Pearson correlations for numeric cols.",
    )
    detect_pii: bool = Field(
        False,
        description="Run lightweight PII heuristics (email, phone, SSN patterns).",
    )
    # ---- downstream routing ----------------------------------------------
    next_agent: str | None = Field(
        None,
        description=(
            "Name of the agent that should receive this profile output, "
            "e.g. 'AMLAnalysisAgent'. Passed through to the output envelope."
        ),
    )


# ---------------------------------------------------------------------------
# OUTPUT – column-level
# ---------------------------------------------------------------------------


class NumericStats(BaseModel):
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    q1: float | None = None
    q3: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    zeros_count: int | None = None
    zeros_pct: float | None = None
    negative_count: int | None = None
    outliers_count: int | None = None  # IQR-based


class CategoricalStats(BaseModel):
    unique_count: int | None = None
    top_values: dict[str, int] | None = None  # value -> frequency
    top_values_pct: dict[str, float] | None = None  # value -> pct of non-null rows
    entropy: float | None = None


class ColumnProfile(BaseModel):
    column_name: str
    inferred_dtype: DataType
    raw_dtype: str  # e.g. "float64", "object"
    total_rows: int
    null_count: int
    null_pct: float
    unique_count: int
    unique_pct: float
    is_constant: bool
    is_likely_id: bool
    pii_detected: bool = False
    pii_type: str | None = None  # "email" | "phone" | "ssn" | etc.
    numeric_stats: NumericStats | None = None
    categorical_stats: CategoricalStats | None = None
    sample_values: list[Any] | None = None  # up to 5 representative values


# ---------------------------------------------------------------------------
# OUTPUT – dataset-level
# ---------------------------------------------------------------------------


class DatasetSummary(BaseModel):
    total_rows: int
    total_columns: int
    profiled_columns: int
    memory_mb: float
    duplicate_rows: int
    duplicate_rows_pct: float
    columns_with_nulls: int
    fully_null_columns: int
    numeric_columns: int
    categorical_columns: int
    datetime_columns: int
    constant_columns: int


class CorrelationResult(BaseModel):
    column_a: str
    column_b: str
    pearson_r: float
    abs_r: float
    strength: str  # "strong" | "moderate" | "weak"


class DataQualityFlag(BaseModel):
    flag_type: str  # "high_null_rate" | "low_variance" | "high_cardinality" | etc.
    column_name: str | None = None
    detail: str
    severity: str  # "info" | "warning" | "critical"


# ---------------------------------------------------------------------------
# OUTPUT – top-level envelope
# ---------------------------------------------------------------------------


class DataProfilingOutput(BaseModel):
    """Output contract for the Data Profile Agent.

    Serialised to JSON and returned to the caller / next agent.
    """

    # ---- routing metadata ------------------------------------------------
    agent_name: str = "DataProfileAgent"
    status: ProfileStatus
    dataset_name: str
    next_agent: str | None = None  # forwarded from input for routing
    error_message: str | None = None

    # ---- results ----------------------------------------------------------
    dataset_summary: DatasetSummary | None = None
    column_profiles: list[ColumnProfile] = Field(default_factory=list)
    correlations: list[CorrelationResult] = Field(default_factory=list)
    quality_flags: list[DataQualityFlag] = Field(default_factory=list)

    # ---- raw artefacts (optional, for debugging / visualisation) ----------
    correlation_heatmap_b64: str | None = Field(
        None,
        description="Base-64 encoded PNG of the correlation heatmap (if generated).",
    )
    null_heatmap_b64: str | None = Field(
        None,
        description="Base-64 encoded PNG of the missing-values heatmap (if generated).",
    )
