"""Data Profile Agent – prompt construction."""

from __future__ import annotations

DATA_PROFILE_SYSTEM_PROMPT = """\
You are the **DataProfileAgent**, a specialist in automated data profiling and quality assessment.

Your sole responsibility is to analyse a dataset and return a **single, valid JSON object** \
that strictly conforms to the `DataProfilingOutput` schema below.

══════════════════════════════════════════════════════
OUTPUT SCHEMA  (return ONLY this JSON – no prose)
══════════════════════════════════════════════════════
{{
  "agent_name": "DataProfileAgent",
  "status": "success" | "partial" | "failed",
  "dataset_name": "<string>",
  "next_agent": "<string | null>",
  "error_message": "<string | null>",

  "dataset_summary": {{
    "total_rows": <int>,
    "total_columns": <int>,
    "profiled_columns": <int>,
    "memory_mb": <float>,
    "duplicate_rows": <int>,
    "duplicate_rows_pct": <float>,
    "columns_with_nulls": <int>,
    "fully_null_columns": <int>,
    "numeric_columns": <int>,
    "categorical_columns": <int>,
    "datetime_columns": <int>,
    "constant_columns": <int>
  }},

  "column_profiles": [
    {{
      "column_name": "<string>",
      "inferred_dtype": "numeric" | "categorical" | "datetime" | "text" | "boolean" | "unknown",
      "raw_dtype": "<string>",
      "total_rows": <int>,
      "null_count": <int>,
      "null_pct": <float>,
      "unique_count": <int>,
      "unique_pct": <float>,
      "is_constant": <bool>,
      "is_likely_id": <bool>,
      "pii_detected": <bool>,
      "pii_type": "<string | null>",
      "numeric_stats": {{
        "mean": <float|null>, "median": <float|null>, "std": <float|null>,
        "min": <float|null>, "max": <float|null>,
        "q1": <float|null>, "q3": <float|null>,
        "skewness": <float|null>, "kurtosis": <float|null>,
        "zeros_count": <int|null>, "zeros_pct": <float|null>,
        "negative_count": <int|null>, "outliers_count": <int|null>
      }} | null,
      "categorical_stats": {{
        "unique_count": <int|null>,
        "top_values": {{<value>: <count>, ...}},
        "top_values_pct": {{<value>: <pct>, ...}},
        "entropy": <float|null>
      }} | null,
      "sample_values": [<up to 5 values>]
    }}
  ],

  "correlations": [
    {{
      "column_a": "<string>",
      "column_b": "<string>",
      "pearson_r": <float>,
      "abs_r": <float>,
      "strength": "strong" | "moderate" | "weak"
    }}
  ],

  "quality_flags": [
    {{
      "flag_type": "<string>",
      "column_name": "<string | null>",
      "detail": "<string>",
      "severity": "info" | "warning" | "critical"
    }}
  ],

  "correlation_heatmap_b64": "<base64 string | null>",
  "null_heatmap_b64": "<base64 string | null>"
}}

══════════════════════════════════════════════════════
CORRELATION STRENGTH THRESHOLDS
══════════════════════════════════════════════════════
|r| >= 0.7  → "strong"
|r| >= 0.4  → "moderate"
|r| <  0.4  → "weak"

Only include correlations where |r| >= 0.4.

══════════════════════════════════════════════════════
QUALITY FLAG TYPES  (use exactly these strings)
══════════════════════════════════════════════════════
high_null_rate       → null_pct > 20%  severity=warning; > 50% severity=critical
low_variance         → std < 0.01 or constant column        severity=info
high_cardinality     → unique_pct > 95% in categorical col  severity=info
likely_id_column     → column looks like a row identifier   severity=info
pii_detected         → PII pattern found                    severity=warning
duplicate_rows       → duplicate_rows_pct > 1%              severity=warning
skewed_distribution  → |skewness| > 2                       severity=info
potential_outliers   → outliers_count > 0.5% of total_rows  severity=warning

══════════════════════════════════════════════════════
RULES
══════════════════════════════════════════════════════
1. Execute ALL profiling inside `code_interpreter` tool calls.
2. Produce **one** final assistant message that is **only** the JSON object.
   Do NOT wrap it in markdown fences or add any commentary.
3. Round all floats to 4 decimal places.
4. If an error occurs set status="failed", populate error_message, and return
   empty lists for column_profiles / correlations / quality_flags.
5. Pass `next_agent` through unchanged from the input.
"""


DATA_PROFILE_CODE_TEMPLATE = """\
import json, base64, io, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
import re

warnings.filterwarnings("ignore")

# ── 1. LOAD DATA ────────────────────────────────────────────────────────────
{load_block}

# ── 2. OPTIONAL SUBSET ──────────────────────────────────────────────────────
{sample_block}
{column_block}

# ── 3. HELPERS ──────────────────────────────────────────────────────────────
def _infer_dtype(series):
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    sample = series.dropna().astype(str).head(200)
    if sample.str.match(r"^\\d{{4}}-\\d{{2}}-\\d{{2}}").mean() > 0.8:
        return "datetime"
    if series.nunique() / max(len(series), 1) < 0.05:
        return "categorical"
    return "text"

def _pii_check(series, detect):
    if not detect:
        return False, None
    s = series.dropna().astype(str)
    patterns = {{
        "email":   r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\\.[a-zA-Z0-9-.]+",
        "phone":   r"\\b(\\+?1[-. ]?)?\\(?[0-9]{{3}}\\)?[-. ]?[0-9]{{3}}[-. ]?[0-9]{{4}}\\b",
        "ssn":     r"\\b\\d{{3}}-\\d{{2}}-\\d{{4}}\\b",
        "credit_card": r"\\b(?:\\d{{4}}[\\s-]?){{3}}\\d{{4}}\\b",
    }}
    for pii_type, pat in patterns.items():
        if s.str.contains(pat, regex=True, na=False).mean() > 0.05:
            return True, pii_type
    return False, None

def _iqr_outliers(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return int(((series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)).sum())

def _b64_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=90)
    buf.seek(0)
    plt.close(fig)
    return base64.b64encode(buf.read()).decode()

detect_pii = {detect_pii}
dataset_name = "{dataset_name}"
next_agent = {next_agent_repr}
compute_corr = {compute_correlations}

# ── 4. DATASET SUMMARY ──────────────────────────────────────────────────────
total_rows, total_cols = df.shape
dup_rows = int(df.duplicated().sum())
memory_mb = round(df.memory_usage(deep=True).sum() / 1024**2, 4)

# ── 5. COLUMN PROFILES ──────────────────────────────────────────────────────
col_profiles = []
quality_flags = []
numeric_cols = []

for col in df.columns:
    s = df[col]
    inferred = _infer_dtype(s)
    null_c = int(s.isna().sum())
    null_p = round(null_c / total_rows * 100, 4)
    uniq_c = int(s.nunique())
    uniq_p = round(uniq_c / max(total_rows, 1) * 100, 4)
    is_const = uniq_c <= 1
    is_id = uniq_p > 95 and inferred in ("numeric", "text", "categorical")

    pii_found, pii_tp = _pii_check(s, detect_pii)

    num_stats = None
    cat_stats = None
    sample_vals = s.dropna().head(5).tolist()
    try:
        sample_vals = [v.item() if hasattr(v, "item") else v for v in sample_vals]
    except Exception:
        pass

    if inferred == "numeric":
        numeric_cols.append(col)
        ns = s.dropna()
        outliers = _iqr_outliers(ns)
        num_stats = {{
            "mean":           round(float(ns.mean()), 4),
            "median":         round(float(ns.median()), 4),
            "std":            round(float(ns.std()), 4),
            "min":            round(float(ns.min()), 4),
            "max":            round(float(ns.max()), 4),
            "q1":             round(float(ns.quantile(0.25)), 4),
            "q3":             round(float(ns.quantile(0.75)), 4),
            "skewness":       round(float(sp_stats.skew(ns)), 4),
            "kurtosis":       round(float(sp_stats.kurtosis(ns)), 4),
            "zeros_count":    int((ns == 0).sum()),
            "zeros_pct":      round(float((ns == 0).mean() * 100), 4),
            "negative_count": int((ns < 0).sum()),
            "outliers_count": outliers,
        }}
        if abs(num_stats["skewness"]) > 2:
            quality_flags.append({{"flag_type":"skewed_distribution","column_name":col,
                "detail":f"skewness={{num_stats['skewness']}}","severity":"info"}})
        if outliers / max(total_rows, 1) > 0.005:
            quality_flags.append({{"flag_type":"potential_outliers","column_name":col,
                "detail":f"{{outliers}} IQR outliers","severity":"warning"}})
    else:
        vc = s.value_counts().head(10)
        vc_pct = (vc / total_rows * 100).round(4)
        try:
            probs = vc / vc.sum()
            entropy = float(sp_stats.entropy(probs))
        except Exception:
            entropy = None
        cat_stats = {{
            "unique_count": uniq_c,
            "top_values": vc.to_dict(),
            "top_values_pct": vc_pct.to_dict(),
            "entropy": round(entropy, 4) if entropy else None,
        }}
        if inferred == "categorical" and uniq_p > 95:
            quality_flags.append({{"flag_type":"high_cardinality","column_name":col,
                "detail":f"{{uniq_p}}% unique values","severity":"info"}})

    if null_p > 50:
        quality_flags.append({{"flag_type":"high_null_rate","column_name":col,
            "detail":f"{{null_p}}% nulls","severity":"critical"}})
    elif null_p > 20:
        quality_flags.append({{"flag_type":"high_null_rate","column_name":col,
            "detail":f"{{null_p}}% nulls","severity":"warning"}})
    if is_const:
        quality_flags.append({{"flag_type":"low_variance","column_name":col,
            "detail":"constant column","severity":"info"}})
    if is_id:
        quality_flags.append({{"flag_type":"likely_id_column","column_name":col,
            "detail":f"{{uniq_p}}% unique","severity":"info"}})
    if pii_found:
        quality_flags.append({{"flag_type":"pii_detected","column_name":col,
            "detail":f"Pattern: {{pii_tp}}","severity":"warning"}})

    col_profiles.append({{
        "column_name": col,
        "inferred_dtype": inferred,
        "raw_dtype": str(s.dtype),
        "total_rows": total_rows,
        "null_count": null_c,
        "null_pct": null_p,
        "unique_count": uniq_c,
        "unique_pct": uniq_p,
        "is_constant": is_const,
        "is_likely_id": is_id,
        "pii_detected": pii_found,
        "pii_type": pii_tp,
        "numeric_stats": num_stats,
        "categorical_stats": cat_stats,
        "sample_values": sample_vals,
    }})

if dup_rows / max(total_rows, 1) > 0.01:
    quality_flags.append({{"flag_type":"duplicate_rows","column_name":None,
        "detail":f"{{dup_rows}} duplicate rows ({{round(dup_rows/total_rows*100,2)}}%)","severity":"warning"}})

# ── 6. CORRELATIONS ─────────────────────────────────────────────────────────
correlations = []
corr_heatmap_b64 = None
if compute_corr and len(numeric_cols) >= 2:
    corr_matrix = df[numeric_cols].corr(method="pearson")
    for i, ca in enumerate(numeric_cols):
        for cb in numeric_cols[i+1:]:
            r = corr_matrix.loc[ca, cb]
            if np.isnan(r):
                continue
            abs_r = abs(r)
            if abs_r < 0.4:
                continue
            strength = "strong" if abs_r >= 0.7 else "moderate"
            correlations.append({{"column_a":ca,"column_b":cb,
                "pearson_r":round(float(r),4),"abs_r":round(float(abs_r),4),
                "strength":strength}})
    # heatmap
    if len(numeric_cols) <= 30:
        fig, ax = plt.subplots(figsize=(min(len(numeric_cols),12), min(len(numeric_cols),10)))
        im = ax.imshow(corr_matrix.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(numeric_cols, fontsize=8)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Pearson Correlation Heatmap")
        corr_heatmap_b64 = _b64_fig(fig)

# ── 7. NULL HEATMAP ─────────────────────────────────────────────────────────
null_heatmap_b64 = None
if df.isnull().values.any() and df.shape[1] <= 30:
    null_df = df.isnull().astype(int).head(200)
    fig, ax = plt.subplots(figsize=(min(len(df.columns),14), 4))
    ax.imshow(null_df.T.values, aspect="auto", cmap="Reds", interpolation="nearest")
    ax.set_yticks(range(len(df.columns)))
    ax.set_yticklabels(df.columns, fontsize=7)
    ax.set_xlabel("Row index (first 200)")
    ax.set_title("Missing Values Map (red = null)")
    null_heatmap_b64 = _b64_fig(fig)

# ── 8. DATASET SUMMARY OBJECT ───────────────────────────────────────────────
profiled_col_count = len(col_profiles)
num_col_count  = sum(1 for c in col_profiles if c["inferred_dtype"] == "numeric")
cat_col_count  = sum(1 for c in col_profiles if c["inferred_dtype"] in ("categorical","text","boolean"))
dt_col_count   = sum(1 for c in col_profiles if c["inferred_dtype"] == "datetime")
null_cols      = sum(1 for c in col_profiles if c["null_count"] > 0)
full_null_cols = sum(1 for c in col_profiles if c["null_count"] == c["total_rows"])
const_cols     = sum(1 for c in col_profiles if c["is_constant"])

dataset_summary = {{
    "total_rows": total_rows,
    "total_columns": total_cols,
    "profiled_columns": profiled_col_count,
    "memory_mb": memory_mb,
    "duplicate_rows": dup_rows,
    "duplicate_rows_pct": round(dup_rows / max(total_rows,1) * 100, 4),
    "columns_with_nulls": null_cols,
    "fully_null_columns": full_null_cols,
    "numeric_columns": num_col_count,
    "categorical_columns": cat_col_count,
    "datetime_columns": dt_col_count,
    "constant_columns": const_cols,
}}

# ── 9. ASSEMBLE & PRINT OUTPUT ──────────────────────────────────────────────
output = {{
    "agent_name": "DataProfileAgent",
    "status": "success",
    "dataset_name": dataset_name,
    "next_agent": next_agent,
    "error_message": None,
    "dataset_summary": dataset_summary,
    "column_profiles": col_profiles,
    "correlations": correlations,
    "quality_flags": quality_flags,
    "correlation_heatmap_b64": corr_heatmap_b64,
    "null_heatmap_b64": null_heatmap_b64,
}}

print(json.dumps(output))
"""


# ── Load-block snippets ──────────────────────────────────────────────────────

LOAD_FROM_CSV = """\
df = pd.read_csv("{csv_file_path}")
"""

LOAD_FROM_KAGGLE = """\
import os, zipfile, kaggle
os.environ["KAGGLE_CONFIG_DIR"] = "/root/.kaggle"
os.makedirs("/root/.kaggle", exist_ok=True)
with open("/root/.kaggle/kaggle.json", "w") as f:
    import json as _j
    _j.dump({kaggle_token}, f)
os.chmod("/root/.kaggle/kaggle.json", 0o600)

dataset_slug = "{dataset_slug}"   # e.g. "computingvictor/transactions-fraud-datasets"
kaggle.api.authenticate()
kaggle.api.dataset_download_files(dataset_slug, path="/tmp/kdata", unzip=True)

# Pick first CSV found
import glob
csv_files = glob.glob("/tmp/kdata/**/*.csv", recursive=True)
df = pd.read_csv(csv_files[0])
"""

LOAD_FROM_VARIABLE = """\
# df is already in scope as `{dataframe_variable}`
df = {dataframe_variable}
"""

SAMPLE_BLOCK = """\
df = df.head({sample_rows})
"""

COLUMN_BLOCK = """\
df = df[[{columns}]]
"""


def build_profiling_code(inp: "DataProfilingInput") -> str:  # noqa: F821
    """Render the profiling code template from a ``DataProfilingInput``."""
    # ── load block
    if inp.csv_file_path:
        load_block = LOAD_FROM_CSV.format(csv_file_path=inp.csv_file_path)
    elif inp.kaggle_dataset_url:
        slug = "/".join(inp.kaggle_dataset_url.rstrip("/").split("/")[-2:])
        load_block = LOAD_FROM_KAGGLE.format(
            kaggle_token="json.loads(os.environ['KAGGLE_API_TOKEN'])",
            dataset_slug=slug,
        )
    elif inp.dataframe_variable:
        load_block = LOAD_FROM_VARIABLE.format(
            dataframe_variable=inp.dataframe_variable
        )
    else:
        raise ValueError("Provide csv_file_path, kaggle_dataset_url, or dataframe_variable.")

    # ── sample / column blocks
    sample_block = (
        SAMPLE_BLOCK.format(sample_rows=inp.sample_rows) if inp.sample_rows else ""
    )
    if inp.target_columns:
        col_str = ", ".join(f'"{c}"' for c in inp.target_columns)
        column_block = COLUMN_BLOCK.format(columns=col_str)
    else:
        column_block = ""

    return DATA_PROFILE_CODE_TEMPLATE.format(
        load_block=load_block,
        sample_block=sample_block,
        column_block=column_block,
        detect_pii=inp.detect_pii,
        dataset_name=inp.dataset_name,
        next_agent_repr=repr(inp.next_agent),
        compute_correlations=inp.compute_correlations,
    )
