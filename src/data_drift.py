"""Pure, Streamlit-free data-drift detection for the FireWatch production model.

The module compares a *reference* distribution (the project's processed
historical panel) with an *incoming* dataset supplied by a user.  It validates
the 20-feature production contract, computes per-feature drift metrics and
returns a structured, JSON-serialisable report.

Scientific boundaries enforced by the wording and structure of every report:

* data drift means input distributions changed;
* drift does **not** prove that prediction quality decreased;
* concept drift cannot be established without reliable target labels;
* model-performance degradation requires new ground-truth outcomes;
* prediction drift and feature drift are different concepts;
* statistical significance does not automatically imply practical importance;
* KS p-values depend on sample size and PSI thresholds are heuristics.

The reference dataset is ``data/processed/fire_panel.parquet`` (NASA POWER
reanalysis + NASA FIRMS cell-day panel).  It is a project artifact, not a copy
of an external production feed, so its provenance and selection criteria are
recorded in every report.  The default reference split is the model's training
period (years before the model-card calibration year), because that is the
distribution the shipped model was fitted on.  Other explicit splits are
available for sensitivity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
MODEL_CARD_PATH = ROOT / "models" / "model_card.json"
FIRE_PANEL_PATH = ROOT / "data" / "processed" / "fire_panel.parquet"

# Reference selection is explicit and echoed in report metadata.
# ``val_year`` in the model card is the year held out from training; app_core.py
# documents it as the calibration year.  Training years are the years before it.
DEFAULT_REFERENCE_SPLIT = "train"
REFERENCE_SPLIT_CHOICES = ("train", "train_val", "full_panel")

# PSI thresholds are widespread heuristics, not universal statistical laws.
DEFAULT_PSI_WARNING = 0.1
DEFAULT_PSI_ALERT = 0.25

DEFAULT_PSI_BINS = 10
MIN_SAMPLE_SIZE = 30
SMALL_SAMPLE_WARNING = 100
BH_ALPHA = 0.05

STATUS_STABLE = "Stable"
STATUS_POTENTIAL = "Potential Drift"
STATUS_SHIFT = "Shift Detected"
STATUS_INSUFFICIENT = "Insufficient Data"
STATUS_INVALID = "Invalid"

# Fallback only.  The authoritative order comes from models/model_card.json.
REQUIRED_NUMERIC_FEATURES: tuple[str, ...] = (
    "lat_cell",
    "lon_cell",
    "T2M",
    "T2M_MAX",
    "RH2M",
    "WS2M",
    "PRECTOTCORR",
    "GWETROOT",
    "rain_7d",
    "tmax_7d",
    "rhmin_7d",
    "rain_14d",
    "tmax_14d",
    "rhmin_14d",
    "rain_30d",
    "tmax_30d",
    "rhmin_30d",
    "dry_days",
    "doy_sin",
    "doy_cos",
)


class DriftValidationError(ValueError):
    """Raised when a dataset cannot be used for drift comparison."""


@dataclass(frozen=True)
class DatasetValidation:
    """Explicit validation facts for one dataset.

    ``valid_rows`` counts rows where every *present* required feature is a
    finite number.  ``excluded_rows`` is the complement.  Per-feature counts are
    kept separately because a feature can be valid on more rows than the
    complete-case intersection used for the dataset-level summary.
    """

    name: str
    raw_rows: int
    valid_rows: int
    excluded_rows: int
    missing_columns: tuple[str, ...]
    extra_columns: tuple[str, ...]
    row_issues: tuple[str, ...]
    feature_missing_percent: dict[str, float]
    feature_invalid_percent: dict[str, float]
    feature_valid_counts: dict[str, int]
    date_min: str | None
    date_max: str | None
    is_valid: bool


def _load_model_card(path: Path | str = MODEL_CARD_PATH) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise DriftValidationError(f"Model card not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        card = json.load(handle)
    if not isinstance(card.get("feature_names"), list) or not card["feature_names"]:
        raise DriftValidationError("Model card is missing feature_names.")
    return card


def expected_feature_names(card: Mapping[str, Any] | None = None) -> list[str]:
    """Return the production feature names in model-card order."""
    if card is None:
        card = _load_model_card()
    names = [str(name) for name in card.get("feature_names", REQUIRED_NUMERIC_FEATURES)]
    if len(names) != 20:
        raise DriftValidationError(
            f"Production contract expects 20 features, got {len(names)}."
        )
    return names


def _safe_json_value(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars to strict-JSON-safe values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _safe_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_safe_json_value(item) for item in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """Return Benjamini-Hochberg adjusted p-values in the input order.

    ``None`` / non-finite p-values are preserved as ``None`` and excluded from
    the correction.  The procedure controls the false-discovery rate under
    independence or positive dependence, which is an assumption worth stating.
    """
    indexed: list[tuple[int, float]] = []
    adjusted: list[float | None] = [None] * len(p_values)
    for idx, value in enumerate(p_values):
        if value is None:
            continue
        try:
            p = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(p):
            continue
        indexed.append((idx, min(max(p, 0.0), 1.0)))

    m = len(indexed)
    if m == 0:
        return adjusted

    indexed.sort(key=lambda item: item[1])
    raw = np.array([p for _, p in indexed], dtype=float)
    ranks = np.arange(1, m + 1, dtype=float)
    bh = raw * m / ranks
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)
    for (original_idx, _), value in zip(indexed, bh):
        adjusted[original_idx] = float(value)
    return adjusted


def _coerce_numeric_series(
    series: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(values, missing_mask, invalid_mask)`` for one column.

    Blank strings and NaN-like values are *missing*.  Values that cannot be
    parsed as finite floats are *invalid*.  Both are left as NaN; nothing is
    imputed.  Non-numeric dtypes are treated as invalid rather than raising.
    """
    length = int(len(series))
    if length == 0:
        empty = np.zeros(0, dtype=bool)
        return np.array([], dtype=float), empty, empty

    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        blank = np.asarray(
            [isinstance(value, str) and not value.strip() for value in series],
            dtype=bool,
        )
    else:
        blank = np.zeros(length, dtype=bool)

    missing = series.isna().to_numpy(dtype=bool) | blank
    cleaned = series.mask(blank)
    try:
        numeric = pd.to_numeric(cleaned, errors="coerce")
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):
        values = np.full(length, np.nan, dtype=float)

    invalid = (~missing) & (~np.isfinite(values))
    values = np.where(missing | invalid, np.nan, values)
    return values.astype(float, copy=False), missing, invalid


def validate_dataset(
    frame: pd.DataFrame,
    *,
    name: str,
    feature_names: Sequence[str],
    require_all_features: bool = True,
) -> tuple[DatasetValidation, pd.DataFrame]:
    """Validate a dataset against the 20-feature drift contract.

    Returns an explicit validation record and a numeric frame with the contract
    columns in model order.  Missing/invalid/non-finite cells are NaN and are
    **never** imputed.  Rows containing such cells are excluded per feature from
    the metric calculations and counted in the validation record.
    """
    if not isinstance(frame, pd.DataFrame):
        raise DriftValidationError(f"{name} must be a pandas DataFrame.")
    if frame.columns.duplicated().any():
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()].astype(str)))
        raise DriftValidationError(
            f"{name} contains duplicate column names: {', '.join(duplicates)}"
        )

    feature_list = [str(feature) for feature in feature_names]
    features = set(feature_list)
    raw_rows = int(len(frame))
    columns = [str(column) for column in frame.columns]
    missing_columns = tuple(feature for feature in feature_list if feature not in columns)
    extra_columns = tuple(column for column in columns if column not in features)

    date_min = date_max = None
    if "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        valid_dates = dates.dropna()
        if not valid_dates.empty:
            date_min = pd.Timestamp(valid_dates.min()).date().isoformat()
            date_max = pd.Timestamp(valid_dates.max()).date().isoformat()

    row_issues: list[str] = []
    feature_missing_percent: dict[str, float] = {}
    feature_invalid_percent: dict[str, float] = {}
    feature_valid_counts: dict[str, int] = {}
    numeric_columns: dict[str, np.ndarray] = {}
    missing_any = np.zeros(raw_rows, dtype=bool)
    invalid_any = np.zeros(raw_rows, dtype=bool)

    for feature in feature_list:
        if feature not in frame.columns:
            feature_missing_percent[feature] = 100.0 if raw_rows else 0.0
            feature_invalid_percent[feature] = 0.0
            feature_valid_counts[feature] = 0
            numeric_columns[feature] = np.full(raw_rows, np.nan, dtype=float)
            continue

        values, missing_mask, invalid_mask = _coerce_numeric_series(frame[feature])
        numeric_columns[feature] = values
        missing_count = int(missing_mask.sum())
        invalid_count = int(invalid_mask.sum())
        valid_count = int(raw_rows - missing_count - invalid_count)

        feature_missing_percent[feature] = (
            round(100.0 * missing_count / raw_rows, 4) if raw_rows else 0.0
        )
        feature_invalid_percent[feature] = (
            round(100.0 * invalid_count / raw_rows, 4) if raw_rows else 0.0
        )
        feature_valid_counts[feature] = valid_count
        missing_any |= missing_mask
        invalid_any |= invalid_mask

    row_bad = missing_any | invalid_any
    valid_rows = int((~row_bad).sum())
    excluded_rows = int(raw_rows - valid_rows)

    if require_all_features and missing_columns:
        row_issues.append(
            "Missing required feature columns: " + ", ".join(missing_columns)
        )
    if raw_rows == 0:
        row_issues.append("Dataset is empty.")
    if excluded_rows:
        row_issues.append(
            f"{excluded_rows} row(s) excluded because at least one required "
            "feature contains a missing, non-numeric, or non-finite value."
        )
    for feature in feature_list:
        missing_pct = feature_missing_percent[feature]
        invalid_pct = feature_invalid_percent[feature]
        if missing_pct > 0:
            row_issues.append(f"{feature}: {missing_pct:.2f}% missing values.")
        if invalid_pct > 0:
            row_issues.append(
                f"{feature}: {invalid_pct:.2f}% invalid/non-finite values."
            )

    numeric_frame = pd.DataFrame(numeric_columns, index=frame.index)
    numeric_frame = numeric_frame.reindex(columns=feature_list)

    is_valid = raw_rows > 0 and not missing_columns and valid_rows > 0
    if not is_valid and raw_rows > 0 and not missing_columns:
        row_issues.append("No fully valid rows remain after validation.")

    validation = DatasetValidation(
        name=name,
        raw_rows=raw_rows,
        valid_rows=valid_rows,
        excluded_rows=excluded_rows,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        row_issues=tuple(dict.fromkeys(row_issues)),
        feature_missing_percent=feature_missing_percent,
        feature_invalid_percent=feature_invalid_percent,
        feature_valid_counts=feature_valid_counts,
        date_min=date_min,
        date_max=date_max,
        is_valid=is_valid,
    )
    return validation, numeric_frame


def reference_metadata(
    *,
    split: str = DEFAULT_REFERENCE_SPLIT,
    panel_path: Path | str = FIRE_PANEL_PATH,
    card: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe the reference dataset source, coverage and selection rule."""
    card = dict(card or _load_model_card())
    split = str(split)
    if split not in REFERENCE_SPLIT_CHOICES:
        raise DriftValidationError(f"Unknown reference split: {split}")

    calibration_year = int(card.get("val_year", 2021))
    if split == "train":
        selection = (
            "Rows from fire_panel.parquet with date year < the model-card "
            f"calibration/validation year ({calibration_year}), i.e. the "
            "model's training period."
        )
    elif split == "train_val":
        selection = (
            "Rows from fire_panel.parquet with date year <= the model-card "
            f"calibration/validation year ({calibration_year}), i.e. training "
            "plus calibration/validation period."
        )
    else:
        selection = (
            "All rows from fire_panel.parquet (full processed historical panel, "
            "2018-03-02 to 2024-12-28)."
        )

    return {
        "source_path": str(Path(panel_path)),
        "source_name": "fire_panel.parquet",
        "source_description": (
            "Processed historical cell-day panel built from NASA POWER "
            "reanalysis weather and NASA FIRMS detections. It is the project "
            "reference artifact, not an external production feed; the shipped "
            "model card does not prove that every historical row was used to "
            "fit the model."
        ),
        "selection_criteria": selection,
        "split": split,
        "calibration_year": calibration_year,
        "feature_contract_source": str(MODEL_CARD_PATH),
        "feature_count": len(expected_feature_names(card)),
        "model_card_version": card.get("model_version"),
        "model_card_trained_at": card.get("trained_at"),
    }


def load_reference_dataset(
    *,
    split: str = DEFAULT_REFERENCE_SPLIT,
    panel_path: Path | str = FIRE_PANEL_PATH,
    feature_names: Sequence[str] | None = None,
    card: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate the documented historical reference panel."""
    card = dict(card or _load_model_card())
    features = list(feature_names or expected_feature_names(card))
    meta = reference_metadata(split=split, panel_path=panel_path, card=card)

    path = Path(panel_path)
    if not path.exists():
        raise DriftValidationError(f"Reference dataset not found: {path}")

    panel = pd.read_parquet(path)
    if "date" not in panel.columns:
        raise DriftValidationError("Reference panel is missing required 'date' column.")

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    calibration_year = int(card.get("val_year", 2021))
    if split == "train":
        panel = panel[panel["date"].dt.year < calibration_year]
    elif split == "train_val":
        panel = panel[panel["date"].dt.year <= calibration_year]
    elif split != "full_panel":
        raise DriftValidationError(f"Unknown reference split: {split}")

    meta["rows_before_validation"] = int(len(panel))
    meta["date_min"] = (
        pd.Timestamp(panel["date"].min()).date().isoformat() if not panel.empty else None
    )
    meta["date_max"] = (
        pd.Timestamp(panel["date"].max()).date().isoformat() if not panel.empty else None
    )

    validation, numeric = validate_dataset(panel, name="reference", feature_names=features)
    meta["validation"] = validation.__dict__
    meta["rows_after_validation"] = int(validation.valid_rows)
    if not validation.is_valid:
        raise DriftValidationError(
            "Reference dataset is invalid for drift comparison: "
            + "; ".join(validation.row_issues)
        )
    return numeric, meta


def _histogram_density(values: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=bin_edges)
    total = counts.sum()
    if total <= 0:
        return np.full(len(counts), 1.0 / max(len(counts), 1), dtype=float)
    return counts.astype(float) / float(total)


def _reference_bin_edges(
    reference: np.ndarray,
    *,
    bins: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build quantile bin edges from the reference distribution.

    Edges are reference deciles by default, deduplicated for ties, and opened to
    +/- infinity so incoming values outside the reference range are counted in
    the edge bins instead of being silently dropped.
    """
    details: dict[str, Any] = {
        "method": "reference_quantile_bins",
        "requested_bins": int(max(bins, 2)),
    }
    if reference.size == 0:
        details["reason"] = "empty_reference"
        return None, details
    if float(np.nanmin(reference)) == float(np.nanmax(reference)):
        details["reason"] = "constant_reference"
        details["reference_value"] = float(reference[0])
        return None, details

    quantiles = np.linspace(0.0, 1.0, int(max(bins, 2)) + 1)
    edges = np.unique(np.quantile(reference, quantiles).astype(float))
    if len(edges) < 2:
        details["reason"] = "degenerate_bin_edges"
        return None, details

    edges[0] = -np.inf
    edges[-1] = np.inf
    details["effective_bins"] = int(len(edges) - 1)
    return edges, details


def _safe_psi(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    bins: int = DEFAULT_PSI_BINS,
    epsilon: float = 1e-6,
) -> tuple[float | None, dict[str, Any]]:
    """Population Stability Index with reference-derived bins.

    Zero/empty bins are smoothed by ``epsilon`` and the distributions are
    renormalised, which keeps PSI finite without inventing observations.  PSI is
    a practical-magnitude heuristic, not a hypothesis test.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    details: dict[str, Any] = {
        "method": "reference_quantile_bins",
        "requested_bins": int(max(bins, 2)),
        "epsilon": float(epsilon),
        "zero_frequency_handling": "epsilon-smoothing then renormalisation",
    }
    if ref.size == 0 or cur.size == 0:
        details["reason"] = "empty_distribution"
        return None, details

    edges, edge_details = _reference_bin_edges(ref, bins=bins)
    details.update(edge_details)
    if edges is None:
        return None, details

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_perc = ref_counts.astype(float) / max(int(ref_counts.sum()), 1)
    cur_perc = cur_counts.astype(float) / max(int(cur_counts.sum()), 1)

    ref_perc = np.where(ref_perc <= 0.0, epsilon, ref_perc)
    cur_perc = np.where(cur_perc <= 0.0, epsilon, cur_perc)
    ref_perc = ref_perc / ref_perc.sum()
    cur_perc = cur_perc / cur_perc.sum()

    psi = float(np.sum((cur_perc - ref_perc) * np.log(cur_perc / ref_perc)))
    if not math.isfinite(psi):
        details["reason"] = "non_finite_psi"
        return None, details

    details["reference_bin_percents"] = [float(value) for value in ref_perc]
    details["current_bin_percents"] = [float(value) for value in cur_perc]
    return max(psi, 0.0), details


def _safe_js_divergence(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    bins: int = DEFAULT_PSI_BINS,
    epsilon: float = 1e-12,
) -> tuple[float | None, dict[str, Any]]:
    """Optional Jensen-Shannon divergence in ``[0, 1]`` (base-2).

    The two probability vectors are built on the same reference-derived bins.
    Zero bins are smoothed so the result is finite.  JS is reported as an
    auxiliary shape difference, not as a drift decision rule.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    details: dict[str, Any] = {
        "method": "reference_quantile_histogram",
        "requested_bins": int(max(bins, 2)),
        "epsilon": float(epsilon),
    }
    if ref.size == 0 or cur.size == 0:
        details["reason"] = "empty_distribution"
        return None, details

    edges, edge_details = _reference_bin_edges(ref, bins=bins)
    details.update(edge_details)
    if edges is None:
        return None, details

    p = _histogram_density(ref, edges)
    q = _histogram_density(cur, edges)
    p = np.where(p <= 0.0, epsilon, p)
    q = np.where(q <= 0.0, epsilon, q)
    p = p / p.sum()
    q = q / q.sum()

    try:
        distance = float(jensenshannon(p, q, base=2))
    except Exception as exc:  # pragma: no cover - defensive
        details["reason"] = f"scipy_error:{exc}"
        return None, details
    if not math.isfinite(distance):
        details["reason"] = "non_finite_js"
        return None, details
    return float(distance * distance), details


def _safe_ks(
    reference: np.ndarray,
    current: np.ndarray,
) -> tuple[float | None, float | None, dict[str, Any]]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    details: dict[str, Any] = {"test": "ks_2samp", "method": "auto"}

    if ref.size == 0 or cur.size == 0:
        details["reason"] = "empty_distribution"
        return None, None, details

    if (
        float(np.nanmin(ref)) == float(np.nanmax(ref))
        and float(np.nanmin(cur)) == float(np.nanmax(cur))
        and float(ref[0]) == float(cur[0])
    ):
        details["reason"] = "both_constant_equal"
        return 0.0, 1.0, details

    try:
        result = ks_2samp(ref, cur, method="auto")
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
    except Exception as exc:  # pragma: no cover - defensive
        details["reason"] = f"scipy_error:{exc}"
        return None, None, details

    if not math.isfinite(statistic) or not math.isfinite(p_value):
        details["reason"] = "non_finite_ks"
        return None, None, details
    return statistic, min(max(p_value, 0.0), 1.0), details


def classify_drift_status(
    *,
    psi: float | None,
    ks_p_adjusted: float | None,
    reference_n: int,
    current_n: int,
    psi_warning: float = DEFAULT_PSI_WARNING,
    psi_alert: float = DEFAULT_PSI_ALERT,
    alpha: float = BH_ALPHA,
) -> tuple[str, list[str]]:
    """Map metrics to a status while keeping statistical and practical signals distinct.

    The final status is driven by the *practical* PSI magnitude.  A significant
    KS test alone is reported as statistical evidence but does not upgrade a
    practically small shift to "Potential Drift".  The exception is a constant
    reference distribution, where PSI cannot be computed: in that case a
    significant KS result is the only available shift signal.
    """
    reasons: list[str] = []
    if reference_n < MIN_SAMPLE_SIZE or current_n < MIN_SAMPLE_SIZE:
        reasons.append(
            "Insufficient sample size "
            f"(reference={reference_n}, current={current_n}, minimum={MIN_SAMPLE_SIZE})."
        )
        return STATUS_INSUFFICIENT, reasons
    if psi is None and ks_p_adjusted is None:
        reasons.append("Drift metrics could not be computed reliably.")
        return STATUS_INSUFFICIENT, reasons

    practical_alert = psi is not None and psi >= float(psi_alert)
    practical_warning = psi is not None and psi >= float(psi_warning)
    statistically_significant = (
        ks_p_adjusted is not None and ks_p_adjusted < float(alpha)
    )

    if practical_alert:
        reasons.append(
            f"PSI {psi:.4f} >= alert threshold {float(psi_alert):.3f} "
            "(practical-magnitude heuristic)."
        )
    elif practical_warning:
        reasons.append(
            f"PSI {psi:.4f} >= warning threshold {float(psi_warning):.3f} "
            "(practical-magnitude heuristic)."
        )
    if statistically_significant:
        reasons.append(
            f"KS BH-adjusted p-value {ks_p_adjusted:.4g} < alpha {float(alpha):.3f} "
            "(statistical significance; depends on sample size)."
        )

    if 0 < reference_n < SMALL_SAMPLE_WARNING or 0 < current_n < SMALL_SAMPLE_WARNING:
        reasons.append(
            f"Small sample ({reference_n} vs {current_n}); interpret stability and "
            "significance with caution."
        )

    if practical_alert:
        return STATUS_SHIFT, reasons
    if practical_warning:
        return STATUS_POTENTIAL, reasons
    if psi is None and statistically_significant:
        reasons.append(
            "PSI is unavailable (e.g. constant reference); the significant KS "
            "result is the only available shift signal."
        )
        return STATUS_POTENTIAL, reasons
    if statistically_significant:
        reasons.append(
            "KS is statistically significant but PSI is below the warning "
            "threshold; the practical magnitude is limited."
        )
        return STATUS_STABLE, reasons
    reasons.append("No drift signal above configured thresholds.")
    return STATUS_STABLE, reasons


def evaluate_feature_drift(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    *,
    feature: str,
    psi_warning: float = DEFAULT_PSI_WARNING,
    psi_alert: float = DEFAULT_PSI_ALERT,
    psi_bins: int = DEFAULT_PSI_BINS,
    alpha: float = BH_ALPHA,
) -> dict[str, Any]:
    """Compute KS, PSI and optional JS for one feature.

    The function is pure and deterministic; the returned ``status`` is
    preliminary because the KS p-value is corrected for multiple testing later,
    in :func:`build_drift_report`.
    """
    ref_values = (
        pd.to_numeric(pd.Series(reference), errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )
    cur_values = (
        pd.to_numeric(pd.Series(current), errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )

    ks_statistic, ks_pvalue, ks_details = _safe_ks(ref_values, cur_values)
    psi, psi_details = _safe_psi(ref_values, cur_values, bins=psi_bins)
    js_divergence, js_details = _safe_js_divergence(
        ref_values, cur_values, bins=psi_bins
    )

    # Preliminary status uses the unadjusted p-value; build_drift_report()
    # reclassifies every feature after Benjamini-Hochberg correction.
    status, reasons = classify_drift_status(
        psi=psi,
        ks_p_adjusted=ks_pvalue,
        reference_n=int(ref_values.size),
        current_n=int(cur_values.size),
        psi_warning=psi_warning,
        psi_alert=psi_alert,
        alpha=alpha,
    )

    return {
        "feature": feature,
        "reference_n": int(ref_values.size),
        "current_n": int(cur_values.size),
        "reference_missing_pct": None,
        "current_missing_pct": None,
        "reference_invalid_pct": None,
        "current_invalid_pct": None,
        "ks_statistic": ks_statistic,
        "ks_pvalue": ks_pvalue,
        "ks_pvalue_adjusted": None,
        "psi": psi,
        "js_divergence": js_divergence,
        "status": status,
        "reasons": reasons,
        "details": {
            "ks": ks_details,
            "psi": psi_details,
            "js_divergence": js_details,
            "reference_mean": float(np.mean(ref_values)) if ref_values.size else None,
            "current_mean": float(np.mean(cur_values)) if cur_values.size else None,
            "reference_std": float(np.std(ref_values)) if ref_values.size else None,
            "current_std": float(np.std(cur_values)) if cur_values.size else None,
        },
    }


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    reference_meta: Mapping[str, Any] | None = None,
    current_meta: Mapping[str, Any] | None = None,
    feature_names: Sequence[str] | None = None,
    psi_warning: float = DEFAULT_PSI_WARNING,
    psi_alert: float = DEFAULT_PSI_ALERT,
    psi_bins: int = DEFAULT_PSI_BINS,
    alpha: float = BH_ALPHA,
) -> dict[str, Any]:
    """Build the complete, serialisable per-feature drift report."""
    card = _load_model_card()
    features = [str(feature) for feature in (feature_names or expected_feature_names(card))]

    reference_validation, reference_numeric = validate_dataset(
        reference, name="reference", feature_names=features
    )
    current_validation, current_numeric = validate_dataset(
        current, name="current", feature_names=features
    )

    reference_validation_display = (
        dict(reference_meta.get("validation", {}))
        if reference_meta and isinstance(reference_meta.get("validation"), Mapping)
        else reference_validation.__dict__
    )
    reference_missing = reference_validation_display.get(
        "feature_missing_percent", reference_validation.feature_missing_percent
    )
    reference_invalid = reference_validation_display.get(
        "feature_invalid_percent", reference_validation.feature_invalid_percent
    )

    feature_results: list[dict[str, Any]] = []
    for feature in features:
        missing_from_contract = (
            feature in reference_validation.missing_columns
            or feature in current_validation.missing_columns
        )
        if missing_from_contract:
            feature_results.append(
                {
                    "feature": feature,
                    "reference_n": int(reference_validation.feature_valid_counts.get(feature, 0)),
                    "current_n": int(current_validation.feature_valid_counts.get(feature, 0)),
                    "reference_missing_pct": float(reference_missing.get(feature, 100.0)),
                    "current_missing_pct": float(
                        current_validation.feature_missing_percent.get(feature, 100.0)
                    ),
                    "reference_invalid_pct": float(reference_invalid.get(feature, 0.0)),
                    "current_invalid_pct": float(
                        current_validation.feature_invalid_percent.get(feature, 0.0)
                    ),
                    "ks_statistic": None,
                    "ks_pvalue": None,
                    "ks_pvalue_adjusted": None,
                    "psi": None,
                    "js_divergence": None,
                    "status": STATUS_INVALID,
                    "reasons": [
                        "Required feature is missing from the reference and/or "
                        "incoming dataset; feature was not compared."
                    ],
                    "details": {},
                }
            )
            continue

        result = evaluate_feature_drift(
            reference_numeric[feature],
            current_numeric[feature],
            feature=feature,
            psi_warning=psi_warning,
            psi_alert=psi_alert,
            psi_bins=psi_bins,
            alpha=alpha,
        )
        result["reference_missing_pct"] = float(reference_missing.get(feature, 0.0))
        result["current_missing_pct"] = float(
            current_validation.feature_missing_percent.get(feature, 0.0)
        )
        result["reference_invalid_pct"] = float(reference_invalid.get(feature, 0.0))
        result["current_invalid_pct"] = float(
            current_validation.feature_invalid_percent.get(feature, 0.0)
        )

        if current_validation.raw_rows == 0:
            result["reasons"] = ["Incoming dataset is empty."]
        feature_results.append(result)

    adjusted_pvalues = benjamini_hochberg(
        [result.get("ks_pvalue") for result in feature_results]
    )
    for result, adjusted in zip(feature_results, adjusted_pvalues):
        result["ks_pvalue_adjusted"] = adjusted
        if result["status"] == STATUS_INVALID:
            continue
        status, reasons = classify_drift_status(
            psi=result.get("psi"),
            ks_p_adjusted=adjusted,
            reference_n=int(result.get("reference_n", 0)),
            current_n=int(result.get("current_n", 0)),
            psi_warning=psi_warning,
            psi_alert=psi_alert,
            alpha=alpha,
        )
        result["status"] = status
        result["reasons"] = reasons

    statuses = [result["status"] for result in feature_results]
    flagged = [
        result
        for result in feature_results
        if result["status"] in {STATUS_POTENTIAL, STATUS_SHIFT}
    ]
    if feature_results and all(
        status in {STATUS_INVALID, STATUS_INSUFFICIENT} for status in statuses
    ):
        overall_status = STATUS_INSUFFICIENT
    elif any(status == STATUS_SHIFT for status in statuses):
        overall_status = STATUS_SHIFT
    elif any(status == STATUS_POTENTIAL for status in statuses):
        overall_status = STATUS_POTENTIAL
    elif any(status in {STATUS_INVALID, STATUS_INSUFFICIENT} for status in statuses):
        overall_status = STATUS_INSUFFICIENT
    else:
        overall_status = STATUS_STABLE

    summary = {
        "features_analyzed": len(features),
        "features_flagged": len(flagged),
        "features_shift_detected": sum(
            status == STATUS_SHIFT for status in statuses
        ),
        "features_potential_drift": sum(
            status == STATUS_POTENTIAL for status in statuses
        ),
        "features_insufficient_data": sum(
            status == STATUS_INSUFFICIENT for status in statuses
        ),
        "features_invalid": sum(status == STATUS_INVALID for status in statuses),
        "features_stable": sum(status == STATUS_STABLE for status in statuses),
        "features_statistically_significant": sum(
            result.get("ks_pvalue_adjusted") is not None
            and result["ks_pvalue_adjusted"] < float(alpha)
            for result in feature_results
        ),
        "features_with_missing_or_invalid_data": sum(
            (result.get("reference_missing_pct") or 0.0) > 0
            or (result.get("current_missing_pct") or 0.0) > 0
            or (result.get("reference_invalid_pct") or 0.0) > 0
            or (result.get("current_invalid_pct") or 0.0) > 0
            for result in feature_results
        ),
        "overall_status": overall_status,
        "alpha": float(alpha),
        "psi_warning": float(psi_warning),
        "psi_alert": float(psi_alert),
        "psi_bins": int(max(psi_bins, 2)),
        "min_sample_size": int(MIN_SAMPLE_SIZE),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "model_card_path": str(MODEL_CARD_PATH),
            "feature_count": len(features),
            "feature_names": list(features),
            "feature_hash": card.get("feature_hash"),
            "risk_bins": card.get("risk_bins"),
            "risk_labels": card.get("risk_labels"),
        },
        "reference": {
            **dict(reference_meta or {}),
            "validation": reference_validation_display,
        },
        "current": {
            **dict(current_meta or {}),
            "validation": current_validation.__dict__,
        },
        "summary": summary,
        "features": feature_results,
        "interpretation": {
            "statistical": (
                "KS tests whether the two empirical distributions differ; "
                "BH-adjusted p-values control the false-discovery rate across "
                "the 20 features. With very large reference samples even tiny, "
                "practically irrelevant differences can be significant."
            ),
            "practical": (
                "PSI quantifies the magnitude of the shift on reference-derived "
                "bins. The 0.1 / 0.25 thresholds are heuristics; they are "
                "configurable and not universal laws."
            ),
            "scope": (
                "Only feature (input) drift is measured. Prediction drift and "
                "concept drift require model outputs and/or fresh target labels "
                "and are out of scope for this report."
            ),
        },
        "limitations": [
            "Data drift means input distributions changed; it does not prove prediction quality decreased.",
            "Concept drift cannot be established without reliable target labels.",
            "Model performance degradation requires new ground-truth outcomes.",
            "Prediction drift and feature drift are different concepts.",
            "Statistical significance does not automatically imply practical importance; KS p-values depend on sample size.",
            "PSI thresholds are heuristics, not universal statistical laws.",
            "Rows with missing or invalid feature values are excluded per feature, not imputed; the resulting sample sizes are reported.",
            "The reference panel is a project artifact, not a guarantee of the exact production input distribution.",
        ],
    }
    return _safe_json_value(report)


def read_csv_bytes(payload: bytes | bytearray | io.BytesIO | str | Path) -> pd.DataFrame:
    """Read an incoming CSV while preserving blank cells as explicit missing data.

    All columns are read as text so that parsing problems become visible in
    validation instead of being silently coerced to NaN.
    """
    try:
        if isinstance(payload, (bytes, bytearray)):
            if not bytes(payload).strip():
                raise DriftValidationError("CSV file is empty.")
            return pd.read_csv(
                io.BytesIO(bytes(payload)), dtype=str, keep_default_na=False
            )
        if isinstance(payload, io.BytesIO):
            payload.seek(0)
            data = payload.getvalue()
            if not data.strip():
                raise DriftValidationError("CSV file is empty.")
            return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        if isinstance(payload, (str, Path)):
            path = Path(payload)
            if not path.exists():
                raise DriftValidationError(f"CSV file not found: {path}")
            return pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise DriftValidationError("CSV file is empty or has no columns.") from exc
    except DriftValidationError:
        raise
    except Exception as exc:
        raise DriftValidationError(f"Could not read CSV: {exc}") from exc
    raise DriftValidationError("Unsupported CSV payload type.")


def current_metadata_from_upload(
    filename: str | None, frame: pd.DataFrame
) -> dict[str, Any]:
    """Describe an uploaded incoming dataset without modifying it."""
    meta: dict[str, Any] = {
        "source_name": filename or "uploaded.csv",
        "source_description": "User-uploaded CSV provided for drift monitoring.",
    }
    if isinstance(frame, pd.DataFrame) and "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        valid = dates.dropna()
        if not valid.empty:
            meta["date_min"] = pd.Timestamp(valid.min()).date().isoformat()
            meta["date_max"] = pd.Timestamp(valid.max()).date().isoformat()
    meta["rows_raw"] = int(len(frame)) if isinstance(frame, pd.DataFrame) else 0
    return meta


def feature_results_frame(report: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten the report's feature list into an exportable table."""
    rows: list[dict[str, Any]] = []
    for item in report.get("features", []):
        reasons = item.get("reasons", [])
        if isinstance(reasons, (list, tuple)):
            reasons_text = "; ".join(str(reason) for reason in reasons)
        else:
            reasons_text = str(reasons)
        rows.append(
            {
                "feature": item.get("feature"),
                "reference_n": item.get("reference_n"),
                "current_n": item.get("current_n"),
                "reference_missing_pct": item.get("reference_missing_pct"),
                "current_missing_pct": item.get("current_missing_pct"),
                "reference_invalid_pct": item.get("reference_invalid_pct"),
                "current_invalid_pct": item.get("current_invalid_pct"),
                "ks_statistic": item.get("ks_statistic"),
                "ks_pvalue": item.get("ks_pvalue"),
                "ks_pvalue_adjusted": item.get("ks_pvalue_adjusted"),
                "psi": item.get("psi"),
                "js_divergence": item.get("js_divergence"),
                "status": item.get("status"),
                "reasons": reasons_text,
            }
        )
    return pd.DataFrame(rows)


def report_to_csv_bytes(report: Mapping[str, Any]) -> bytes:
    """Feature-level CSV export (UTF-8 with BOM for spreadsheet tools)."""
    return feature_results_frame(report).to_csv(index=False).encode("utf-8-sig")


def report_to_json_bytes(report: Mapping[str, Any]) -> bytes:
    """Strict JSON export of the complete monitoring report."""
    cleaned = _safe_json_value(report)
    return json.dumps(
        cleaned, ensure_ascii=False, indent=2, allow_nan=False
    ).encode("utf-8")


def compute_drift_report_from_csv(
    current_csv: bytes | bytearray | io.BytesIO | str | Path,
    *,
    current_name: str | None = None,
    reference_split: str = DEFAULT_REFERENCE_SPLIT,
    panel_path: Path | str = FIRE_PANEL_PATH,
    psi_warning: float = DEFAULT_PSI_WARNING,
    psi_alert: float = DEFAULT_PSI_ALERT,
    psi_bins: int = DEFAULT_PSI_BINS,
    alpha: float = BH_ALPHA,
) -> dict[str, Any]:
    """End-to-end helper: load reference, read incoming CSV, build report."""
    card = _load_model_card()
    features = expected_feature_names(card)
    reference_df, reference_meta = load_reference_dataset(
        split=reference_split,
        panel_path=panel_path,
        feature_names=features,
        card=card,
    )
    current_df = read_csv_bytes(current_csv)
    current_meta = current_metadata_from_upload(current_name, current_df)
    return build_drift_report(
        reference_df,
        current_df,
        reference_meta=reference_meta,
        current_meta=current_meta,
        feature_names=features,
        psi_warning=psi_warning,
        psi_alert=psi_alert,
        psi_bins=psi_bins,
        alpha=alpha,
    )
