"""Unit and integration coverage for the pure data-drift engine."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import data_drift as drift  # noqa: E402

CARD = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
FEATURES = CARD["feature_names"]


def _frame(*, n: int = 400, seed: int = 0, offset: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            feature: rng.normal(loc=offset, scale=1.0, size=n)
            for feature in FEATURES
        }
    )


def _feature(report: dict, name: str) -> dict:
    for item in report["features"]:
        if item["feature"] == name:
            return item
    raise AssertionError(f"Feature {name} not found")


def test_identical_distributions_are_stable():
    reference = _frame(n=800, seed=0)
    report = drift.build_drift_report(reference, reference.copy())

    assert report["summary"]["overall_status"] == drift.STATUS_STABLE
    assert report["summary"]["features_flagged"] == 0
    assert report["summary"]["features_stable"] == len(FEATURES)
    for item in report["features"]:
        assert item["status"] == drift.STATUS_STABLE
        assert item["psi"] == pytest.approx(0.0, abs=1e-9)
        assert item["ks_pvalue"] == pytest.approx(1.0)


def test_clearly_shifted_distribution_is_flagged():
    reference = _frame(n=2000, seed=1)
    current = reference.copy()
    current["T2M"] = current["T2M"] + 5.0

    report = drift.build_drift_report(reference, current)
    t2m = _feature(report, "T2M")

    assert t2m["status"] == drift.STATUS_SHIFT
    assert t2m["psi"] is not None and t2m["psi"] >= drift.DEFAULT_PSI_ALERT
    assert t2m["ks_pvalue_adjusted"] is not None
    assert t2m["ks_pvalue_adjusted"] < drift.BH_ALPHA
    assert report["summary"]["overall_status"] == drift.STATUS_SHIFT
    assert report["summary"]["features_shift_detected"] >= 1


def test_constant_features_are_handled_without_inventing_psi():
    reference = pd.DataFrame({feature: np.ones(120) for feature in FEATURES})
    identical = drift.build_drift_report(reference, reference.copy())

    assert identical["summary"]["overall_status"] == drift.STATUS_STABLE
    assert _feature(identical, "T2M")["psi"] is None
    assert _feature(identical, "T2M")["ks_statistic"] == pytest.approx(0.0)

    shifted = reference.copy()
    shifted["T2M"] = 2.0
    report = drift.build_drift_report(reference, shifted)
    t2m = _feature(report, "T2M")
    assert t2m["psi"] is None
    assert t2m["status"] == drift.STATUS_POTENTIAL
    assert t2m["ks_pvalue_adjusted"] is not None


def test_missing_feature_is_reported_as_invalid():
    reference = _frame(n=300, seed=2)
    current = reference.drop(columns=["T2M"])

    report = drift.build_drift_report(reference, current)
    t2m = _feature(report, "T2M")

    assert t2m["status"] == drift.STATUS_INVALID
    assert t2m["current_missing_pct"] == pytest.approx(100.0)
    assert t2m["current_n"] == 0
    assert report["summary"]["features_invalid"] == 1
    assert report["summary"]["overall_status"] == drift.STATUS_INSUFFICIENT
    assert "T2M" in report["current"]["validation"]["missing_columns"]


def test_missing_values_and_infinities_are_excluded_not_imputed():
    reference = _frame(n=500, seed=3)
    current = reference.copy()
    current.loc[0:4, "T2M"] = np.nan
    current.loc[5:7, "T2M"] = np.inf

    report = drift.build_drift_report(reference, current)
    t2m = _feature(report, "T2M")

    assert t2m["current_n"] == len(current) - 8
    assert t2m["current_missing_pct"] == pytest.approx(round(100 * 5 / len(current), 4))
    assert t2m["current_invalid_pct"] == pytest.approx(round(100 * 3 / len(current), 4))
    assert report["current"]["validation"]["excluded_rows"] == 8
    assert "T2M" in " ".join(report["current"]["validation"]["row_issues"])


def test_empty_dataset_yields_insufficient_data_not_a_crash():
    reference = _frame(n=200, seed=4)
    current = pd.DataFrame(columns=FEATURES)

    report = drift.build_drift_report(reference, current)

    assert report["summary"]["overall_status"] == drift.STATUS_INSUFFICIENT
    assert report["current"]["validation"]["raw_rows"] == 0
    assert report["summary"]["features_insufficient_data"] == len(FEATURES)
    for item in report["features"]:
        assert item["status"] == drift.STATUS_INSUFFICIENT
        assert item["current_n"] == 0


def test_insufficient_sample_size_is_not_classified_as_stable_or_drift():
    reference = _frame(n=10, seed=5)
    current = reference.copy()

    report = drift.build_drift_report(reference, current)

    assert report["summary"]["overall_status"] == drift.STATUS_INSUFFICIENT
    for item in report["features"]:
        assert item["status"] == drift.STATUS_INSUFFICIENT
        assert "Insufficient sample size" in " ".join(item["reasons"])


def test_psi_tolerates_zero_frequency_bins():
    reference = np.arange(0, 100, dtype=float)
    current = np.arange(0, 40, dtype=float)

    psi, details = drift._safe_psi(reference, current, bins=10)

    assert psi is not None
    assert np.isfinite(psi)
    assert psi >= 0.0
    assert details["method"] == "reference_quantile_bins"
    assert len(details["reference_bin_percents"]) == len(details["current_bin_percents"])
    assert np.isclose(sum(details["current_bin_percents"]), 1.0)


def test_benjamini_hochberg_adjustment_is_correct_and_order_preserving():
    adjusted = drift.benjamini_hochberg([0.01, 0.04, 0.03, 0.2])

    assert adjusted == pytest.approx(
        [0.04, 0.05333333333333334, 0.05333333333333334, 0.2]
    )
    assert drift.benjamini_hochberg([None, 0.01, float("nan")])[0] is None
    assert drift.benjamini_hochberg([None, 0.01, float("nan")])[2] is None
    assert drift.benjamini_hochberg([]) == []


def test_invalid_data_types_become_invalid_not_numeric():
    reference = _frame(n=200, seed=6)
    current = reference.copy()
    current["T2M"] = "not-a-number"

    report = drift.build_drift_report(reference, current)
    t2m = _feature(report, "T2M")

    assert t2m["current_n"] == 0
    assert t2m["current_invalid_pct"] == pytest.approx(100.0)
    assert t2m["status"] == drift.STATUS_INSUFFICIENT
    assert report["summary"]["features_with_missing_or_invalid_data"] >= 1


def test_feature_order_is_preserved_everywhere():
    reference = _frame(n=120, seed=7)
    current = reference.copy()

    validation, numeric = drift.validate_dataset(
        reference, name="reference", feature_names=FEATURES
    )
    report = drift.build_drift_report(reference, current)
    table = drift.feature_results_frame(report)

    assert list(numeric.columns) == FEATURES
    assert list(validation.feature_missing_percent) == FEATURES
    assert report["contract"]["feature_names"] == FEATURES
    assert [item["feature"] for item in report["features"]] == FEATURES
    assert table["feature"].tolist() == FEATURES


def test_reports_are_reproducible_for_the_same_inputs():
    reference = _frame(n=300, seed=8)
    current = reference.copy()
    current["RH2M"] = current["RH2M"] + 0.4

    first = drift.build_drift_report(reference, current)
    second = drift.build_drift_report(reference, current)

    assert first["summary"] == second["summary"]
    assert first["features"] == second["features"]
    assert first["contract"] == second["contract"]


def test_multiple_features_can_have_different_statuses():
    reference = _frame(n=2000, seed=9)
    current = reference.copy()
    current["T2M"] = current["T2M"] + 5.0
    current["RH2M"] = current["RH2M"] + 0.4
    current["WS2M"] = np.nan
    current = current.drop(columns=["PRECTOTCORR"])

    report = drift.build_drift_report(reference, current)

    assert _feature(report, "T2M")["status"] == drift.STATUS_SHIFT
    assert _feature(report, "RH2M")["status"] == drift.STATUS_POTENTIAL
    assert _feature(report, "T2M_MAX")["status"] == drift.STATUS_STABLE
    assert _feature(report, "WS2M")["status"] == drift.STATUS_INSUFFICIENT
    assert _feature(report, "PRECTOTCORR")["status"] == drift.STATUS_INVALID
    assert report["summary"]["overall_status"] == drift.STATUS_SHIFT
    assert report["summary"]["features_flagged"] >= 1


def test_report_serialisation_and_csv_export():
    reference = _frame(n=250, seed=10)
    current = reference.copy()
    current["T2M"] = current["T2M"] + 2.0
    report = drift.build_drift_report(reference, current)

    json_bytes = drift.report_to_json_bytes(report)
    text = json_bytes.decode("utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    parsed = json.loads(text)
    assert parsed["summary"]["features_analyzed"] == len(FEATURES)
    assert len(parsed["features"]) == len(FEATURES)
    assert parsed["contract"]["feature_hash"] == CARD["feature_hash"]

    csv_bytes = drift.report_to_csv_bytes(report)
    table = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(table) == len(FEATURES)
    assert table["feature"].tolist() == FEATURES
    assert {"ks_statistic", "ks_pvalue_adjusted", "psi", "status"} <= set(
        table.columns
    )
    assert all(isinstance(value, str) for value in table["reasons"])


def test_csv_reader_preserves_blanks_and_invalid_tokens():
    frame = _frame(n=6, seed=11)
    frame["T2M"] = frame["T2M"].astype(object)
    frame.loc[0, "T2M"] = ""
    frame.loc[1, "T2M"] = "not-a-number"
    payload = frame.to_csv(index=False).encode("utf-8")

    loaded = drift.read_csv_bytes(payload)
    validation, _ = drift.validate_dataset(
        loaded, name="incoming", feature_names=FEATURES
    )

    assert loaded.loc[0, "T2M"] == ""
    assert validation.feature_missing_percent["T2M"] == pytest.approx(round(100 / 6, 4))
    assert validation.feature_invalid_percent["T2M"] == pytest.approx(round(100 / 6, 4))


def test_csv_reader_rejects_empty_payload():
    with pytest.raises(drift.DriftValidationError):
        drift.read_csv_bytes(b"")


def test_reference_panel_metadata_and_contract():
    reference, meta = drift.load_reference_dataset(split="train")

    assert meta["source_name"] == "fire_panel.parquet"
    assert meta["split"] == "train"
    assert meta["feature_count"] == len(FEATURES)
    assert meta["date_min"] is not None and meta["date_max"] is not None
    assert meta["date_min"] <= meta["date_max"]
    assert list(reference.columns) == FEATURES
    assert len(reference) == meta["rows_before_validation"]
    assert meta["validation"]["is_valid"] is True


def test_compute_drift_report_from_csv_end_to_end(tmp_path):
    reference = _frame(n=300, seed=12)
    reference["date"] = pd.date_range("2019-01-01", periods=len(reference))
    panel_path = tmp_path / "panel.parquet"
    reference.to_parquet(panel_path, index=False)

    current_csv = reference[FEATURES].to_csv(index=False).encode("utf-8")
    report = drift.compute_drift_report_from_csv(
        current_csv,
        current_name="incoming.csv",
        reference_split="train",
        panel_path=panel_path,
    )

    assert report["current"]["source_name"] == "incoming.csv"
    assert report["summary"]["overall_status"] == drift.STATUS_STABLE
    assert report["summary"]["features_analyzed"] == len(FEATURES)
