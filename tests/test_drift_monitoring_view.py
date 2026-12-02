"""AppTest coverage for the drift-monitoring page, uploads and navigation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import data_drift  # noqa: E402

APP_PATH = ROOT / "app.py"


@pytest.fixture(scope="module")
def reference_sample() -> pd.DataFrame:
    reference, _meta = data_drift.load_reference_dataset()
    return reference.dropna().sample(n=500, random_state=7).reset_index(drop=True)


@pytest.fixture(scope="module")
def valid_csv(reference_sample: pd.DataFrame) -> bytes:
    return reference_sample.to_csv(index=False).encode("utf-8")


def _open_page() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=300)
    app.session_state["app_level"] = "drift_monitoring"
    app.run()
    assert not app.exception, app.exception
    return app


def _frame_with(app: AppTest, columns: set[str]) -> pd.DataFrame:
    for table in app.dataframe:
        if columns <= set(table.value.columns):
            return table.value
    raise AssertionError(f"No dataframe with columns {columns} found")


def _frames_with(app: AppTest, columns: set[str]) -> list[pd.DataFrame]:
    return [
        table.value for table in app.dataframe if columns <= set(table.value.columns)
    ]


def _rendered_text(app: AppTest) -> str:
    return " ".join(
        item.value
        for group in (app.markdown, app.html, app.caption, app.info, app.error)
        for item in group
    )


def test_page_renders_reference_information_and_uploader():
    app = _open_page()

    assert len(app.file_uploader) == 1
    assert len(app.dataframe) == 1
    assert len(app.metric) == 0
    assert len(app.download_button) == 0
    assert len(app.get("plotly_chart")) == 0

    rendered = _rendered_text(app)
    assert "Monitoring de dérive des données" in rendered
    assert "Jeu de référence et données entrantes" in rendered
    assert "ne prouve pas" in rendered
    assert "fire_panel.parquet" in rendered


def test_valid_upload_renders_overview_table_chart_and_exports(valid_csv):
    app = _open_page()
    app.file_uploader(key="drift_csv_uploader").upload("incoming.csv", valid_csv)
    app.run()

    assert not app.exception, app.exception
    assert len(app.metric) == 5
    assert len(app.get("plotly_chart")) == 1
    assert len(app.dataframe) >= 3
    assert len(app.download_button) == 2
    assert {button.key for button in app.download_button} == {
        "drift_download_csv",
        "drift_download_json",
    }

    feature_table = _frame_with(app, {"Variable", "n réf.", "n entrant", "PSI", "Statut"})
    assert len(feature_table) == len(data_drift.expected_feature_names())
    assert set(feature_table["Statut"]) <= {
        data_drift.STATUS_STABLE,
        data_drift.STATUS_POTENTIAL,
        data_drift.STATUS_SHIFT,
        data_drift.STATUS_INSUFFICIENT,
        data_drift.STATUS_INVALID,
    }

    rendered = _rendered_text(app)
    assert "Rapport de monitoring" in rendered
    assert "Variables affectées" in rendered
    assert "Lecture statistique" in rendered
    assert "Lecture pratique" in rendered
    assert "Limites, hypothèses et définitions" in [item.label for item in app.expander]


def test_status_filter_and_feature_search_are_wired(valid_csv):
    app = _open_page()
    app.file_uploader(key="drift_csv_uploader").upload("incoming.csv", valid_csv)
    app.run()

    app.multiselect(key="drift_status_filter").set_value([data_drift.STATUS_STABLE]).run()
    assert not app.exception, app.exception
    stable_only = _frame_with(app, {"Variable", "Statut"})
    assert set(stable_only["Statut"]) <= {data_drift.STATUS_STABLE}

    app.text_input(key="drift_feature_search").set_value("T2M").run()
    assert not app.exception, app.exception
    searched = _frame_with(app, {"Variable", "Statut"})
    assert not searched.empty
    assert all("T2M" in name for name in searched["Variable"])


def test_missing_required_column_is_reported_in_the_table(reference_sample):
    app = _open_page()
    payload = reference_sample.drop(columns=["T2M"]).to_csv(index=False).encode("utf-8")
    app.file_uploader(key="drift_csv_uploader").upload("missing.csv", payload)
    app.run()

    assert not app.exception, app.exception
    summaries = pd.concat(
        _frames_with(app, {"jeu de données", "colonnes manquantes", "validation"}),
        ignore_index=True,
    )
    incoming = summaries[summaries["jeu de données"] != "Référence historique"].iloc[0]
    assert "missing.csv" in str(incoming["jeu de données"])
    assert "T2M" in incoming["colonnes manquantes"]
    assert incoming["validation"] == "Invalide"

    feature_table = _frame_with(app, {"Variable", "Statut"})
    t2m = feature_table[feature_table["Variable"] == "T2M"].iloc[0]
    assert t2m["Statut"] == data_drift.STATUS_INVALID


def test_empty_csv_shows_a_read_error():
    app = _open_page()
    app.file_uploader(key="drift_csv_uploader").upload("empty.csv", b"")
    app.run()

    assert not app.exception, app.exception
    assert any("Lecture CSV impossible" in error.value for error in app.error)
    assert len(app.download_button) == 0


def test_navigation_from_landing_and_cockpit_into_drift_and_back():
    landing = AppTest.from_file(str(APP_PATH), default_timeout=300)
    landing.run()
    landing.button(key="btn_explore_drift_monitoring").click().run()

    assert not landing.exception, landing.exception
    assert landing.session_state["app_level"] == "drift_monitoring"
    assert len(landing.file_uploader) == 1

    landing.button(key="drift_back_to_dashboard").click().run()
    assert not landing.exception, landing.exception
    assert landing.session_state["app_level"] == "dashboard"

    cockpit = AppTest.from_file(str(APP_PATH), default_timeout=300)
    cockpit.session_state["app_level"] = "dashboard"
    cockpit.run()
    assert not cockpit.exception, cockpit.exception
    cockpit.button(key="btn_open_drift_monitoring").click().run()

    assert not cockpit.exception, cockpit.exception
    assert cockpit.session_state["app_level"] == "drift_monitoring"

    cockpit.button(key="drift_back_to_landing").click().run()
    assert not cockpit.exception, cockpit.exception
    assert cockpit.session_state["app_level"] == "landing"
