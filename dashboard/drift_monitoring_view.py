"""Streamlit view for production-model data drift monitoring.

Pure drift calculations live in ``src/data_drift.py``.  This module only owns
widgets, Plotly figures, narrative text and report exports.  It never retrains
or modifies the production model and never writes to the reference dataset.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
for candidate in (str(SRC_DIR), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import data_drift  # noqa: E402
from dashboard.config import COLORS  # noqa: E402
from dashboard.model_loader import load_model  # noqa: E402

_STATUS_COLORS = {
    data_drift.STATUS_STABLE: "#15803D",
    data_drift.STATUS_POTENTIAL: "#D97706",
    data_drift.STATUS_SHIFT: "#DC2626",
    data_drift.STATUS_INSUFFICIENT: "#64748B",
    data_drift.STATUS_INVALID: "#7C3AED",
}

_SPLIT_LABELS = {
    "train": "Entraînement (2018–2020) — défaut",
    "train_val": "Entraînement + calibration (2018–2021)",
    "full_panel": "Panel historique complet (2018–2024)",
}


@st.cache_data(show_spinner="Chargement du jeu de référence…")
def _load_reference(split: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    return data_drift.load_reference_dataset(split=split)


def _fmt_pct(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not pd.notna(number):
        return "—"
    return f"{number:.2f}%"


def _fmt_num(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not pd.notna(number):
        return "—"
    return f"{number:.{digits}f}"


def _fmt_p(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not pd.notna(number):
        return "—"
    if number == 0.0:
        return "< 1e-300"
    if number < 0.001:
        return f"{number:.2e}"
    return f"{number:.4f}"


def _status_badge(status: str) -> str:
    color = _STATUS_COLORS.get(status, COLORS["text_muted"])
    return (
        f"<span style='display:inline-block;padding:2px 10px;border-radius:999px;"
        f"background:{color}22;color:{color};font-weight:700;font-size:0.78rem;'>"
        f"{status}</span>"
    )


def _dataset_summary_frame(
    name: str, meta: dict[str, Any], validation: dict[str, Any]
) -> pd.DataFrame:
    missing = validation.get("missing_columns") or []
    extra = validation.get("extra_columns") or []
    return pd.DataFrame(
        [
            {
                "jeu de données": name,
                "lignes brutes": validation.get("raw_rows"),
                "lignes valides (cas complets)": validation.get("valid_rows"),
                "lignes exclues": validation.get("excluded_rows"),
                "date min": meta.get("date_min") or validation.get("date_min") or "—",
                "date max": meta.get("date_max") or validation.get("date_max") or "—",
                "colonnes manquantes": ", ".join(missing) if missing else "—",
                "colonnes supplémentaires": ", ".join(extra[:6]) + ("…" if len(extra) > 6 else "")
                if extra
                else "—",
                "validation": "Valide" if validation.get("is_valid") else "Invalide",
            }
        ]
    )


def _render_header() -> None:
    st.html(
        """
        <div style="margin-bottom: 12px;">
            <div style="font-size: 1.5rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">
                📡 Monitoring de dérive des données
            </div>
            <div style="font-size: 0.9rem; color: #475569; margin-top: 4px;">
                Compare la distribution de référence historique aux observations entrantes
                sur les 20 variables du modèle de production.
            </div>
        </div>
        """
    )
    st.info(
        "**Périmètre** — la dérive des données signale un changement de distribution des entrées. "
        "Elle **ne prouve pas** une baisse de performance du modèle. La dérive conceptuelle et la "
        "dégradation des performances nécessitent des labels terrain fiables. "
        "Aucun réentraînement ni changement de prédiction n'est déclenché par cette page."
    )


def _render_reference_section(split: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    ref_df, ref_meta = _load_reference(split)
    validation = ref_meta.get("validation", {})
    st.markdown("### A. Jeu de référence et données entrantes")
    st.dataframe(
        _dataset_summary_frame("Référence historique", ref_meta, validation),
        hide_index=True,
        width="stretch",
    )
    with st.expander("Détails et provenance du jeu de référence", expanded=False):
        st.markdown(f"**Source :** `{ref_meta.get('source_path')}`")
        st.markdown(f"**Description :** {ref_meta.get('source_description')}")
        st.markdown(f"**Critère de sélection :** {ref_meta.get('selection_criteria')}")
        st.markdown(
            f"**Période couverte :** {ref_meta.get('date_min', '—')} → "
            f"{ref_meta.get('date_max', '—')}"
        )
        st.markdown(
            "**Contrat :** 20 variables du modèle de production, ordre et hash issus de "
            "`models/model_card.json`. Aucune valeur n'est imputée : les cellules "
            "manquantes, non numériques ou non finies sont exclues et comptées par variable."
        )
        st.caption(
            "Le panel historique est un artefact du projet (NASA POWER + NASA FIRMS). "
            "Il ne garantit pas que la distribution de production future sera identique."
        )
    return ref_df, ref_meta


def _render_current_upload() -> tuple[pd.DataFrame | None, dict[str, Any] | None, str | None]:
    uploaded = st.file_uploader(
        "Importer un CSV de données entrantes",
        type=["csv"],
        key="drift_csv_uploader",
        help=(
            "Le CSV doit contenir les 20 variables du modèle. Les unités doivent être "
            "identiques au panel de référence. Les lignes invalides sont exclues et rapportées."
        ),
    )
    if uploaded is None:
        st.caption(
            "Importez un CSV pour lancer la comparaison. Les colonnes doivent couvrir les "
            "20 variables du modèle ; les dates sont optionnelles mais utiles au diagnostic."
        )
        return None, None, None
    try:
        current_df = data_drift.read_csv_bytes(uploaded.getvalue())
    except Exception as exc:  # noqa: BLE001
        st.error(f"Lecture CSV impossible : {exc}")
        return None, None, None
    meta = data_drift.current_metadata_from_upload(uploaded.name, current_df)
    return current_df, meta, uploaded.name


def _overall_status_block(report: dict[str, Any]) -> None:
    summary = report["summary"]
    status = summary["overall_status"]
    color = _STATUS_COLORS.get(status, COLORS["text_muted"])
    st.html(
        f"""
        <div style="padding:14px 16px;border:1px solid {color}55;background:{color}10;border-radius:10px;margin:8px 0;">
            <div style="font-size:0.78rem;color:#475569;font-weight:700;text-transform:uppercase;">Statut global</div>
            <div style="font-size:1.25rem;font-weight:800;color:{color};">{status}</div>
            <div style="font-size:0.85rem;color:#334155;">
                Le statut résume des signaux par variable. Ce n'est pas un score de fiabilité du modèle
                et il ne mesure pas la qualité des prédictions.
            </div>
        </div>
        """
    )
    columns = st.columns(5)
    columns[0].metric("Variables analysées", summary["features_analyzed"])
    columns[1].metric("Variables signalées", summary["features_flagged"])
    columns[2].metric("Shift marqué", summary["features_shift_detected"])
    columns[3].metric(
        "Données insuffisantes / invalides",
        summary["features_insufficient_data"] + summary["features_invalid"],
    )
    columns[4].metric(
        "Significatives (BH)",
        summary["features_statistically_significant"],
        help="Tests KS significatifs après correction Benjamini-Hochberg. La significativité "
        "statistique ne mesure pas l'ampleur pratique du changement.",
    )


def _format_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in [
        "reference_missing_pct",
        "current_missing_pct",
        "reference_invalid_pct",
        "current_invalid_pct",
    ]:
        if column in display.columns:
            display[column] = display[column].map(_fmt_pct)
    for column in ["ks_statistic", "psi", "js_divergence"]:
        if column in display.columns:
            display[column] = display[column].map(lambda value: _fmt_num(value, 4))
    for column in ["ks_pvalue", "ks_pvalue_adjusted"]:
        if column in display.columns:
            display[column] = display[column].map(_fmt_p)
    return display


def _feature_table(report: dict[str, Any]) -> None:
    st.markdown("### C. Détail par variable")
    frame = data_drift.feature_results_frame(report)

    col_filter, col_search, col_sort = st.columns([2.0, 1.6, 1.4])
    with col_filter:
        status_filter = st.multiselect(
            "Filtrer par statut",
            options=[
                data_drift.STATUS_SHIFT,
                data_drift.STATUS_POTENTIAL,
                data_drift.STATUS_STABLE,
                data_drift.STATUS_INSUFFICIENT,
                data_drift.STATUS_INVALID,
            ],
            default=[
                data_drift.STATUS_SHIFT,
                data_drift.STATUS_POTENTIAL,
                data_drift.STATUS_STABLE,
                data_drift.STATUS_INSUFFICIENT,
                data_drift.STATUS_INVALID,
            ],
            key="drift_status_filter",
        )
    with col_search:
        search = st.text_input(
            "Rechercher une variable",
            value="",
            key="drift_feature_search",
            placeholder="ex. T2M, rhmin_14d…",
        )
    with col_sort:
        sort_key = st.selectbox(
            "Trier par",
            options=["feature", "psi", "ks_pvalue_adjusted", "ks_statistic"],
            format_func={
                "feature": "Nom de variable",
                "psi": "PSI décroissant",
                "ks_pvalue_adjusted": "p-value ajustée croissante",
                "ks_statistic": "Statistique KS décroissante",
            }.get,
            key="drift_sort_key",
        )

    filtered = frame[frame["status"].isin(status_filter)] if status_filter else frame.iloc[0:0]
    if search.strip():
        filtered = filtered[
            filtered["feature"].str.contains(search.strip(), case=False, na=False)
        ]
    if sort_key == "feature":
        filtered = filtered.sort_values("feature", kind="stable")
    elif sort_key == "psi":
        filtered = filtered.sort_values("psi", ascending=False, na_position="last")
    elif sort_key == "ks_pvalue_adjusted":
        filtered = filtered.sort_values(
            "ks_pvalue_adjusted", ascending=True, na_position="last"
        )
    else:
        filtered = filtered.sort_values(
            "ks_statistic", ascending=False, na_position="last"
        )

    display = _format_feature_frame(filtered).rename(
        columns={
            "feature": "Variable",
            "reference_n": "n réf.",
            "current_n": "n entrant",
            "reference_missing_pct": "% manquant réf.",
            "current_missing_pct": "% manquant entrant",
            "reference_invalid_pct": "% invalide réf.",
            "current_invalid_pct": "% invalide entrant",
            "ks_statistic": "KS",
            "ks_pvalue": "p-value KS",
            "ks_pvalue_adjusted": "p-value ajustée (BH)",
            "psi": "PSI",
            "js_divergence": "JS",
            "status": "Statut",
            "reasons": "Diagnostic",
        }
    )
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption(
        "Le tableau est triable en cliquant sur les en-têtes et filtrable par statut, "
        "variable ou métrique. « n » est le nombre de valeurs valides utilisées pour la variable."
    )


def _distribution_chart(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, feature: str
) -> go.Figure:
    ref = (
        pd.to_numeric(ref_df[feature], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        if feature in ref_df.columns
        else pd.Series(dtype=float)
    )
    cur = (
        pd.to_numeric(cur_df[feature], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        if feature in cur_df.columns
        else pd.Series(dtype=float)
    )

    fig = go.Figure()
    if ref.empty and cur.empty:
        fig.add_annotation(
            text="Aucune donnée valide pour cette variable",
            showarrow=False,
        )
        fig.update_layout(height=340, template="plotly_white")
        return fig

    combined = pd.concat([ref, cur], ignore_index=True)
    if combined.nunique() <= 1:
        value = float(combined.iloc[0]) if not combined.empty else 0.0
        edges = np.array([value - 0.5, value + 0.5], dtype=float)
    else:
        quantiles = np.linspace(0.0, 1.0, 31)
        edges = np.unique(np.quantile(combined.to_numpy(dtype=float), quantiles))
        if len(edges) < 2:
            edges = np.array(
                [float(combined.min()) - 0.5, float(combined.max()) + 0.5],
                dtype=float,
            )
    size = max((float(edges[-1]) - float(edges[0])) / 30.0, 1e-9)
    bin_config = dict(
        start=float(edges[0]),
        end=float(edges[-1]),
        size=size,
    )

    fig.add_trace(
        go.Histogram(
            x=ref,
            name=f"Référence (n={len(ref)})",
            opacity=0.60,
            marker_color=COLORS["brand_primary"],
            xbins=bin_config,
            histnorm="probability density",
            hovertemplate="Référence<br>Valeur=%{x}<br>Densité=%{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=cur,
            name=f"Données entrantes (n={len(cur)})",
            opacity=0.55,
            marker_color=COLORS["risk_high"],
            xbins=bin_config,
            histnorm="probability density",
            hovertemplate="Entrant<br>Valeur=%{x}<br>Densité=%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="overlay",
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=20, t=40, b=40),
        title=dict(text=f"<b>Distribution — {feature}</b>", x=0, xanchor="left"),
        xaxis_title=feature,
        yaxis_title="Densité de probabilité",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
        ),
    )
    return fig


def _distribution_section(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    report: dict[str, Any],
    features: list[str],
) -> None:
    st.markdown("### D. Comparaison de distributions")
    feature = st.selectbox(
        "Variable à inspecter",
        options=features,
        key="drift_feature_select",
    )
    st.plotly_chart(
        _distribution_chart(ref_df, cur_df, feature),
        width="stretch",
    )
    row = data_drift.feature_results_frame(report)
    selected = row[row["feature"] == feature]
    if not selected.empty:
        item = selected.iloc[0].to_dict()
        st.caption(
            f"Statut : **{item.get('status')}** | "
            f"n réf.={item.get('reference_n')} | n entrant={item.get('current_n')} | "
            f"KS={_fmt_num(item.get('ks_statistic'))} | "
            f"p(BH)={_fmt_p(item.get('ks_pvalue_adjusted'))} | "
            f"PSI={_fmt_num(item.get('psi'))} | JS={_fmt_num(item.get('js_divergence'))}. "
            "Un écart statistiquement significatif n'implique pas nécessairement un écart "
            "pratiquement important."
        )


def _render_report_exports(report: dict[str, Any]) -> None:
    st.markdown("### E. Rapport de monitoring")
    summary = report["summary"]
    flagged = [
        item
        for item in report["features"]
        if item.get("status") in {data_drift.STATUS_POTENTIAL, data_drift.STATUS_SHIFT}
    ]
    st.markdown(
        f"**Synthèse.** Statut global : **{summary['overall_status']}**. "
        f"{summary['features_flagged']} variable(s) signalée(s) sur "
        f"{summary['features_analyzed']}. Une dérive détectée indique un changement "
        "de distribution des entrées, pas une baisse prouvée des performances."
    )
    if flagged:
        st.markdown(
            "**Variables affectées :** "
            + ", ".join(
                f"`{item['feature']}` ({item['status']})" for item in flagged
            )
        )
    else:
        st.markdown(
            "**Variables affectées :** aucune au-dessus des seuils configurés."
        )

    st.markdown(
        "**Lecture statistique.** Le test KS compare les fonctions de répartition "
        "empiriques ; les p-values sont corrigées par Benjamini-Hochberg pour limiter "
        "les faux positifs liés aux 20 tests simultanés. Avec de grands échantillons, "
        "des écarts très faibles peuvent devenir significatifs."
    )
    st.markdown(
        "**Lecture pratique.** Le PSI mesure l'ampleur de l'écart sur des bins dérivés "
        "de la référence. Les seuils 0,1 et 0,25 sont des heuristiques configurables, "
        "pas des lois statistiques. Le JS est fourni comme indicateur de forme "
        "complémentaire."
    )
    st.markdown(
        "**Actions recommandées.** Vérifier la qualité et la provenance de la source "
        "entrante, confirmer les unités et plages des variables, comparer les périodes "
        "et contextes, puis examiner la performance sur des labels récents avant toute "
        "décision de réentraînement. Aucun réentraînement ni changement de prédiction "
        "n'est effectué automatiquement."
    )

    with st.expander("Limites, hypothèses et définitions", expanded=False):
        for item in report.get("limitations", []):
            st.markdown(f"- {item}")
        st.caption(
            f"Seuils PSI : warning={summary['psi_warning']}, alert={summary['psi_alert']} "
            f"(heuristiques). Alpha BH={summary['alpha']}. Bins PSI/JS="
            f"{summary['psi_bins']} quantiles de référence. Taille minimale par variable="
            f"{summary['min_sample_size']}."
        )

    col_csv, col_json = st.columns(2)
    with col_csv:
        st.download_button(
            "Télécharger le tableau des variables (CSV)",
            data=data_drift.report_to_csv_bytes(report),
            file_name="firewatch_drift_report.csv",
            mime="text/csv",
            key="drift_download_csv",
            width="stretch",
        )
    with col_json:
        st.download_button(
            "Télécharger le rapport complet (JSON)",
            data=data_drift.report_to_json_bytes(report),
            file_name="firewatch_drift_report.json",
            mime="application/json",
            key="drift_download_json",
            width="stretch",
        )


def render_drift_monitoring_view() -> None:
    """Render the complete drift-monitoring page."""
    _render_header()
    bundle = load_model()
    if bundle.status != "REAL" or bundle.card is None:
        st.error(
            "Modèle de production indisponible : le monitoring de dérive nécessite le "
            f"contrat du modèle. {bundle.error or ''}"
        )
        return
    features = data_drift.expected_feature_names(bundle.card)

    with st.sidebar:
        st.markdown("### Monitoring de dérive")
        split = st.selectbox(
            "Référence historique",
            options=list(data_drift.REFERENCE_SPLIT_CHOICES),
            index=0,
            format_func=lambda value: _SPLIT_LABELS.get(value, value),
            key="drift_reference_split",
        )
        psi_warning = st.number_input(
            "Seuil PSI warning",
            min_value=0.0,
            max_value=1.0,
            value=float(data_drift.DEFAULT_PSI_WARNING),
            step=0.01,
            key="drift_psi_warning",
        )
        psi_alert = st.number_input(
            "Seuil PSI alert",
            min_value=0.0,
            max_value=2.0,
            value=float(data_drift.DEFAULT_PSI_ALERT),
            step=0.01,
            key="drift_psi_alert",
        )
        alpha = st.number_input(
            "Alpha BH (KS)",
            min_value=0.0001,
            max_value=0.5,
            value=float(data_drift.BH_ALPHA),
            step=0.01,
            format="%.4f",
            key="drift_alpha",
        )

    try:
        ref_df, ref_meta = _render_reference_section(split)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Impossible de charger le jeu de référence : {exc}")
        return

    current_df, current_meta, current_name = _render_current_upload()
    if current_df is None or current_meta is None:
        return

    cur_validation, cur_numeric = data_drift.validate_dataset(
        current_df, name="current", feature_names=features
    )
    st.dataframe(
        _dataset_summary_frame(
            current_name or "Données entrantes",
            current_meta,
            cur_validation.__dict__,
        ),
        hide_index=True,
        width="stretch",
    )
    if cur_validation.row_issues:
        with st.expander(
            "Problèmes de validation (données entrantes)",
            expanded=not cur_validation.is_valid,
        ):
            for issue in cur_validation.row_issues[:200]:
                st.caption(f"- {issue}")
            if len(cur_validation.row_issues) > 200:
                st.caption(
                    f"… {len(cur_validation.row_issues) - 200} autres lignes de diagnostic."
                )

    st.caption(
        "**Conditions de comparaison :** mêmes 20 variables, mêmes unités, ordre du "
        "contrat de production. Les valeurs manquantes, non numériques ou infinies ne "
        "sont jamais imputées ; elles sont exclues par variable et comptées."
    )

    if psi_alert < psi_warning:
        st.warning(
            "Le seuil PSI alert est inférieur au warning ; les statuts peuvent être "
            "moins lisibles."
        )

    with st.spinner("Calcul des métriques de dérive…"):
        report = data_drift.build_drift_report(
            ref_df,
            current_df,
            reference_meta=ref_meta,
            current_meta=current_meta,
            feature_names=features,
            psi_warning=float(psi_warning),
            psi_alert=float(psi_alert),
            alpha=float(alpha),
        )

    st.markdown("### B. Vue d'ensemble")
    _overall_status_block(report)
    _feature_table(report)
    _distribution_section(ref_df, cur_numeric, report, features)
    _render_report_exports(report)
