"""Model-monitoring page — FireWatch AI UI V2.

Thin navigation wrapper around
``dashboard.drift_monitoring_view.render_drift_monitoring_view``.  It is
reachable from the existing landing page and cockpit and never replaces the
satellite cockpit, the EDA page or the statistical-validation page.
"""

from __future__ import annotations

import streamlit as st

from dashboard.drift_monitoring_view import render_drift_monitoring_view


def render_page() -> None:
    """Render the drift-monitoring section with navigation back to existing views."""
    col_nav, col_spacer = st.columns([1.6, 4])
    with col_nav:
        if st.button("← Retour au cockpit", key="drift_back_to_dashboard"):
            st.session_state["app_level"] = "dashboard"
            st.rerun()
        if st.button("← Accueil", key="drift_back_to_landing"):
            st.session_state["app_level"] = "landing"
            st.rerun()

    render_drift_monitoring_view()
