"""
mode_toggle.py
==============
Light/Heavy mode toggle widget.

Honours app defaults from Streamlit secrets or environment variables.
"""

import os

import streamlit as st

from data_loader import light_mode_enabled


def resolve_light_mode(key_prefix: str = "") -> bool:
    """Render the performance-mode toggle and return whether light mode is enabled."""
    # Default to full mode for local runs unless overridden by config.
    default_light_mode = light_mode_enabled(default=False)
    override_key = f"{key_prefix}light_mode_override"
    unlocked_key = f"{key_prefix}heavy_mode_unlocked"
    toggle_key = f"{key_prefix}light_mode_toggle"

    if st.session_state.get(override_key):
        default_light_mode = True

    try:
        secret_password = st.secrets.get("heavy_password", None)
    except Exception:
        secret_password = None
    heavy_password = os.getenv("MOVIE_APP_HEAVY_PASSWORD") or secret_password

    with st.sidebar:
        if st.session_state.get(override_key):
            st.info("Heavy mode was temporarily disabled after a loading issue.")
            if st.button("Retry heavy mode", key=f"{key_prefix}retry_heavy_mode"):
                st.session_state[override_key] = False
                st.rerun()

        light_mode = st.toggle(
            "Enable Lite performance mode",
            value=default_light_mode,
            key=toggle_key,
            help=(
                "ON: lower memory usage, disables heavy collaborative models. "
                "OFF: full recommendation features (higher memory usage)."
            ),
        )

        if light_mode:
            st.caption("Current mode: Lite (memory saver)")
        else:
            st.caption("Current mode: Full (all models)")

        if light_mode:
            st.session_state[unlocked_key] = False
            return True

        if not heavy_password:
            st.session_state[unlocked_key] = True
            return False

        password = st.text_input(
            "Heavy mode password",
            type="password",
            key=f"{key_prefix}heavy_password",
        )
        if password == heavy_password:
            st.session_state[unlocked_key] = True
            return False

        st.session_state[unlocked_key] = False
        st.warning("Heavy mode is locked.")
        return True
