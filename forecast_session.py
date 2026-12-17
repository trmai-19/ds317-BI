"""Keep the latest forecast available across a reload of the same browser tab."""

from collections import OrderedDict
from re import fullmatch
from threading import RLock

import streamlit as st


BROWSER_STATE = "early_forecast_browser_id"
MAX_RECENT_RESULTS = 12

_browser_id = st.components.v2.component(
    "forecast_browser_id",
    js="""
    export default function({setStateValue}) {
        const storageKey = "ds317.forecast.session.v1";
        let token = null;
        try {
            token = sessionStorage.getItem(storageKey);
        } catch (_) {}
        if (!token || !/^[0-9a-f]{64}$/.test(token)) {
            const bytes = crypto.getRandomValues(new Uint8Array(32));
            token = Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
            try {
                sessionStorage.setItem(storageKey, token);
            } catch (_) {}
        }
        setStateValue("token", token);
    }
    """,
)


def browser_ready():
    if st.session_state.get(BROWSER_STATE):
        return True
    state = _browser_id(key="forecast_browser_session", default={"token": ""}, on_token_change=lambda: None)
    token = state.get("token")
    if not isinstance(token, str) or not fullmatch(r"[0-9a-f]{64}", token):
        return False
    st.session_state[BROWSER_STATE] = token
    return True


@st.cache_resource(show_spinner=False)
def _recent_results():
    return OrderedDict(), RLock()


def recover_forecast():
    token = st.session_state.get(BROWSER_STATE)
    if token is None:
        return None
    results, lock = _recent_results()
    with lock:
        result = results.get(token)
        if result is not None:
            results.move_to_end(token)
        return result


def remember_forecast(result):
    token = st.session_state.get(BROWSER_STATE)
    if token is None:
        return
    results, lock = _recent_results()
    with lock:
        results[token] = result
        results.move_to_end(token)
        while len(results) > MAX_RECENT_RESULTS:
            results.popitem(last=False)


def forget_forecast():
    token = st.session_state.get(BROWSER_STATE)
    if token is None:
        return
    results, lock = _recent_results()
    with lock:
        results.pop(token, None)
