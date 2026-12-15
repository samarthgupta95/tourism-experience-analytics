"""Sidebar filters. Year, visitor continent and visit mode are global; each page adds its own below them."""
import streamlit as st

from utils import data as D


def _clear():
    st.session_state["g_year"] = D.ALL_YEARS
    st.session_state["g_continent"] = D.ALL_CONT
    st.session_state["g_mode"] = D.ALL_MODES


def global_filters():
    st.sidebar.markdown("#### Filters")
    st.sidebar.selectbox("Year", [D.ALL_YEARS] + D.years(), key="g_year",
                         help="Used on the Explore, Attractions and Visitors pages. 2020 to 2022 have very few visits.")
    st.sidebar.selectbox("Visitor continent", [D.ALL_CONT] + D.continents(), key="g_continent")
    st.sidebar.selectbox("Visit mode", [D.ALL_MODES] + D.MODE_ORDER, key="g_mode")
    st.sidebar.button("Clear all filters", on_click=_clear, width="stretch")


def get_global():
    return (st.session_state.get("g_year", D.ALL_YEARS), st.session_state.get("g_continent", D.ALL_CONT),
            st.session_state.get("g_mode", D.ALL_MODES))


def page_filters_header(text="Page options"):
    st.sidebar.divider()
    st.sidebar.markdown(f"#### {text}")


def scope_chips():
    year, cont, mode = get_global()
    return [D.period_label(year), cont, mode]
