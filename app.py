"""Tourism Experience Analytics: entry point and navigation."""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="Tourism Experience Analytics", page_icon=str(ASSETS / "favicon.png"),
                   layout="wide", initial_sidebar_state="expanded")

from utils import filters as F  # noqa: E402  (after set_page_config on purpose)
from utils import theme as T  # noqa: E402

st.logo(str(ASSETS / "logo_pill.png"), icon_image=str(ASSETS / "favicon.png"), size="large")
T.setup()

pages = [
    st.Page("views/1_Explore_Data.py", title="Explore Data", url_path="explore", icon=":material/public:", default=True),
    st.Page("views/2_Attractions.py", title="Attractions", url_path="attractions", icon=":material/place:"),
    st.Page("views/3_Visitors_and_Visit_Modes.py", title="Visitors and Visit Modes", url_path="visitors", icon=":material/groups:"),
    st.Page("views/4_Predict_Visit_Mode.py", title="Predict Visit Mode", url_path="predict", icon=":material/psychology:"),
    st.Page("views/5_Recommendations.py", title="Recommendations", url_path="recommend", icon=":material/travel_explore:"),
    st.Page("views/6_Model_Performance.py", title="Model Performance", url_path="models", icon=":material/monitoring:"),
    st.Page("views/7_Findings_and_Recommendations.py", title="Findings and Recommendations", url_path="findings", icon=":material/lightbulb:"),
]
nav = st.navigation(pages)
F.global_filters()
nav.run()
