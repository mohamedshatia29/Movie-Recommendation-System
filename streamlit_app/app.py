"""
app.py
======
Main entry point for the Movie Recommendation Streamlit application.

Run with:
    streamlit run streamlit_app/app.py
"""

import streamlit as st

st.set_page_config(
    page_icon="🎬",
    page_title="Movie Recommendation System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* Global font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Smooth transitions */
    .stButton > button {
        transition: all 0.3s ease;
        border-radius: 8px;
        font-weight: 500;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Primary button styling */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        color: white;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.2);
        padding: 15px;
        border-radius: 10px;
    }
    
    /* Selectbox */
    .stSelectbox [data-baseweb="select"] {
        border-radius: 8px;
    }
    
    /* Hide Streamlit branding */
    footer {visibility: hidden;}
    
    /* Attribution */
    .tmdb-attribution {
        text-align: center;
        padding: 10px;
        font-size: 0.75em;
        color: rgba(255,255,255,0.4);
    }
</style>
""", unsafe_allow_html=True)

pg = st.navigation([
    st.Page(
        "./pages/1_Overview.py",
        title="Home",
        icon=":material/home:",
        url_path="Overview",
        default=True,
    ),
    st.Page(
        "./pages/2_Recommendations.py",
        title="Recommender",
        icon=":material/movie:",
        url_path="Recommendations",
        default=False,
    ),
    st.Page(
        "./pages/3_Analytics.py",
        title="Analytics",
        url_path="Analytics",
        icon=":material/analytics:",
        default=False,
    ),
    st.Page(
        "./pages/4_Model_Comparison.py",
        title="Model Comparison",
        url_path="Compare",
        icon=":material/compare:",
        default=False,
    ),
    st.Page(
        "./pages/5_AI_Insights.py",
        title="AI Insights",
        url_path="AI",
        icon=":material/psychology:",
        default=False,
    ),
])

pg.run()
