
import streamlit as st

# ============================================================
# ML Workbench | UI shell
# This file contains presentation and navigation only.
# Existing model files, preprocessing, and ML pipelines are untouched.
# ============================================================

st.set_page_config(
    page_title="AskAgri",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Centralized design tokens: Deep Navy / Indigo / Cyan / Slate.
st.markdown(
    """
    <style>
    :root {
        --bg: #080D1A;
        --bg-elevated: #0D1425;
        --sidebar: #0A1020;
        --surface: #111B2E;
        --surface-hover: #17243A;
        --border: #24324A;
        --text: #E8EEF9;
        --muted: #91A0B8;
        --indigo: #6366F1;
        --indigo-hover: #818CF8;
        --cyan: #22D3EE;
        --cyan-soft: rgba(34, 211, 238, .12);
        --shadow: 0 12px 32px rgba(0, 0, 0, .22);
    }

    /* App canvas and base typography */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--bg) !important;
        color: var(--text) !important;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(8, 13, 26, .82); }
    [data-testid="stToolbar"] { right: 1rem; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stAppViewContainer"] > .main { background: var(--bg); }
    .main .block-container {
        max-width: 1440px;
        padding: 2.8rem 3.2rem 3.5rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1222 0%, #080E1B 100%) !important;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.65rem 1rem 2rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
    .brand-wrap {
        display: flex; align-items: center; gap: 12px;
        padding: 8px 8px 25px; margin-bottom: 22px;
        border-bottom: 1px solid rgba(145, 160, 184, .16);
    }
    .brand-mark {
        display: grid; place-items: center; width: 44px; height: 44px;
        border-radius: 14px; color: #071322; font-size: 23px;
        background: linear-gradient(135deg, var(--cyan), #818CF8);
        box-shadow: 0 7px 22px rgba(34, 211, 238, .16);
    }
    .brand-title { color: var(--text); font-size: 19px; font-weight: 750; letter-spacing: -.5px; }
    .brand-caption { color: #71819B; font-size: 9px; font-weight: 700; letter-spacing: 1.55px; margin-top: 3px; }
    .sidebar-eyebrow {
        color: #71819B; font-size: 10px; font-weight: 750;
        letter-spacing: 1.7px; padding: 0 10px 10px;
    }

    /* Navigation radio group */
    [data-testid="stSidebar"] div[role="radiogroup"] { gap: 7px; }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background: transparent; border: 1px solid transparent;
        border-radius: 11px; padding: 11px 12px; min-height: 44px;
        transition: background .18s ease, border-color .18s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(99, 102, 241, .10); border-color: rgba(99, 102, 241, .18);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(99, 102, 241, .20), rgba(34, 211, 238, .07));
        border-color: rgba(99, 102, 241, .35);
        box-shadow: inset 3px 0 0 var(--cyan);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: #B8C4D8 !important; font-size: 13px; font-weight: 550;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #F3F7FF !important; font-weight: 700;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }

    /* Page heading */
    .page-kicker {
        color: var(--cyan); font-size: 10px; font-weight: 800;
        letter-spacing: 2px; text-transform: uppercase; margin-bottom: 10px;
    }
    h1, h2, h3, h4 { color: var(--text) !important; letter-spacing: -.6px; }
    h1 { font-size: clamp(1.9rem, 3vw, 2.55rem) !important; font-weight: 760 !important; }
    .page-accent {
        width: 58px; height: 4px; border-radius: 99px; margin-top: 13px;
        background: linear-gradient(90deg, var(--indigo), var(--cyan));
        box-shadow: 0 0 18px rgba(34, 211, 238, .2);
    }

    /* Reusable surfaces / cards */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMetric"], .stAlert {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 15px !important;
        box-shadow: var(--shadow);
    }
    [data-testid="stMetric"] { padding: 16px 18px; }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; }
    [data-testid="stMetricValue"] { color: var(--text) !important; }

    /* Buttons */
    .stButton > button, .stDownloadButton > button, button[kind="primary"] {
        color: #F8FAFF !important;
        background: linear-gradient(110deg, #5558E8, #4F46E5) !important;
        border: 1px solid rgba(129, 140, 248, .45) !important;
        border-radius: 10px !important; min-height: 42px;
        padding: .55rem 1.1rem !important; font-weight: 650 !important;
        box-shadow: 0 7px 18px rgba(79, 70, 229, .18);
        transition: transform .18s ease, filter .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.12); transform: translateY(-1px);
        border-color: var(--cyan) !important;
    }
    button[kind="secondary"] {
        background: var(--surface) !important; color: var(--text) !important;
        border: 1px solid var(--border) !important; border-radius: 10px !important;
    }

    /* Inputs and select controls */
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea, [data-testid="stDateInput"] input {
        background: #0D1729 !important; color: var(--text) !important;
        border: 1px solid #2A3A55 !important; border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] section {
        background: #0D1729 !important; border: 1px dashed #405274 !important;
        border-radius: 13px !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: #0D1729 !important; border-color: #2A3A55 !important;
        border-radius: 10px !important; color: var(--text) !important;
    }
    label, [data-testid="stWidgetLabel"] p { color: #C4CEE0 !important; }
    [data-testid="stSlider"] [role="slider"] { background: var(--cyan) !important; }

    /* Charts, tables, dataframe containers */
    [data-testid="stPlotlyChart"], [data-testid="stArrowVegaLiteChart"],
    [data-testid="stVegaLiteChart"], [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: var(--surface) !important; border: 1px solid var(--border) !important;
        border-radius: 14px !important; padding: 8px;
    }
    [data-testid="stDataFrame"] *, [data-testid="stTable"] * { color: var(--text); }
    hr { border-color: var(--border) !important; }
    a { color: var(--cyan) !important; }
    [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

    /* Responsive spacing */
    @media (max-width: 900px) {
        .main .block-container { padding: 2rem 1.4rem 2.5rem; }
    }
    @media (max-width: 600px) {
        .main .block-container { padding: 1.4rem .9rem 2rem; }
        h1 { font-size: 1.75rem !important; }
        .brand-title { font-size: 17px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar brand and navigation.
st.sidebar.markdown(
    """
    <div class="brand-wrap">
        <div class="brand-mark">🌱</div>
        <div>
            <div class="brand-title">AskAgri</div>
            <div class="brand-caption">SMARTER INSIGHTS.<br>BETTER AGRICULTURE.</div>
        </div>
    </div>
    <div class="sidebar-eyebrow">WORKSPACE</div>
    """,
    unsafe_allow_html=True,
)

pages = {
    "📊  Numerical Prediction": "Numerical Prediction",
    "🖼️  Image Classification": "Image Classification",
    "📝  Text Classification": "Text Classification",
}

selected_page = st.sidebar.radio(
    "Navigation",
    options=list(pages.keys()),
    label_visibility="collapsed",
)

# Import each page from its own file.
from gui.views import numerical_page, image_page, text_page

# Connect the sidebar selection to the matching page renderer.
page_renderers = {
    "📊  Numerical Prediction": numerical_page.render,
    "🖼️  Image Classification": image_page.render,
    "📝  Text Classification": text_page.render,
}

page_renderers[selected_page]()
