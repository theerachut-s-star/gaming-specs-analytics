import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Gaming Hardware Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Theme State (Default: Light Mode)
if "theme_choice" not in st.session_state:
    st.session_state.theme_choice = "☀️ Light"

is_dark = st.session_state.theme_choice == "🌙 Dark"

try:
    st._config.set_option("theme.primaryColor", "#10B981")
    st._config.set_option("theme.base", "dark" if is_dark else "light")
except Exception:
    pass

# 2. Define Full-Page Adaptive Palette (Light & Dark)
if is_dark:
    MAIN_BG = "#0B1120"
    HEADER_BG = "rgba(11, 17, 32, 0.90)"
    HEADER_BORDER = "#1E293B"
    SIDEBAR_BG = "#0F172A"
    SIDEBAR_BORDER = "#1E293B"
    CARD_BG = "#111827"
    CARD_ALT_BG = "#1E293B"
    CARD_BORDER = "#334155"
    CARD_HOVER_BORDER = "#475569"
    TEXT_PRIMARY = "#F8FAFC"
    TEXT_SECONDARY = "#94A3B8"
    TEXT_MUTED = "#64748B"
    BLUE_HEADING = "#38BDF8"
    ACCENT = "#38BDF8"
    ACCENT_BG = "rgba(56, 189, 248, 0.14)"
    ACCENT_BORDER = "rgba(56, 189, 248, 0.35)"
    GREEN_BOX_BG = "#059669"
    GREEN_BOX_HOVER = "#10B981"
    GREEN_BOX_BORDER = "#34D399"
    GREEN_TEXT = "#34D399"
    GREEN_SOLID = "#10B981"
    INPUT_BG = "#1E293B"
    INPUT_HOVER_BG = "#263348"
    INPUT_BORDER = "#334155"
    INPUT_TEXT = "#F8FAFC"
    SLIDER_TRACK = "#334155"
    PILL_BG = "#1E293B"
    PILL_TEXT = "#CBD5E1"
    TAB_LIST_BG = "#1E293B"
    TAB_ACTIVE_BG = "#0F172A"
    TAB_ACTIVE_TEXT = "#38BDF8"
    TAB_INACTIVE_TEXT = "#CBD5E1"
    HERO_GRADIENT = "linear-gradient(125deg, #111827 0%, #111827 60%, #1E293B 100%)"
    SIDEBAR_BRAND_BG = "linear-gradient(135deg, #1E293B 0%, #0F172A 100%)"
    GRID_COLOR = "#1E293B"
    CHART_PALETTE = {"Gaming PC": "#38BDF8", "Gaming Laptop": "#FB923C"}
    GAUGE_BG = "#1E293B"
    GAUGE_STEPS = [
        {"range": [20000, 45000], "color": "#172554"},
        {"range": [45000, 75000], "color": "#1E3A8A"},
        {"range": [75000, 120000], "color": "#1D4ED8"},
    ]
    TABLE_BG = "#111827"
    TABLE_HEADER_BG = "#1E293B"
    TABLE_TEXT = "#F8FAFC"
    TABLE_BORDER = "#334155"
else:
    MAIN_BG = "#F1F5F9"
    HEADER_BG = "rgba(241, 245, 249, 0.90)"
    HEADER_BORDER = "#E2E8F0"
    SIDEBAR_BG = "#FFFFFF"
    SIDEBAR_BORDER = "#E2E8F0"
    CARD_BG = "#FFFFFF"
    CARD_ALT_BG = "#F8FAFC"
    CARD_BORDER = "#E2E8F0"
    CARD_HOVER_BORDER = "#CBD5E1"
    TEXT_PRIMARY = "#0F172A"
    TEXT_SECONDARY = "#475569"
    TEXT_MUTED = "#64748B"
    BLUE_HEADING = "#2563EB"
    ACCENT = "#2563EB"
    ACCENT_BG = "#EFF6FF"
    ACCENT_BORDER = "#DBEAFE"
    GREEN_BOX_BG = "#10B981"
    GREEN_BOX_HOVER = "#059669"
    GREEN_BOX_BORDER = "#059669"
    GREEN_TEXT = "#059669"
    GREEN_SOLID = "#10B981"
    INPUT_BG = "#F8FAFC"
    INPUT_HOVER_BG = "#FFFFFF"
    INPUT_BORDER = "#CBD5E1"
    INPUT_TEXT = "#0F172A"
    SLIDER_TRACK = "#E2E8F0"
    PILL_BG = "#F1F5F9"
    PILL_TEXT = "#475569"
    TAB_LIST_BG = "#E2E8F0"
    TAB_ACTIVE_BG = "#FFFFFF"
    TAB_ACTIVE_TEXT = "#2563EB"
    TAB_INACTIVE_TEXT = "#334155"
    HERO_GRADIENT = "linear-gradient(125deg, #FFFFFF 0%, #FFFFFF 65%, #EFF6FF 100%)"
    SIDEBAR_BRAND_BG = "linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%)"
    GRID_COLOR = "#F1F5F9"
    CHART_PALETTE = {"Gaming PC": "#2563EB", "Gaming Laptop": "#F97316"}
    GAUGE_BG = "#F8FAFC"
    GAUGE_STEPS = [
        {"range": [20000, 45000], "color": "#EFF6FF"},
        {"range": [45000, 75000], "color": "#DBEAFE"},
        {"range": [75000, 120000], "color": "#BFDBFE"},
    ]
    TABLE_BG = "#FFFFFF"
    TABLE_HEADER_BG = "#F1F5F9"
    TABLE_TEXT = "#0F172A"
    TABLE_BORDER = "#E2E8F0"

# 3. Full-Page CSS Override
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Thai:wght@300;400;500;600;700&display=swap');

    :root {{
        --primary-color: {GREEN_SOLID} !important;
        --background-color: {MAIN_BG} !important;
        --secondary-background-color: {CARD_BG} !important;
        --text-color: {TEXT_PRIMARY} !important;
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Noto Sans Thai', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    /* ================= FULL-PAGE CANVAS & HEADER ================= */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {{
        background-color: {MAIN_BG} !important;
        color: {TEXT_PRIMARY} !important;
        transition: background-color 0.25s ease, color 0.25s ease;
    }}

    header[data-testid="stHeader"] {{
        background-color: {HEADER_BG} !important;
        backdrop-filter: blur(10px);
        border-bottom: 1px solid {HEADER_BORDER} !important;
    }}
    header[data-testid="stHeader"] * {{
        color: {TEXT_SECONDARY} !important;
    }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }}
    footer {{visibility: hidden;}}

    /* ================= THEME PILL SWITCHER (st.radio horizontal) ================= */
    div[data-testid="stRadio"] > div[role="radiogroup"] {{
        background-color: {TAB_LIST_BG} !important;
        padding: 4px !important;
        border-radius: 11px !important;
        border: 1px solid {CARD_BORDER} !important;
        display: inline-flex !important;
        gap: 4px !important;
        width: 100% !important;
        justify-content: space-between !important;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {{
        flex: 1 !important;
        justify-content: center !important;
        background-color: transparent !important;
        padding: 6px 12px !important;
        border-radius: 8px !important;
        margin: 0 !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {{
        display: none !important;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {{
        color: {TAB_INACTIVE_TEXT} !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
        text-align: center !important;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {{
        background-color: {TAB_ACTIVE_BG} !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.14) !important;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {{
        color: {TAB_ACTIVE_TEXT} !important;
        font-weight: 700 !important;
    }}

    /* ================= FULL-PAGE SIDEBAR SYNC ================= */
    section[data-testid="stSidebar"] {{
        background-color: {SIDEBAR_BG} !important;
        border-right: 1px solid {SIDEBAR_BORDER} !important;
        transition: background-color 0.25s ease, border-color 0.25s ease;
    }}
    section[data-testid="stSidebar"] > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        background-color: {SIDEBAR_BG} !important;
    }}

    section[data-testid="stSidebar"] button[kind="header"],
    button[data-testid="stSidebarCollapseButton"] {{
        color: {TEXT_PRIMARY} !important;
        background-color: {INPUT_BG} !important;
        border: 1px solid {INPUT_BORDER} !important;
        border-radius: 8px !important;
    }}

    /* BLUE SECTION HEADINGS */
    html body .stApp section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    html body .stApp section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {{
        color: {BLUE_HEADING} !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
    }}

    html body .stApp div[data-testid="stRadio"] label p {{
        color: {TAB_INACTIVE_TEXT} !important;
    }}
    html body .stApp div[data-testid="stRadio"] label:has(input:checked) p {{
        color: {TAB_ACTIVE_TEXT} !important;
    }}

    /* Sidebar Brand Box */
    .sidebar-brand {{
        background: {SIDEBAR_BRAND_BG};
        border: 1px solid {ACCENT_BORDER};
        border-left: 4px solid {BLUE_HEADING};
        border-radius: 12px;
        padding: 15px 16px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }}
    .sidebar-brand-title {{
        font-size: 1.04rem;
        font-weight: 700;
        color: {BLUE_HEADING} !important;
        margin: 0 0 3px 0;
    }}
    .sidebar-brand-sub {{
        font-size: 0.8rem;
        color: {TEXT_SECONDARY} !important;
        margin: 0;
    }}

    /* Select & Multiselect Input Container */
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background-color: {INPUT_BG} !important;
        border-color: {INPUT_BORDER} !important;
        color: {INPUT_TEXT} !important;
        border-radius: 10px !important;
    }}
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div:first-child {{
        background-color: transparent !important;
    }}
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover,
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div:focus-within,
    html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {{
        background-color: {INPUT_HOVER_BG} !important;
        border-color: {BLUE_HEADING} !important;
    }}
    html body .stApp [data-baseweb="select"] input,
    html body .stApp [data-testid="stSelectbox"] [data-baseweb="select"] div {{
        color: {INPUT_TEXT} !important;
        -webkit-text-fill-color: {INPUT_TEXT} !important;
    }}
    html body .stApp [data-baseweb="select"] svg {{
        fill: {TEXT_SECONDARY} !important;
        color: {TEXT_SECONDARY} !important;
    }}

    /* GREEN TAG BOXES */
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"],
    html body .stApp [data-testid="stMultiSelectTag"],
    html body .stApp [data-baseweb="tag"] {{
        background: {GREEN_BOX_BG} !important;
        background-color: {GREEN_BOX_BG} !important;
        background-image: none !important;
        border: 1px solid {GREEN_BOX_BORDER} !important;
        border-radius: 7px !important;
    }}
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"]:hover,
    html body .stApp [data-testid="stMultiSelectTag"]:hover,
    html body .stApp [data-baseweb="tag"]:hover {{
        background: {GREEN_BOX_HOVER} !important;
        background-color: {GREEN_BOX_HOVER} !important;
    }}
    html body .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] *,
    html body .stApp [data-testid="stMultiSelectTag"] *,
    html body .stApp [data-baseweb="tag"] * {{
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }}

    /* Dropdown Menu Popover */
    html body [data-baseweb="popover"],
    html body [data-baseweb="popover"] > div,
    html body ul[data-baseweb="menu"] {{
        background-color: {CARD_BG} !important;
        border-color: {CARD_BORDER} !important;
    }}
    html body ul[data-baseweb="menu"] {{
        border: 1px solid {CARD_BORDER} !important;
        border-radius: 10px !important;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15) !important;
    }}
    html body ul[data-baseweb="menu"] li {{
        background-color: {CARD_BG} !important;
        color: {TEXT_PRIMARY} !important;
        font-size: 0.88rem !important;
    }}
    html body ul[data-baseweb="menu"] li:hover,
    html body ul[data-baseweb="menu"] li[aria-selected="true"] {{
        background-color: rgba(16, 185, 129, 0.16) !important;
        color: {GREEN_TEXT} !important;
        font-weight: 600 !important;
    }}

    /* GREEN SLIDER IN SIDEBAR */
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background: {GREEN_SOLID} !important;
        background-color: {GREEN_SOLID} !important;
        background-image: none !important;
    }}
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"],
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] > div:first-child,
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSliderThumb"] {{
        background: {GREEN_SOLID} !important;
        background-color: {GREEN_SOLID} !important;
        background-image: none !important;
        border: 2.5px solid #FFFFFF !important;
        box-shadow: 0 1px 5px rgba(16, 185, 129, 0.55) !important;
    }}
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
    html body .stApp section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {{
        color: {GREEN_TEXT} !important;
        background-color: transparent !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
    }}

    /* Sidebar Reset Button */
    html body .stApp section[data-testid="stSidebar"] button[kind="secondary"] {{
        background-color: {INPUT_BG} !important;
        color: {TEXT_PRIMARY} !important;
        border: 1px solid {INPUT_BORDER} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}
    html body .stApp section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
        background-color: {ACCENT_BG} !important;
        border-color: {BLUE_HEADING} !important;
        color: {BLUE_HEADING} !important;
    }}

    /* Sidebar Status & Reference Card */
    .sidebar-status-card {{
        background-color: {INPUT_BG};
        border: 1px solid {INPUT_BORDER};
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 14px;
        font-size: 0.78rem;
        color: {TEXT_SECONDARY} !important;
        line-height: 1.6;
    }}
    .sidebar-status-card b {{
        color: {TEXT_PRIMARY} !important;
    }}
    .sidebar-status-card a {{
        color: {BLUE_HEADING} !important;
        text-decoration: none;
        font-weight: 600;
    }}

    /* ================= MAIN CONTENT WIDGETS ================= */
    html body .stApp section.main [data-testid="stWidgetLabel"] p {{
        color: {BLUE_HEADING} !important;
        font-weight: 600 !important;
    }}
    html body .stApp section.main [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background: {ACCENT} !important;
        background-image: none !important;
    }}
    html body .stApp section.main [data-testid="stSlider"] [role="slider"] {{
        background: {ACCENT} !important;
        background-color: {ACCENT} !important;
        border: 2.5px solid #FFFFFF !important;
    }}
    html body .stApp section.main [data-testid="stSliderTickBarMin"],
    html body .stApp section.main [data-testid="stSliderTickBarMax"],
    html body .stApp section.main [data-testid="stSliderThumbValue"] {{
        color: {ACCENT} !important;
    }}

    /* ================= HERO HEADER ================= */
    .hero-card {{
        background: {HERO_GRADIENT};
        border: 1px solid {CARD_BORDER};
        border-left: 5px solid {ACCENT};
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }}
    .hero-badge {{
        display: inline-block;
        background-color: {ACCENT_BG};
        color: {ACCENT};
        border: 1px solid {ACCENT_BORDER};
        font-size: 0.74rem;
        font-weight: 700;
        padding: 4px 11px;
        border-radius: 999px;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
    }}
    .hero-title {{
        font-size: 1.8rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }}
    .hero-desc {{
        font-size: 0.94rem;
        color: {TEXT_SECONDARY};
        margin: 0;
    }}
    .live-pill {{
        background-color: {CARD_ALT_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 999px;
        padding: 7px 14px;
        font-size: 0.8rem;
        font-weight: 600;
        color: {TEXT_PRIMARY};
        display: inline-flex;
        align-items: center;
        gap: 7px;
    }}
    .live-dot {{
        height: 8px;
        width: 8px;
        background-color: #10B981;
        border-radius: 50%;
        display: inline-block;
    }}

    /* ================= KPI CARDS ================= */
    .kpi-card {{
        background-color: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.03);
        transition: transform 0.15s ease, border-color 0.15s ease;
        height: 100%;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: {CARD_HOVER_BORDER};
    }}
    .kpi-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }}
    .kpi-title {{
        font-size: 0.85rem;
        font-weight: 600;
        color: {BLUE_HEADING};
    }}
    .kpi-icon {{
        width: 30px;
        height: 30px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        font-weight: 700;
    }}
    .kpi-value {{
        font-size: 1.72rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.02em;
        line-height: 1.2;
        margin-bottom: 8px;
    }}
    .kpi-sub {{
        display: inline-block;
        background-color: {PILL_BG};
        color: {PILL_TEXT};
        font-size: 0.78rem;
        font-weight: 500;
        padding: 3px 9px;
        border-radius: 6px;
    }}

    /* ================= SEGMENTED TABS ================= */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px !important;
        background-color: {TAB_LIST_BG} !important;
        padding: 4px !important;
        border-radius: 11px !important;
        width: fit-content !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 38px !important;
        border-radius: 8px !important;
        padding: 0 20px !important;
        background-color: transparent !important;
        border: none !important;
    }}
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span,
    .stTabs [data-baseweb="tab"] div {{
        color: {TAB_INACTIVE_TEXT} !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {TAB_ACTIVE_BG} !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.12) !important;
    }}
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span,
    .stTabs [aria-selected="true"] div {{
        color: {TAB_ACTIVE_TEXT} !important;
        font-weight: 700 !important;
    }}
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {{
        display: none !important;
    }}

    /* ================= CARD CONTAINERS & INSIGHTS ================= */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {CARD_BG} !important;
        border: 1px solid {CARD_BORDER} !important;
        border-radius: 14px !important;
    }}
    .card-title {{
        font-size: 1.03rem;
        font-weight: 700;
        color: {BLUE_HEADING};
        margin: 0 0 2px 0;
    }}
    .card-subtitle {{
        font-size: 0.83rem;
        color: {TEXT_SECONDARY};
        margin: 0 0 10px 0;
    }}

    /* Clean HTML Table */
    .clean-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
        margin-top: 6px;
    }}
    .clean-table th {{
        background-color: {TABLE_HEADER_BG};
        color: {BLUE_HEADING};
        font-weight: 700;
        text-align: left;
        padding: 10px 10px;
        border-bottom: 1px solid {TABLE_BORDER};
    }}
    .clean-table td {{
        background-color: {TABLE_BG};
        color: {TABLE_TEXT};
        padding: 10px 10px;
        border-bottom: 1px solid {TABLE_BORDER};
    }}
    .clean-table tr:last-child td {{
        border-bottom: none;
    }}

    .insight-card {{
        background-color: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-left: 4px solid {ACCENT};
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
    }}
    .insight-card.orange {{
        border-left-color: #F97316;
    }}
    .insight-card.emerald {{
        border-left-color: #10B981;
    }}
    .insight-label {{
        font-size: 0.78rem;
        font-weight: 700;
        color: {ACCENT};
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }}
    .insight-card.orange .insight-label {{
        color: #FB923C;
    }}
    .insight-card.emerald .insight-label {{
        color: #10B981;
    }}
    .insight-text {{
        font-size: 0.88rem;
        color: {TEXT_SECONDARY};
        line-height: 1.5;
        margin: 0;
    }}
    .insight-text b {{
        color: {TEXT_PRIMARY};
    }}

    /* Main Area Buttons */
    section.main button[kind="primary"] {{
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
    }}
    section.main button[kind="primary"]:hover {{
        background-color: #1D4ED8 !important;
    }}
    section.main button[kind="secondary"] {{
        background-color: {CARD_BG} !important;
        color: {TEXT_PRIMARY} !important;
        border: 1px solid {CARD_BORDER} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}
    section.main button[kind="secondary"]:hover {{
        border-color: {ACCENT} !important;
        color: {ACCENT} !important;
    }}

    /* AI Prediction Box */
    .prediction-box {{
        background-color: {CARD_BG};
        border: 1px solid {CARD_BORDER};
        border-top: 4px solid {ACCENT};
        border-radius: 14px;
        padding: 24px;
    }}
    .pred-label {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {TEXT_SECONDARY};
        margin-bottom: 4px;
    }}
    .pred-price {{
        font-size: 2.4rem;
        font-weight: 700;
        color: {ACCENT};
        letter-spacing: -0.03em;
        margin: 0 0 16px 0;
    }}
    .pred-subgrid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
        padding-top: 16px;
        border-top: 1px solid {CARD_BORDER};
    }}
    .pred-stat-title {{
        font-size: 0.8rem;
        color: {TEXT_SECONDARY};
        margin-bottom: 2px;
    }}
    .pred-stat-val {{
        font-size: 1.08rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

GITHUB_RAW_URL = "https://raw.githubusercontent.com/theerachut-s-star/gaming-specs-analytics/main/gaming_pc_laptop_specs.csv"


@st.cache_data
def load_and_clean_data(url: str) -> pd.DataFrame:
    df = pd.read_csv(url)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Brand"] = (
        df["Brand"]
        .str.strip()
        .replace({
            "asus": "ASUS",
            "lenovo": "Lenovo",
            "msi": "MSI",
            "acer": "Acer",
            "hp": "HP",
            "gigabyte": "Gigabyte",
        })
    )
    df["RAM_GB"] = df["RAM_GB"].fillna(df["RAM_GB"].median())
    df["TDP_Watts"] = df.groupby("Device_Type")["TDP_Watts"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Benchmark_Score"] = df.groupby(["Device_Type", "GPU_Model"])[
        "Benchmark_Score"
    ].transform(lambda x: x.fillna(x.median()))
    df = df.dropna(subset=["Price_THB"]).reset_index(drop=True)
    df["Cost_Per_1000_Pts"] = (df["Price_THB"] / df["Benchmark_Score"]) * 1000
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    features = [
        "Device_Type", "Brand", "CPU_Brand", "CPU_Cores",
        "GPU_Brand", "GPU_Model", "VRAM_GB", "RAM_GB",
        "Storage_GB", "Display_Hz",
    ]
    X = df[features]
    cat_cols = ["Device_Type", "Brand", "CPU_Brand", "GPU_Brand", "GPU_Model"]

    def build_pipeline():
        preprocessor = ColumnTransformer(
            transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
            remainder="passthrough",
        )
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
            ]
        )

    price_model = build_pipeline().fit(X, df["Price_THB"])
    score_model = build_pipeline().fit(X, df["Benchmark_Score"])
    return price_model, score_model


def style_clean_chart(fig):
    fig.update_layout(
        title=None,
        font=dict(family="Noto Sans Thai, Inter, sans-serif", color=TEXT_SECONDARY, size=12),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        margin=dict(l=12, r=12, t=38, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=12, color=TEXT_PRIMARY),
        ),
        hoverlabel=dict(
            bgcolor=CARD_BG,
            bordercolor=CARD_BORDER,
            font=dict(family="Noto Sans Thai, Inter, sans-serif", color=TEXT_PRIMARY, size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=CARD_BORDER,
        tickfont=dict(color=TEXT_SECONDARY),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        linecolor=CARD_BORDER,
        tickfont=dict(color=TEXT_SECONDARY),
        title_font=dict(color=TEXT_SECONDARY, size=12),
    )
    return fig


df = load_and_clean_data(GITHUB_RAW_URL)
rf_price_model, rf_score_model = train_models(df)

all_types = list(df["Device_Type"].unique())
all_brands = sorted(df["Brand"].unique())
all_gpus = sorted(df["GPU_Model"].unique())
min_price, max_price = int(df["Price_THB"].min()), int(df["Price_THB"].max())

if "f_types" not in st.session_state:
    st.session_state.f_types = all_types
if "f_brands" not in st.session_state:
    st.session_state.f_brands = all_brands
if "f_gpus" not in st.session_state:
    st.session_state.f_gpus = all_gpus
if "f_price" not in st.session_state:
    st.session_state.f_price = (min_price, max_price)


def reset_filters():
    st.session_state.f_types = all_types
    st.session_state.f_brands = all_brands
    st.session_state.f_gpus = all_gpus
    st.session_state.f_price = (min_price, max_price)


# --- Synchronized Sidebar Filters ---
with st.sidebar:
    st.radio(
        "โหมดสีหน้าจอ",
        options=["☀️ Light", "🌙 Dark"],
        horizontal=True,
        key="theme_choice",
        label_visibility="collapsed",
    )

    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">ตัวกรองข้อมูลสเปก</div>
            <p class="sidebar-brand-sub">ปรับเงื่อนไขเพื่ออัปเดตกราฟและตัวชี้วัด</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_types = st.multiselect(
        "ประเภทอุปกรณ์",
        options=all_types,
        key="f_types",
        placeholder="เลือกประเภทอุปกรณ์...",
    )
    selected_brands = st.multiselect(
        "แบรนด์ผู้ผลิต",
        options=all_brands,
        key="f_brands",
        placeholder="เลือกแบรนด์...",
    )
    selected_gpus = st.multiselect(
        "รุ่นการ์ดจอ (GPU)",
        options=all_gpus,
        key="f_gpus",
        placeholder="เลือกรุ่นการ์ดจอ...",
    )
    price_range = st.slider(
        "ช่วงงบประมาณ (บาท)",
        min_value=min_price,
        max_value=max_price,
        key="f_price",
        step=1000,
    )

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    st.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, use_container_width=True)

    st.markdown(
        """
        <div class="sidebar-status-card">
            <b>แหล่งข้อมูลหลัก:</b> <a href="https://github.com/theerachut-s-star/gaming-specs-analytics" target="_blank">GitHub Repository</a><br>
            <b>อ้างอิงสเปก & คะแนน:</b> Kaggle, TechPowerUp, Intel ARK, AMD, 3DMark, Notebookcheck<br>
            <b>อ้างอิงราคาตลาด (THB):</b> JIB, Advice, BaNANA IT<br>
            <b>โมเดลพยากรณ์:</b> Random Forest Regressor
        </div>
        """,
        unsafe_allow_html=True,
    )

filtered_df = df[
    (df["Device_Type"].isin(selected_types))
    & (df["Brand"].isin(selected_brands))
    & (df["GPU_Model"].isin(selected_gpus))
    & (df["Price_THB"].between(price_range[0], price_range[1]))
]

# --- Hero Header ---
mode_label = "Dark Mode" if is_dark else "Light Mode"
st.markdown(
    f"""
    <div class="hero-card">
        <div>
            <span class="hero-badge">DATA VISUALIZATION & ANALYTICS</span>
            <h1 class="hero-title">Gaming PC & Laptop Analytics</h1>
            <p class="hero-desc">
                วิเคราะห์เปรียบเทียบประสิทธิภาพความคุ้มค่า (Price-to-Performance) และระบบพยากรณ์ราคากลางฮาร์ดแวร์
            </p>
        </div>
        <div class="live-pill">
            <span class="live-dot"></span> GitHub Live Data • {len(df)} Models ({mode_label})
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.info("ไม่พบรายการที่ตรงกับตัวกรองที่เลือก กรุณากด 'รีเซ็ตตัวกรองทั้งหมด' หรือปรับเงื่อนไขในแถบด้านซ้าย")
    st.stop()

# --- KPI Cards Row ---
avg_price = filtered_df["Price_THB"].mean()
avg_bench = filtered_df["Benchmark_Score"].mean()
avg_cost_pts = filtered_df["Cost_Per_1000_Pts"].mean()
avg_tdp = filtered_df["TDP_Watts"].mean()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-title">จำนวนรุ่นที่แสดง</span>
                <span class="kpi-icon" style="background:rgba(37,99,235,0.14); color:#3B82F6;">#</span>
            </div>
            <div class="kpi-value">{len(filtered_df):,} รุ่น</div>
            <span class="kpi-sub">จากทั้งหมด {len(df):,} รุ่น</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-title">ราคาจำหน่ายเฉลี่ย</span>
                <span class="kpi-icon" style="background:rgba(16,185,129,0.14); color:#10B981;">฿</span>
            </div>
            <div class="kpi-value">฿{avg_price:,.0f}</div>
            <span class="kpi-sub">เริ่มต้น ฿{filtered_df['Price_THB'].min():,.0f}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-title">คะแนน 3DMark เฉลี่ย</span>
                <span class="kpi-icon" style="background:rgba(249,115,22,0.14); color:#F97316;">⚡</span>
            </div>
            <div class="kpi-value">{avg_bench:,.0f}</div>
            <span class="kpi-sub">สูงสุด {filtered_df['Benchmark_Score'].max():,.0f} คะแนน</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-title">ต้นทุนต่อ 1,000 คะแนน</span>
                <span class="kpi-icon" style="background:rgba(139,92,246,0.14); color:#8B5CF6;">★</span>
            </div>
            <div class="kpi-value">฿{avg_cost_pts:,.0f}</div>
            <span class="kpi-sub">กำลังไฟเฉลี่ย {avg_tdp:.0f} W</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# --- Navigation Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    ["ภาพรวมและความคุ้มค่า", "ระบบพยากรณ์ราคา (AI)", "ตารางข้อมูลสเปก", "แหล่งที่มาข้อมูล"]
)

with tab1:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">ความสัมพันธ์ระหว่างคะแนน Benchmark และราคา</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">เปรียบเทียบระดับราคาต่อความแรง แยกตามประเภทอุปกรณ์และขนาด VRAM</div>', unsafe_allow_html=True)
            fig_scatter = px.scatter(
                filtered_df,
                x="Benchmark_Score",
                y="Price_THB",
                color="Device_Type",
                size="VRAM_GB",
                size_max=13,
                opacity=0.85,
                color_discrete_map=CHART_PALETTE,
                hover_data=["Brand", "CPU_Model", "GPU_Model", "RAM_GB", "TDP_Watts"],
                labels={
                    "Benchmark_Score": "คะแนน 3DMark Time Spy",
                    "Price_THB": "ราคา (บาท)",
                    "Device_Type": "ประเภท",
                },
            )
            st.plotly_chart(style_clean_chart(fig_scatter), use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">ราคาเฉลี่ยแยกตามรุ่นการ์ดจอ (GPU)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">เปรียบเทียบราคาจำหน่ายเฉลี่ยระหว่าง Gaming PC และ Gaming Laptop</div>', unsafe_allow_html=True)
            avg_gpu = (
                filtered_df.groupby(["GPU_Model", "Device_Type"], as_index=False)["Price_THB"]
                .mean()
                .sort_values("Price_THB")
            )
            fig_bar = px.bar(
                avg_gpu,
                x="GPU_Model",
                y="Price_THB",
                color="Device_Type",
                barmode="group",
                color_discrete_map=CHART_PALETTE,
                labels={
                    "GPU_Model": "รุ่นการ์ดจอ",
                    "Price_THB": "ราคาเฉลี่ย (บาท)",
                    "Device_Type": "ประเภท",
                },
            )
            fig_bar.update_traces(marker_line_width=0, opacity=0.92)
            st.plotly_chart(style_clean_chart(fig_bar), use_container_width=True)

    c3, c4 = st.columns([3, 2], gap="medium")
    with c3:
        with st.container(border=True):
            st.markdown('<div class="card-title">ความคุ้มค่าแยกตามแบรนด์ (บาทต่อ 1,000 คะแนน)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">ค่าต้นทุนต่อคะแนนยิ่งต่ำ แสดงว่าให้ความคุ้มค่าต่อเงินที่จ่ายสูงกว่า</div>', unsafe_allow_html=True)
            fig_box = px.box(
                filtered_df,
                x="Brand",
                y="Cost_Per_1000_Pts",
                color="Device_Type",
                color_discrete_map=CHART_PALETTE,
                labels={
                    "Cost_Per_1000_Pts": "บาท / 1,000 คะแนน",
                    "Brand": "แบรนด์",
                    "Device_Type": "ประเภท",
                },
            )
            st.plotly_chart(style_clean_chart(fig_box), use_container_width=True)

    with c4:
        with st.container(border=True):
            st.markdown('<div class="card-title">5 อันดับรุ่นที่คุ้มค่าที่สุด</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">เรียงตามต้นทุนต่อ 1,000 คะแนน Benchmark จากน้อยไปมาก</div>', unsafe_allow_html=True)
            top5 = filtered_df.nsmallest(5, "Cost_Per_1000_Pts")[
                ["Device_Type", "Brand", "GPU_Model", "Benchmark_Score", "Price_THB", "Cost_Per_1000_Pts"]
            ]
            rows_html = ""
            for _, r in top5.iterrows():
                rows_html += (
                    f"<tr>"
                    f"<td>{r['Device_Type'].replace('Gaming ', '')}</td>"
                    f"<td><b>{r['Brand']}</b></td>"
                    f"<td>{r['GPU_Model']}</td>"
                    f"<td>{r['Benchmark_Score']:,.0f}</td>"
                    f"<td>฿{r['Price_THB']:,.0f}</td>"
                    f"<td style='color:{GREEN_TEXT}; font-weight:700;'>฿{r['Cost_Per_1000_Pts']:,.0f}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"""
                <table class="clean-table">
                    <thead>
                        <tr>
                            <th>ประเภท</th>
                            <th>แบรนด์</th>
                            <th>การ์ดจอ</th>
                            <th>คะแนน</th>
                            <th>ราคา</th>
                            <th>฿/1k</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height: 36px;'></div>", unsafe_allow_html=True)

    # Key Storytelling Summary Strip
    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    pc_sub = filtered_df[filtered_df["Device_Type"] == "Gaming PC"]
    lap_sub = filtered_df[filtered_df["Device_Type"] == "Gaming Laptop"]

    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        pc_cost_txt = f"฿{pc_sub['Cost_Per_1000_Pts'].mean():,.0f}" if not pc_sub.empty else "-"
        lap_cost_txt = f"฿{lap_sub['Cost_Per_1000_Pts'].mean():,.0f}" if not lap_sub.empty else "-"
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-label">ข้อค้นพบด้านความคุ้มค่า</div>
                <p class="insight-text">
                    <b>Gaming PC</b> มีต้นทุนเฉลี่ย <b>{pc_cost_txt}</b> ต่อ 1,000 คะแนน เทียบกับ <b>Gaming Laptop</b> ที่ <b>{lap_cost_txt}</b> ให้ความคุ้มค่าต่อประสิทธิภาพสูงกว่าอย่างชัดเจน
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        pc_tdp_txt = f"{pc_sub['TDP_Watts'].mean():.0f} W" if not pc_sub.empty else "-"
        lap_tdp_txt = f"{lap_sub['TDP_Watts'].mean():.0f} W" if not lap_sub.empty else "-"
        st.markdown(
            f"""
            <div class="insight-card orange">
                <div class="insight-label">ข้อค้นพบด้านการใช้พลังงาน</div>
                <p class="insight-text">
                    <b>Gaming Laptop</b> ใช้กำลังไฟเฉลี่ยเพียง <b>{lap_tdp_txt}</b> ต่ำกว่า <b>Gaming PC</b> ({pc_tdp_txt}) เกือบครึ่งหนึ่ง เพื่อแลกกับความคล่องตัวและการพกพา
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        best_row = filtered_df.loc[filtered_df["Cost_Per_1000_Pts"].idxmin()]
        st.markdown(
            f"""
            <div class="insight-card emerald">
                <div class="insight-label">รุ่นที่คุ้มค่าสูงสุดในตัวกรองนี้</div>
                <p class="insight-text">
                    <b>{best_row['Brand']} ({best_row['Device_Type']})</b> การ์ดจอ <b>{best_row['GPU_Model']}</b> ทำคะแนนได้ {best_row['Benchmark_Score']:,.0f} คะแนน ในราคา ฿{best_row['Price_THB']:,.0f}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab2:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-title">กำหนดสเปกฮาร์ดแวร์ที่ต้องการประเมิน</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-subtitle">เลือกองค์ประกอบฮาร์ดแวร์ด้านล่างเพื่อคำนวณราคากลางและประสิทธิภาพคาดการณ์</div>', unsafe_allow_html=True)

            r1_c1, r1_c2 = st.columns(2)
            with r1_c1:
                in_type = st.selectbox("ประเภทอุปกรณ์", ["Gaming PC", "Gaming Laptop"])
                in_cpu_brand = st.selectbox("ค่ายผู้ผลิต CPU", ["Intel", "AMD"])
                in_gpu_brand = st.selectbox("ค่ายผู้ผลิต GPU", ["NVIDIA", "AMD"])
                in_vram = st.select_slider("ขนาด VRAM การ์ดจอ (GB)", options=[8, 12, 16], value=12)
                in_storage = st.select_slider("ความจุ SSD (GB)", options=[512, 1024, 2048], value=1024)

            with r1_c2:
                in_brand = st.selectbox("แบรนด์", sorted(df["Brand"].unique()))
                in_cpu_cores = st.slider("จำนวน CPU Cores", 6, 24, 16, step=2)
                in_gpu_model = st.selectbox("รุ่นการ์ดจอ (GPU)", sorted(df["GPU_Model"].unique()))
                in_ram = st.select_slider("หน่วยความจำ RAM (GB)", options=[16, 32, 64], value=32)
                in_hz = st.select_slider("อัตรารีเฟรชหน้าจอ (Hz)", options=[144, 165, 180, 240], value=165)

            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            st.button("คำนวณราคาประเมิน", type="primary", use_container_width=True)

    with right_col:
        input_df = pd.DataFrame([{
            "Device_Type": in_type,
            "Brand": in_brand,
            "CPU_Brand": in_cpu_brand,
            "CPU_Cores": in_cpu_cores,
            "GPU_Brand": in_gpu_brand,
            "GPU_Model": in_gpu_model,
            "VRAM_GB": in_vram,
            "RAM_GB": in_ram,
            "Storage_GB": in_storage,
            "Display_Hz": in_hz,
        }])
        pred_price = rf_price_model.predict(input_df)[0]
        pred_score = rf_score_model.predict(input_df)[0]
        pred_value = (pred_price / pred_score) * 1000

        st.markdown(
            f"""
            <div class="prediction-box">
                <div class="pred-label">ราคาตลาดที่เหมาะสมโดยประมาณ</div>
                <div class="pred-price">฿{pred_price:,.0f}</div>
                <div class="pred-subgrid">
                    <div>
                        <div class="pred-stat-title">คะแนน 3DMark คาดการณ์</div>
                        <div class="pred-stat-val">{pred_score:,.0f} คะแนน</div>
                    </div>
                    <div>
                        <div class="pred-stat-title">ดัชนีความคุ้มค่า</div>
                        <div class="pred-stat-val">฿{pred_value:,.0f} / 1k คะแนน</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-title">ตำแหน่งราคาเทียบกับช่วงตลาด</div>', unsafe_allow_html=True)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pred_price,
                    number={"prefix": "฿", "valueformat": ",.0f", "font": {"size": 26, "color": TEXT_PRIMARY}},
                    gauge={
                        "axis": {"range": [df["Price_THB"].min(), df["Price_THB"].max()], "tickcolor": TEXT_MUTED},
                        "bar": {"color": ACCENT, "thickness": 0.28},
                        "bgcolor": GAUGE_BG,
                        "borderwidth": 1,
                        "bordercolor": CARD_BORDER,
                        "steps": GAUGE_STEPS,
                    },
                )
            )
            fig_gauge.update_layout(
                height=225,
                margin=dict(l=24, r=24, t=20, b=12),
                paper_bgcolor=CARD_BG,
                font={"family": "Noto Sans Thai, Inter, sans-serif", "color": TEXT_SECONDARY},
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

with tab3:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        top_bar1, top_bar2 = st.columns([3, 1])
        with top_bar1:
            st.markdown('<div class="card-title">รายการข้อมูลสเปกฮาร์ดแวร์ทั้งหมด</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-subtitle">แสดงผล {len(filtered_df):,} รายการตามเงื่อนไขที่เลือก</div>', unsafe_allow_html=True)
        with top_bar2:
            csv_export = filtered_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="ดาวน์โหลดไฟล์ CSV",
                data=csv_export,
                file_name="filtered_gaming_specs.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(
            filtered_df.style.format(
                {"Price_THB": "฿{:,.0f}", "Benchmark_Score": "{:,.0f}", "Cost_Per_1000_Pts": "฿{:,.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
            height=460,
        )

with tab4:
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="card-title">เอกสารอ้างอิงแหล่งที่มาของชุดข้อมูล (Data Source & References)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-subtitle">ชุดข้อมูล gaming_pc_laptop_specs.csv (305 รายการ, 16 คุณลักษณะ) จัดทำและเผยแพร่ผ่าน GitHub Repository</div>',
            unsafe_allow_html=True,
        )
        ref_html = f"""
        <table class="clean-table">
            <thead>
                <tr>
                    <th>หมวดหมู่ข้อมูล</th>
                    <th>คอลัมน์ที่เกี่ยวข้อง</th>
                    <th>เว็บไซต์แหล่งอ้างอิง</th>
                    <th>เจ้าของข้อมูล / หน่วยงาน</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><b>1. โครงสร้างคุณลักษณะฮาร์ดแวร์</b></td>
                    <td>Device_Type, Brand, RAM_GB, Storage_GB, Display_Hz</td>
                    <td><a href="https://www.kaggle.com/datasets" target="_blank" style="color:{BLUE_HEADING};">Kaggle Datasets</a></td>
                    <td>Kaggle Community (Open Hardware & Laptop Pricing Datasets)</td>
                </tr>
                <tr>
                    <td><b>2. สเปกทางเทคนิคและกำลังไฟ</b></td>
                    <td>CPU_Brand, CPU_Model, CPU_Cores, GPU_Brand, GPU_Model, VRAM_GB, TDP_Watts</td>
                    <td>
                        <a href="https://www.techpowerup.com/gpu-specs/" target="_blank" style="color:{BLUE_HEADING};">TechPowerUp</a>,
                        <a href="https://ark.intel.com/" target="_blank" style="color:{BLUE_HEADING};">Intel ARK</a>,
                        <a href="https://www.amd.com/" target="_blank" style="color:{BLUE_HEADING};">AMD Specs</a>
                    </td>
                    <td>TechPowerUp, Intel Corporation, AMD</td>
                </tr>
                <tr>
                    <td><b>3. คะแนนประสิทธิภาพกราฟิก</b></td>
                    <td>Benchmark_Score (3DMark Time Spy Score)</td>
                    <td>
                        <a href="https://benchmarks.ul.com/" target="_blank" style="color:{BLUE_HEADING};">UL Solutions (3DMark)</a>,
                        <a href="https://www.notebookcheck.net/" target="_blank" style="color:{BLUE_HEADING};">Notebookcheck</a>
                    </td>
                    <td>UL Solutions & Notebookcheck Reviews</td>
                </tr>
                <tr>
                    <td><b>4. ฐานราคาจำหน่ายในประเทศไทย</b></td>
                    <td>Price_THB</td>
                    <td>
                        <a href="https://www.jib.co.th/" target="_blank" style="color:{BLUE_HEADING};">JIB</a>,
                        <a href="https://www.advice.co.th/" target="_blank" style="color:{BLUE_HEADING};">Advice</a>,
                        <a href="https://www.bnn.in.th/" target="_blank" style="color:{BLUE_HEADING};">BaNANA IT</a>
                    </td>
                    <td>บจก. เจ.ไอ.บี., บมจ. แอดไวซ์ ไอที อินฟินิท, บมจ. คอมเซเว่น</td>
                </tr>
            </tbody>
        </table>
        """
        st.markdown(ref_html, unsafe_allow_html=True)
