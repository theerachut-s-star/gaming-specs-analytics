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

# 2. Comprehensive Clean SaaS Light CSS (Overrides Streamlit Dark-Mode Defaults)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Thai:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Noto Sans Thai', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Main App Canvas */
    .stApp {
        background-color: #F4F7FB !important;
        color: #0F172A !important;
    }

    /* Top Header Bar (Fixes pitch-black top bar) */
    header[data-testid="stHeader"] {
        background-color: rgba(244, 247, 251, 0.88) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #E2E8F0;
    }
    header[data-testid="stHeader"] * {
        color: #334155 !important;
    }

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    footer {visibility: hidden;}

    /* ================= SIDEBAR STYLING ================= */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] > div {
        background-color: #FFFFFF !important;
    }
    /* Fix faint/invisible text inside Sidebar */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #1E293B !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #64748B !important;
        font-size: 0.82rem !important;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
        border: 1px solid #DBEAFE;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 16px;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A !important;
        margin: 0 0 2px 0;
    }
    .sidebar-brand-sub {
        font-size: 0.8rem;
        color: #64748B !important;
        margin: 0;
    }

    /* Clean Multiselect & Selectbox Inputs (Replaces black & red boxes) */
    div[data-baseweb="select"] > div {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        color: #0F172A !important;
        min-height: 40px;
        transition: all 0.15s ease;
    }
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="select"] > div:focus-within {
        background-color: #FFFFFF !important;
        border-color: #2563EB !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }
    div[data-baseweb="select"] input {
        color: #0F172A !important;
    }
    div[data-baseweb="select"] svg {
        fill: #64748B !important;
    }

    /* Soft Blue Pills inside Multiselect */
    span[data-baseweb="tag"] {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        border-radius: 6px !important;
        padding: 2px 7px !important;
        margin: 2px 3px 2px 0 !important;
    }
    span[data-baseweb="tag"] span {
        color: #1D4ED8 !important;
        font-size: 0.76rem !important;
        font-weight: 500 !important;
    }
    span[data-baseweb="tag"] svg {
        fill: #3B82F6 !important;
    }
    span[data-baseweb="tag"] svg:hover {
        fill: #1D4ED8 !important;
    }

    /* Dropdown Menu Popover */
    div[data-baseweb="popover"] ul[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08) !important;
    }
    div[data-baseweb="popover"] li {
        color: #0F172A !important;
        font-size: 0.88rem !important;
    }
    div[data-baseweb="popover"] li:hover {
        background-color: #EFF6FF !important;
        color: #1D4ED8 !important;
    }

    /* Clean Royal Blue Sliders (Replaces red slider) */
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #2563EB !important;
        border: 2.5px solid #FFFFFF !important;
        box-shadow: 0 1px 4px rgba(37, 99, 235, 0.45) !important;
    }
    div[data-baseweb="slider"] > div > div > div:nth-child(2) {
        background-color: #2563EB !important;
    }
    div[data-testid="stSliderTickBarMin"],
    div[data-testid="stSliderTickBarMax"],
    div[data-baseweb="slider"] [data-testid="stThumbValue"] {
        color: #2563EB !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
    }

    .sidebar-status-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 12px;
        font-size: 0.8rem;
        color: #475569 !important;
        line-height: 1.55;
    }

    /* ================= MAIN HEADER & KPI CARDS ================= */
    .clean-header {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2563EB;
        border-radius: 14px;
        padding: 22px 28px;
        margin-bottom: 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .header-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #2563EB;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
    }
    .header-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }
    .header-desc {
        font-size: 0.94rem;
        color: #64748B;
        margin: 0;
    }

    /* KPI Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 18px 20px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: #CBD5E1 !important;
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.05) !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #64748B !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #0F172A !important;
        font-size: 1.68rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    div[data-testid="stMetricDelta"] {
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        padding: 2px 9px !important;
        border-radius: 6px !important;
        width: fit-content !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* ================= SEGMENTED TABS ================= */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px !important;
        background-color: #E2E8F0 !important;
        padding: 4px !important;
        border-radius: 10px !important;
        width: fit-content !important;
    }
    .stTabs [data-baseweb="tab"] {
        height: 36px !important;
        border-radius: 7px !important;
        padding: 0 18px !important;
        background-color: transparent !important;
        border: none !important;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #475569 !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.1) !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #2563EB !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Card Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.02) !important;
    }
    .card-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0 0 2px 0;
    }
    .card-subtitle {
        font-size: 0.82rem;
        color: #64748B;
        margin: 0 0 8px 0;
    }

    /* Buttons */
    button[kind="primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25) !important;
    }
    button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
    }
    button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 9px !important;
        font-weight: 500 !important;
    }
    button[kind="secondary"]:hover {
        border-color: #2563EB !important;
        color: #2563EB !important;
        background-color: #EFF6FF !important;
    }

    /* AI Prediction Box */
    .prediction-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        border-radius: 14px;
        padding: 24px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .pred-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }
    .pred-price {
        font-size: 2.35rem;
        font-weight: 700;
        color: #2563EB;
        letter-spacing: -0.03em;
        margin: 0 0 16px 0;
    }
    .pred-subgrid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 12px;
        padding-top: 16px;
        border-top: 1px solid #F1F5F9;
    }
    .pred-stat-title {
        font-size: 0.8rem;
        color: #64748B;
        margin-bottom: 2px;
    }
    .pred-stat-val {
        font-size: 1.08rem;
        font-weight: 600;
        color: #0F172A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

GITHUB_RAW_URL = "https://raw.githubusercontent.com/theerachut-s-star/gaming-specs-analytics/main/gaming_pc_laptop_specs.csv"

PALETTE = {
    "Gaming PC": "#2563EB",      # Royal Blue
    "Gaming Laptop": "#F97316",  # Warm Orange
}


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
        font=dict(family="Noto Sans Thai, Inter, sans-serif", color="#334155", size=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=12, r=12, t=36, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=12, color="#475569"),
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            font=dict(family="Noto Sans Thai, Inter, sans-serif", color="#0F172A", size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#E2E8F0",
        tickfont=dict(color="#64748B"),
        title_font=dict(color="#475569", size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        linecolor="#E2E8F0",
        tickfont=dict(color="#64748B"),
        title_font=dict(color="#475569", size=12),
    )
    return fig


df = load_and_clean_data(GITHUB_RAW_URL)
rf_price_model, rf_score_model = train_models(df)

all_types = list(df["Device_Type"].unique())
all_brands = sorted(df["Brand"].unique())
all_gpus = sorted(df["GPU_Model"].unique())
min_price, max_price = int(df["Price_THB"].min()), int(df["Price_THB"].max())

# Initialize session state for filters so reset button works cleanly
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

# --- Sidebar Filters ---
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">ตัวกรองข้อมูลสเปก</div>
            <p class="sidebar-brand-sub">เลือกเงื่อนไขเพื่ออัปเดตกราฟและตัวชี้วัด</p>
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

    st.button("รีเซ็ตตัวกรองทั้งหมด", on_click=reset_filters, use_container_width=True)

    st.markdown(
        """
        <div class="sidebar-status-card">
            <b>แหล่งข้อมูล:</b> GitHub Repository<br>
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

# --- Clean Header ---
st.markdown(
    """
    <div class="clean-header">
        <span class="header-badge">DATA VISUALIZATION & ANALYTICS</span>
        <h1 class="header-title">Gaming PC & Laptop Analytics</h1>
        <p class="header-desc">
            วิเคราะห์เปรียบเทียบประสิทธิภาพความคุ้มค่า (Price-to-Performance) และระบบพยากรณ์ราคากลางฮาร์ดแวร์
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.info("ไม่พบรายการที่ตรงกับตัวกรองที่เลือก กรุณากด 'รีเซ็ตตัวกรองทั้งหมด' หรือปรับเงื่อนไขในแถบด้านซ้าย")
    st.stop()

# --- KPI Metrics Row ---
avg_price = filtered_df["Price_THB"].mean()
avg_bench = filtered_df["Benchmark_Score"].mean()
avg_cost_pts = filtered_df["Cost_Per_1000_Pts"].mean()
avg_tdp = filtered_df["TDP_Watts"].mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("จำนวนรุ่นที่แสดง", f"{len(filtered_df):,} รุ่น", f"จากทั้งหมด {len(df)} รุ่น")
col2.metric("ราคาจำหน่ายเฉลี่ย", f"฿{avg_price:,.0f}", f"เริ่มต้น ฿{filtered_df['Price_THB'].min():,.0f}")
col3.metric("คะแนน 3DMark เฉลี่ย", f"{avg_bench:,.0f}", f"สูงสุด {filtered_df['Benchmark_Score'].max():,.0f}")
col4.metric("ต้นทุนต่อ 1,000 คะแนน", f"฿{avg_cost_pts:,.0f}", f"กำลังไฟเฉลี่ย {avg_tdp:.0f} W", delta_color="off")

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# --- Navigation Tabs ---
tab1, tab2, tab3 = st.tabs(
    ["ภาพรวมและความคุ้มค่า", "ระบบพยากรณ์ราคา (AI)", "ตารางข้อมูลสเปก"]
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
                opacity=0.82,
                color_discrete_map=PALETTE,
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
                color_discrete_map=PALETTE,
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
                color_discrete_map=PALETTE,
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
            top5 = (
                filtered_df.nsmallest(5, "Cost_Per_1000_Pts")[
                    ["Device_Type", "Brand", "GPU_Model", "Benchmark_Score", "Price_THB", "Cost_Per_1000_Pts"]
                ]
                .rename(
                    columns={
                        "Device_Type": "ประเภท",
                        "Brand": "แบรนด์",
                        "GPU_Model": "การ์ดจอ",
                        "Benchmark_Score": "คะแนน",
                        "Price_THB": "ราคา (฿)",
                        "Cost_Per_1000_Pts": "฿/1k คะแนน",
                    }
                )
            )
            st.dataframe(
                top5.style.format({"คะแนน": "{:,.0f}", "ราคา (฿)": "{:,.0f}", "฿/1k คะแนน": "{:,.0f}"}),
                use_container_width=True,
                hide_index=True,
                height=330,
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
                    number={"prefix": "฿", "valueformat": ",.0f", "font": {"size": 26, "color": "#0F172A"}},
                    gauge={
                        "axis": {"range": [df["Price_THB"].min(), df["Price_THB"].max()], "tickcolor": "#94A3B8"},
                        "bar": {"color": "#2563EB", "thickness": 0.28},
                        "bgcolor": "#F8FAFC",
                        "borderwidth": 1,
                        "bordercolor": "#E2E8F0",
                        "steps": [
                            {"range": [20000, 45000], "color": "#EFF6FF"},
                            {"range": [45000, 75000], "color": "#DBEAFE"},
                            {"range": [75000, 120000], "color": "#BFDBFE"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(
                height=225,
                margin=dict(l=24, r=24, t=20, b=12),
                paper_bgcolor="#FFFFFF",
                font={"family": "Noto Sans Thai, Inter, sans-serif"},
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
