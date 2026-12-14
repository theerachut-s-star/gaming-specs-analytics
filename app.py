import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

st.set_page_config(
    page_title="Gaming PC & Laptop Analytics Dashboard",
    page_icon="🎮",
    layout="wide",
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
def train_price_model(df: pd.DataFrame):
    features = [
        "Device_Type", "Brand", "CPU_Brand", "CPU_Cores",
        "GPU_Brand", "GPU_Model", "VRAM_GB", "RAM_GB",
        "Storage_GB", "Display_Hz",
    ]
    X = df[features]
    y = df["Price_THB"]

    cat_cols = ["Device_Type", "Brand", "CPU_Brand", "GPU_Brand", "GPU_Model"]
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


df = load_and_clean_data(GITHUB_RAW_URL)
rf_model = train_price_model(df)

# --- Sidebar Filters ---
st.sidebar.header("🔍 ตัวกรองข้อมูล (Filters)")
selected_types = st.sidebar.multiselect(
    "ประเภทอุปกรณ์ (Device Type)",
    options=df["Device_Type"].unique(),
    default=df["Device_Type"].unique(),
)
selected_brands = st.sidebar.multiselect(
    "แบรนด์ (Brand)",
    options=sorted(df["Brand"].unique()),
    default=sorted(df["Brand"].unique()),
)
selected_gpus = st.sidebar.multiselect(
    "การ์ดจอ (GPU Model)",
    options=sorted(df["GPU_Model"].unique()),
    default=sorted(df["GPU_Model"].unique()),
)
min_price, max_price = int(df["Price_THB"].min()), int(df["Price_THB"].max())
price_range = st.sidebar.slider(
    "ช่วงงบประมาณ (บาท)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price),
    step=1000,
)

filtered_df = df[
    (df["Device_Type"].isin(selected_types))
    & (df["Brand"].isin(selected_brands))
    & (df["GPU_Model"].isin(selected_gpus))
    & (df["Price_THB"].between(price_range[0], price_range[1]))
]

# --- Header & KPIs ---
st.title("🎮 Gaming PC & Laptop Analytics Dashboard")
st.markdown(
    "วิเคราะห์สเปก ความคุ้มค่า และระบบพยากรณ์ราคากลางด้วย Machine Learning "
    "(เชื่อมต่อข้อมูลตรงจาก GitHub: `theerachut-s-star/gaming-specs-analytics`)"
)

if filtered_df.empty:
    st.warning("ไม่พบข้อมูลที่ตรงกับเงื่อนไขการกรอง กรุณาปรับตัวกรองด้านซ้ายใหม่อีกครั้ง")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("จำนวนรุ่นที่แสดง", f"{len(filtered_df):,} รุ่น")
col2.metric("ราคาเฉลี่ย", f"{filtered_df['Price_THB'].mean():,.0f} บาท")
col3.metric("คะแนน Benchmark เฉลี่ย", f"{filtered_df['Benchmark_Score'].mean():,.0f}")
col4.metric("ต้นทุนต่อ 1,000 คะแนน", f"{filtered_df['Cost_Per_1000_Pts'].mean():,.0f} บาท")

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["📊 วิเคราะห์ภาพรวม & ความคุ้มค่า", "🤖 ระบบพยากรณ์ราคา (AI)", "📋 ตารางข้อมูลดิบ"]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig_scatter = px.scatter(
            filtered_df,
            x="Benchmark_Score",
            y="Price_THB",
            color="Device_Type",
            size="VRAM_GB",
            hover_data=["Brand", "CPU_Model", "GPU_Model", "RAM_GB", "TDP_Watts"],
            title="ความสัมพันธ์ระหว่างคะแนนประสิทธิภาพ (Benchmark) และราคา",
            labels={"Benchmark_Score": "3DMark Benchmark Score", "Price_THB": "ราคา (บาท)"},
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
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
            title="ราคาเฉลี่ยแยกตามรุ่นการ์ดจอ (Gaming PC vs Laptop)",
            labels={"GPU_Model": "รุ่นการ์ดจอ", "Price_THB": "ราคาเฉลี่ย (บาท)"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    fig_box = px.box(
        filtered_df,
        x="Brand",
        y="Cost_Per_1000_Pts",
        color="Device_Type",
        title="ความคุ้มค่าแยกตามแบรนด์ (ยิ่งต่ำยิ่งคุ้มค่า: บาทต่อ 1,000 คะแนน)",
        labels={"Cost_Per_1000_Pts": "บาท / 1,000 คะแนน"},
    )
    st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.subheader("🤖 ประเมินราคาตลาดที่เหมาะสมจากสเปกฮาร์ดแวร์")
    st.write("เลือกสเปกที่ต้องการด้านล่าง เพื่อให้แบบจำลอง Random Forest Regressor คำนวณราคากลางโดยประมาณ")

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        in_type = st.selectbox("ประเภทเครื่อง", ["Gaming PC", "Gaming Laptop"])
        in_brand = st.selectbox("แบรนด์", sorted(df["Brand"].unique()))
        in_cpu_brand = st.selectbox("ค่าย CPU", ["Intel", "AMD"])
    with p_col2:
        in_cpu_cores = st.slider("จำนวน CPU Cores", 6, 24, 16, step=2)
        in_gpu_brand = st.selectbox("ค่าย GPU", ["NVIDIA", "AMD"])
        in_gpu_model = st.selectbox("รุ่น GPU", sorted(df["GPU_Model"].unique()))
    with p_col3:
        in_vram = st.select_slider("VRAM การ์ดจอ (GB)", options=[8, 12, 16], value=12)
        in_ram = st.select_slider("RAM (GB)", options=[16, 32, 64], value=32)
        in_storage = st.select_slider("ความจุ SSD (GB)", options=[512, 1024, 2048], value=1024)
        in_hz = st.select_slider("อัตรารีเฟรชหน้าจอ (Hz)", options=[144, 165, 180, 240], value=165)

    if st.button("คำนวณราคาประเมิน", type="primary"):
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
        predicted_price = rf_model.predict(input_df)[0]
        st.success(f"💰 ราคาตลาดที่เหมาะสมโดยประมาณ: **{predicted_price:,.0f} บาท**")

with tab3:
    st.dataframe(filtered_df, use_container_width=True)
    csv_export = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="ดาวน์โหลดข้อมูลที่กรองแล้ว (.csv)",
        data=csv_export,
        file_name="filtered_gaming_specs.csv",
        mime="text/csv",
    )
