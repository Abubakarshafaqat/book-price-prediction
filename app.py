"""Streamlit web UI for laptop price prediction."""

import streamlit as st

from src.data_preprocessing import clean_data, load_raw_data
from src.predict import ensure_model_trained, predict_price

st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="centered",
)

st.title("💻 Laptop Price Predictor")
st.caption(
    "Federal Urdu University · Data Science Project · "
    "Predict laptop prices from hardware specifications"
)

with st.spinner("Loading model..."):
    saved = ensure_model_trained()

st.success(f"Model loaded: **{saved['model_name']}**")

df = clean_data(load_raw_data())

with st.form("laptop_specs"):
    st.subheader("Enter laptop specifications")

    col1, col2 = st.columns(2)

    with col1:
        company = st.selectbox("Brand", sorted(df["Company"].unique()))
        type_name = st.selectbox("Type", sorted(df["TypeName"].unique()))
        inches = st.selectbox("Screen size (inches)", sorted(df["Inches"].unique()))
        ram = st.selectbox("RAM (GB)", sorted(df["Ram"].unique()))
        weight = st.slider(
            "Weight (kg)",
            float(df["Weight"].min()),
            float(df["Weight"].max()),
            2.0,
            0.1,
        )

    with col2:
        screen = st.selectbox(
            "Screen resolution",
            sorted(df["ScreenResolution"].unique()),
        )
        cpu = st.selectbox("Processor", sorted(df["Cpu"].unique()))
        memory = st.selectbox("Storage", sorted(df["Memory"].unique()))
        gpu = st.selectbox("Graphics", sorted(df["Gpu"].unique()))
        os_name = st.selectbox("Operating system", sorted(df["OpSys"].unique()))

    submitted = st.form_submit_button("Predict Price", type="primary", use_container_width=True)

if submitted:
    specs = {
        "Company": company,
        "TypeName": type_name,
        "Inches": inches,
        "ScreenResolution": screen,
        "Cpu": cpu,
        "Ram": ram,
        "Memory": memory,
        "Gpu": gpu,
        "OpSys": os_name,
        "Weight": weight,
    }

    price = predict_price(specs)

    st.divider()
    st.metric(label="Predicted Price", value=f"€{price:,.2f}")
    st.info(
        "This is an estimate based on the trained model. "
        "Actual market prices may vary by region and condition."
    )
