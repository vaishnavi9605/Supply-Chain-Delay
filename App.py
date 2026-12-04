import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Supply Chain Delay Prediction", page_icon="🛰️", layout="wide")

# =========================================================
# CUSTOM CSS — Sunset Orange & Pink theme
# =========================================================
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #2b0f22 0%, #170a17 60%, #0d0710 100%);
        color: #ffe8e0;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2a0e26 0%, #170a17 100%);
        border-right: 1px solid #ff6b6b33;
    }
    .brand-row { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
    .brand-icon { font-size: 2rem; }
    .brand-name {
        font-size: 1.5rem; font-weight: 800;
        background: linear-gradient(90deg, #ff9a3c, #ff5e7e, #ff2e9f);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-title {
        font-size: 3.2rem; font-weight: 800; text-align: center;
        background: linear-gradient(90deg, #ffb347, #ff5e7e, #d63aff);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0px; line-height: 1.2;
    }
    .hero-subtitle {
        text-align: center; color: #ff9a3c; letter-spacing: 3px;
        font-size: 0.9rem; margin-top: 4px; margin-bottom: 20px; font-weight: 600;
    }
    .stat-card {
        background: linear-gradient(145deg, #2a0e26, #3a1330);
        border: 1px solid #ff5e7e66; border-radius: 14px; padding: 20px; text-align: center;
        box-shadow: 0 0 20px rgba(255, 94, 126, 0.18);
    }
    .stat-value {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(90deg, #ffb347, #ff5e7e);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .stat-label { font-size: 0.72rem; letter-spacing: 2px; color: #ffb3c6; margin-top: 4px; }
    .section-header {
        color: #ff9a3c; font-weight: 700; letter-spacing: 1px;
        border-bottom: 1px solid #ff5e7e44; padding-bottom: 8px; margin-top: 10px;
    }
    div[data-testid="stForm"] {
        background-color: #200b1c; border: 1px solid #ff5e7e33; border-radius: 14px; padding: 20px;
    }
    .stButton button, .stFormSubmitButton button {
        background: linear-gradient(90deg, #ff9a3c, #ff5e7e, #d63aff);
        color: #170a17; font-weight: 800; border: none; border-radius: 10px;
    }
    .result-card {
        background: linear-gradient(145deg, #2a0e26, #3a1330);
        border: 1px solid #ffb347; border-radius: 14px; padding: 25px; text-align: center;
        margin-top: 20px; box-shadow: 0 0 25px rgba(255, 179, 71, 0.2);
    }

    /* ---- Horizontal pill navigation bar ---- */
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button {
        width: 100%;
        border-radius: 999px;
        padding: 0.55em 0.5em;
        font-weight: 700;
        font-size: 0.95rem;
        border: 1px solid #ff5e7e55;
        background: #2a0e2680;
        color: #ffe8e0;
        transition: all 0.15s ease;
    }
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button:hover {
        border: 1px solid #ff5e7e;
        background: #ff5e7e22;
        color: #ffffff;
    }
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] button:focus:not(:active) {
        border: 1px solid #ff5e7e;
    }
    .navbtn-active button {
        background: linear-gradient(90deg, #ff9a3c, #ff5e7e, #d63aff) !important;
        color: #170a17 !important;
        border: none !important;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL ARTIFACTS
# =========================================================
@st.cache_resource
def load_artifacts():
    poly_model = joblib.load('poly_model.pkl')
    poly = joblib.load('poly_transformer.pkl')
    scaler = joblib.load('scaler.pkl')
    le_product = joblib.load('le_product.pkl')
    le_transport = joblib.load('le_transport.pkl')
    le_weather = joblib.load('le_weather.pkl')
    le_traffic = joblib.load('le_traffic.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    return poly_model, poly, scaler, le_product, le_transport, le_weather, le_traffic, feature_columns


@st.cache_data
def load_dataset():
    return pd.read_csv('supply_chain_delay_dataset.csv')


poly_model, poly, scaler, le_product, le_transport, le_weather, le_traffic, feature_columns = load_artifacts()
raw_df = load_dataset()

weather_map = {'Clear': 1, 'Cloudy': 2, 'Fog': 3, 'Rain': 3, 'Storm': 4}


def traffic_cat(x):
    if x < 3:
        return 'Low'
    elif x < 7:
        return 'Medium'
    else:
        return 'High'


MODEL_R2 = 0.935

if 'history' not in st.session_state:
    st.session_state.history = []
if 'page' not in st.session_state:
    st.session_state.page = "Predict a Shipment"

# =========================================================
# SIDEBAR — branding + model snapshot only (nav moved out)
# =========================================================
with st.sidebar:
    st.markdown("""
        <div class="brand-row">
            <span class="brand-icon">🛰️</span>
            <span class="brand-name">Supply Chain<br/>Delay Prediction</span>
        </div>
    """, unsafe_allow_html=True)
    st.caption("AI DELAY INTELLIGENCE  •  v1.0")
    st.divider()
    st.markdown("#### ✨ Model Snapshot")
    c1, c2 = st.columns(2)
    c1.metric("R² Score", f"{MODEL_R2*100:.1f}%")
    c2.metric("MAE", "4.13 hrs")
    c1.metric("RMSE", "5.17 hrs")
    c2.metric("Records", f"{len(raw_df):,}")

# =========================================================
# HERO SECTION
# =========================================================
st.markdown('<div class="hero-title">🚚 Supply Chain Delay Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">AI-POWERED SUPPLY CHAIN DELAY INTELLIGENCE</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""<div class="stat-card"><div class="stat-value">{len(raw_df):,}</div>
                <div class="stat-label">TOTAL SHIPMENTS</div></div>""", unsafe_allow_html=True)
with col2:
    avg_delay = raw_df['delay_duration_hours'].mean()
    st.markdown(f"""<div class="stat-card"><div class="stat-value">{avg_delay:.1f}h</div>
                <div class="stat-label">AVG DELAY</div></div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_R2*100:.1f}%</div>
                <div class="stat-label">MODEL ACCURACY (R²)</div></div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class="stat-card"><div class="stat-value">{raw_df['transport_mode'].nunique()}</div>
                <div class="stat-label">TRANSPORT MODES</div></div>""", unsafe_allow_html=True)

st.write("")

# =========================================================
# HORIZONTAL PILL NAVIGATION BAR
# =========================================================
nav_items = [
    ("🔮", "Predict a Shipment"),
    ("🧭", "Explore the Data"),
    ("🏆", "Model Leaderboard"),
    ("🕓", "My Predictions"),
]
nav_cols = st.columns(len(nav_items))
for col, (icon, label) in zip(nav_cols, nav_items):
    is_active = st.session_state.page == label
    with col:
        if is_active:
            st.markdown('<div class="navbtn-active">', unsafe_allow_html=True)
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True):
            st.session_state.page = label
            st.rerun()
        if is_active:
            st.markdown('</div>', unsafe_allow_html=True)

st.write("")
page = st.session_state.page

# =========================================================
# PAGE: PREDICT A SHIPMENT
# =========================================================
if page == "Predict a Shipment":
    st.markdown('<div class="section-header">🎯 SHIPMENT CONFIGURATION</div>', unsafe_allow_html=True)

    with st.form("shipment_form"):
        colA, colB = st.columns(2)

        with colA:
            product_category = st.selectbox("📦 Product Category", le_product.classes_)
            transport_mode = st.selectbox("🚛 Transport Mode", le_transport.classes_)
            weather_condition = st.selectbox("🌦 Weather Condition", le_weather.classes_)
            distance_km = st.number_input("📏 Distance (km)", min_value=0.0, value=500.0)
            shipment_weight = st.number_input("⚖ Shipment Weight (kg)", min_value=0.0, value=200.0)
            shipment_volume = st.number_input("📐 Shipment Volume (m³)", min_value=0.1, value=3.0)
            traffic_index = st.slider("🚦 Traffic Index", 0.0, 10.0, 5.0)
            route_complexity_score = st.slider("🗺 Route Complexity Score", 0.0, 10.0, 4.0)
            number_of_stops = st.number_input("🛑 Number of Stops", min_value=0, value=3, step=1)
            driver_experience_years = st.number_input("🧑‍✈ Driver Experience (years)", min_value=0.0, value=5.0)

        with colB:
            origin_warehouse_load = st.slider("🏭 Origin Warehouse Load", 0.0, 1.0, 0.5)
            destination_warehouse_load = st.slider("🏬 Destination Warehouse Load", 0.0, 1.0, 0.5)
            processing_time_hours = st.number_input("⏱ Processing Time (hours)", min_value=0.0, value=10.0)
            fuel_price = st.number_input("⛽ Fuel Price", min_value=0.0, value=100.0)
            holiday_flag = st.checkbox("🎉 Holiday period?")
            strike_flag = st.checkbox("✊ Strike in effect?")
            dispatch_delay_hours = st.number_input("📤 Dispatch Delay (hours)", min_value=0.0, value=2.0)
            handling_issues_count = st.number_input("⚠ Handling Issues Count", min_value=0, value=0, step=1)
            documentation_delay_flag = st.checkbox("📄 Documentation delay?")

        submitted = st.form_submit_button("🔮 PREDICT DELAY", use_container_width=True)

    if submitted:
        new_data = pd.DataFrame([{
            'product_category': product_category, 'transport_mode': transport_mode,
            'weather_condition': weather_condition, 'distance_km': distance_km,
            'shipment_weight': shipment_weight, 'shipment_volume': shipment_volume,
            'traffic_index': traffic_index, 'route_complexity_score': route_complexity_score,
            'number_of_stops': number_of_stops, 'driver_experience_years': driver_experience_years,
            'origin_warehouse_load': origin_warehouse_load, 'destination_warehouse_load': destination_warehouse_load,
            'processing_time_hours': processing_time_hours, 'fuel_price': fuel_price,
            'holiday_flag': int(holiday_flag), 'strike_flag': int(strike_flag),
            'dispatch_delay_hours': dispatch_delay_hours, 'handling_issues_count': handling_issues_count,
            'documentation_delay_flag': int(documentation_delay_flag),
        }])

        new_data['load_ratio'] = new_data['shipment_weight'] / new_data['shipment_volume']
        new_data['traffic_category'] = new_data['traffic_index'].apply(traffic_cat)
        new_data['risk_score'] = (new_data['traffic_index'] + new_data['route_complexity_score'] +
                                   new_data['handling_issues_count'] + new_data['dispatch_delay_hours'])
        new_data['weather_severity_index'] = new_data['weather_condition'].map(weather_map)

        new_data['product_category'] = le_product.transform(new_data['product_category'])
        new_data['transport_mode'] = le_transport.transform(new_data['transport_mode'])
        new_data['weather_condition'] = le_weather.transform(new_data['weather_condition'])
        new_data['traffic_category'] = le_traffic.transform(new_data['traffic_category'])

        new_data = new_data[feature_columns]
        new_data_scaled = scaler.transform(new_data)
        new_data_poly = poly.transform(new_data_scaled)

        predicted_delay = max(0, poly_model.predict(new_data_poly)[0])

        if predicted_delay < 24:
            risk, icon = "LOW", "🟢"
        elif predicted_delay < 48:
            risk, icon = "MEDIUM", "🟡"
        elif predicted_delay < 72:
            risk, icon = "HIGH", "🟠"
        else:
            risk, icon = "SEVERE", "🔴"

        st.markdown(f"""
        <div class="result-card">
            <div style="font-size:0.9rem; letter-spacing:2px; color:#ffb3c6;">PREDICTED DELAY</div>
            <div style="font-size:3rem; font-weight:800; background: linear-gradient(90deg, #ffb347, #ff5e7e);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{predicted_delay:.1f} hours</div>
            <div style="font-size:1.1rem; margin-top:10px;">{icon} Risk Level: <b>{risk}</b></div>
        </div>
        """, unsafe_allow_html=True)

        st.session_state.history.append({
            'Time': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'Product': product_category, 'Transport': transport_mode, 'Weather': weather_condition,
            'Distance (km)': distance_km, 'Predicted Delay (hrs)': round(predicted_delay, 1), 'Risk': risk
        })

# =========================================================
# PAGE: EXPLORE THE DATA
# =========================================================
elif page == "Explore the Data":
    st.markdown('<div class="section-header">🧭 DATASET EXPLORER</div>', unsafe_allow_html=True)
    st.dataframe(raw_df.head(50), use_container_width=True)

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Average Delay by Transport Mode**")
        st.bar_chart(raw_df.groupby('transport_mode')['delay_duration_hours'].mean())
    with colB:
        st.markdown("**Average Delay by Weather Condition**")
        st.bar_chart(raw_df.groupby('weather_condition')['delay_duration_hours'].mean())

# =========================================================
# PAGE: MODEL LEADERBOARD
# =========================================================
elif page == "Model Leaderboard":
    st.markdown('<div class="section-header">🏆 MODEL PERFORMANCE COMPARISON</div>', unsafe_allow_html=True)

    results = pd.DataFrame({
        'Model': ['Polynomial Regression', 'Linear Regression', 'XGBoost', 'Random Forest'],
        'MAE (hrs)': [4.13, 4.49, 4.60, 6.40],
        'RMSE (hrs)': [5.17, 5.63, 5.80, 8.06],
        'R² Score': [0.935, 0.923, 0.919, 0.843]
    })
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.markdown("**R² Score Comparison**")
    st.bar_chart(results.set_index('Model')['R² Score'])

# =========================================================
# PAGE: MY PREDICTIONS
# =========================================================
elif page == "My Predictions":
    st.markdown('<div class="section-header">🕓 PREDICTION HISTORY (this session)</div>', unsafe_allow_html=True)
    if len(st.session_state.history) == 0:
        st.info("No predictions made yet. Go to 'Predict a Shipment' to make one.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

st.divider()
st.caption("Model: Polynomial Regression | R² = 0.935 | Trained on 10,000 historical shipments")