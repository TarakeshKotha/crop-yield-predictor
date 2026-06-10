import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from preprocess import build_sequence_features

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Crop Yield AI",
    page_icon="🌾",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
}

.stButton > button {
    width: 100%;
    height: 55px;
    font-size: 18px;
    font-weight: bold;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("baseline_model_076.keras")

model = load_model()

scaler_seq = joblib.load("scaler_seq.pkl")
scaler_lag = joblib.load("scaler_lag.pkl")
scaler_y = joblib.load("scaler_y.pkl")

# =========================
# MAPPINGS
# =========================

state_mapping = {
    "Andhra Pradesh": 0,
    "Telangana": 1,
    "Tamil Nadu": 2,
    "Karnataka": 3,
    "Maharashtra": 4,
    "Punjab": 5,
    "Haryana": 6,
    "Uttar Pradesh": 7
}

crop_mapping = {
    "Rice": 0,
    "Wheat": 1,
    "Maize": 2,
    "Cotton": 3,
    "Sugarcane": 4,
    "Millets": 5
}

months = [
    "Jan","Feb","Mar",
    "Apr","May","Jun",
    "Jul","Aug","Sep",
    "Oct","Nov","Dec"
]

# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.title("🌾 Crop Yield AI")

    st.markdown("---")

    st.markdown("""
### Model Information

- Deep Learning Model
- BiLSTM Architecture
- Rainfall Time-Series Forecasting
- State & Crop Embeddings
""")

    st.markdown("---")

    st.info(
        """
        Model Performance

        R² = 0.766

        MAE = 121.54

        RMSE = 152.91
        """
    )

# =========================
# HEADER
# =========================

st.markdown(
    """
    <h1 style='text-align:center;color:#2E8B57'>
    🌾 Crop Yield Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center'>Deep Learning Based Agricultural Forecasting</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# =========================
# LAYOUT
# =========================

left, right = st.columns([2,1])

with left:

    st.subheader("📋 Input Parameters")

    state_name = st.selectbox(
        "Select State",
        list(state_mapping.keys())
    )

    crop_name = st.selectbox(
        "Select Crop",
        list(crop_mapping.keys())
    )

    rainfall = []

    st.subheader("🌧 Monthly Rainfall (mm)")

    cols = st.columns(4)

    for i, month in enumerate(months):

        with cols[i % 4]:

            value = st.number_input(
                month,
                min_value=0.0,
                value=50.0
            )

            rainfall.append(value)

    lag = st.number_input(
        "📈 Previous Year Yield",
        min_value=0.0,
        value=2000.0
    )

with right:

    st.subheader("📊 Model Summary")

    st.metric("States", "8")
    st.metric("Crops", "6")
    st.metric("Input Months", "12")

# =========================
# PREDICTION
# =========================

state = state_mapping[state_name]
crop = crop_mapping[crop_name]

if st.button("🚀 Predict Yield"):

    X_seq = build_sequence_features(rainfall)

    X_seq_reshaped = X_seq.reshape(-1, X_seq.shape[-1])
    X_seq_scaled = scaler_seq.transform(X_seq_reshaped)
    X_seq_scaled = X_seq_scaled.reshape(1, 12, X_seq.shape[-1])

    lag_scaled = scaler_lag.transform([[lag]])

    state_arr = np.array([state])
    crop_arr = np.array([crop])

    pred_scaled = model.predict(
        [X_seq_scaled, state_arr, crop_arr, lag_scaled],
        verbose=0
    )

    pred_real = scaler_y.inverse_transform(pred_scaled)

    st.markdown("---")

    st.metric(
        label="🌾 Predicted Yield",
        value=f"{pred_real[0][0]:.2f}"
    )

    st.success(
        "Prediction generated successfully."
    )

    st.info(
        "Prediction uses rainfall sequence, crop type, location, and historical yield."
    )

    st.subheader("📈 Rainfall Trend")

    rain_df = pd.DataFrame({
        "Month": months,
        "Rainfall": rainfall
    })

    st.line_chart(
        rain_df.set_index("Month")
    )