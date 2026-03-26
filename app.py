import streamlit as st
import numpy as np
import joblib

# -------------------------------
# Load model & scaler
# -------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="Oil Price Predictor",
    page_icon="🛢️"
)

# -------------------------------
# Title
# -------------------------------
st.title("🛢️ Brent Oil Price Predictor")
st.write("Predict Brent price using ML model")

st.markdown("---")

# -------------------------------
# Inputs
# -------------------------------
st.subheader("📥 Input Features")

wti_usd = st.number_input("WTI Price (USD)", min_value=0.0, value=80.0)
wti_change = st.number_input("WTI Change (%)", value=0.0)

phase = st.selectbox("Market Phase", ["Pre-Conflict", "Conflict"])
strait = st.selectbox("Strait of Hormuz", ["Open", "Closed"])

day = st.slider("Day of Month", 1, 31, 15)
weekday = st.slider("Weekday (0=Mon, 6=Sun)", 0, 6, 2)

# -------------------------------
# Encoding (MUST match training)
# -------------------------------
phase_pre_conflict = 1 if phase == "Pre-Conflict" else 0
strait_open = 1 if strait == "Open" else 0

# -------------------------------
# Feature array (ORDER IMPORTANT)
# -------------------------------
features = np.array([[
    wti_usd,
    wti_change,
    phase_pre_conflict,
    strait_open,
    day,
    weekday
]])

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Brent Price"):
    try:
        # Scale
        features_scaled = scaler.transform(features)

        # Predict
        prediction = model.predict(features_scaled)[0]

        # Output
        st.success(f"💰 Predicted Brent Price: ${prediction:.2f}")
        st.metric("Predicted Price", f"${prediction:.2f}")

    except Exception as e:
        st.error(f"Error: {e}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit")