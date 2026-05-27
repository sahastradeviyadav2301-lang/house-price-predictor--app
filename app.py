"""
app.py — Hyderabad House Price Predictor
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hyderabad House Price Predictor",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1035 50%, #24243e 100%);
        min-height: 100vh;
    }

    /* ── Hero banner ── */
    .hero {
        background: linear-gradient(120deg, #e8a045 0%, #f0c060 40%, #d4863a 100%);
        border-radius: 20px;
        padding: 40px 36px 32px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 20px 60px rgba(232,160,69,0.3);
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: rgba(255,255,255,0.08);
        border-radius: 50%;
    }
    .hero::after {
        content: '';
        position: absolute;
        bottom: -60px; left: -30px;
        width: 260px; height: 260px;
        background: rgba(255,255,255,0.05);
        border-radius: 50%;
    }
    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        font-weight: 900;
        color: #1a0a00;
        margin: 0 0 6px;
        line-height: 1.15;
        position: relative; z-index: 1;
    }
    .hero-sub {
        font-size: 1rem;
        color: rgba(30,10,0,0.72);
        font-weight: 400;
        position: relative; z-index: 1;
        margin: 0;
    }
    .hero-emoji {
        font-size: 3.2rem;
        display: block;
        margin-bottom: 12px;
        position: relative; z-index: 1;
    }

    /* ── Card ── */
    .card {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 28px 28px 24px;
        margin-bottom: 20px;
    }
    .card-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #e8a045;
        margin-bottom: 18px;
    }

    /* ── Streamlit widget overrides ── */
    .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #d0cce8 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.18) !important;
        border-radius: 10px !important;
        color: #fff !important;
    }
    .stNumberInput > div > div > input {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.18) !important;
        border-radius: 10px !important;
        color: #fff !important;
    }

    /* ── Predict button ── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(120deg, #e8a045, #f0c060) !important;
        color: #1a0a00 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 24px !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 6px 24px rgba(232,160,69,0.35) !important;
        letter-spacing: 0.03em !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 32px rgba(232,160,69,0.5) !important;
    }
    .stButton > button:active {
        transform: translateY(0px) !important;
    }

    /* ── Price result ── */
    .price-box {
        background: linear-gradient(135deg, rgba(232,160,69,0.15), rgba(240,192,96,0.08));
        border: 1px solid rgba(232,160,69,0.4);
        border-radius: 16px;
        padding: 30px 28px;
        text-align: center;
        margin: 8px 0 20px;
        animation: fadeIn 0.5s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .price-label {
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #e8a045;
        margin-bottom: 10px;
    }
    .price-value {
        font-family: 'Playfair Display', serif;
        font-size: 2.6rem;
        font-weight: 900;
        color: #ffffff;
        line-height: 1.1;
    }
    .price-note {
        font-size: 0.78rem;
        color: rgba(200,195,220,0.65);
        margin-top: 10px;
    }

    /* ── Accuracy badge ── */
    .accuracy-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 30px;
        padding: 7px 16px;
        font-size: 0.82rem;
        color: #b0aad0;
        margin-bottom: 20px;
    }
    .accuracy-dot {
        width: 8px; height: 8px;
        background: #4ade80;
        border-radius: 50%;
        display: inline-block;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: rgba(180,175,210,0.4);
        font-size: 0.76rem;
        padding: 20px 0 10px;
        border-top: 1px solid rgba(255,255,255,0.06);
        margin-top: 10px;
    }

    /* ── Reset link style ── */
    .stButton.reset > button {
        background: rgba(255,255,255,0.06) !important;
        color: rgba(200,195,220,0.7) !important;
        box-shadow: none !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        padding: 9px 18px !important;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Load model artefacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base, "model", "house_price_model.pkl"))
    le    = joblib.load(os.path.join(base, "model", "label_encoder.pkl"))
    meta  = joblib.load(os.path.join(base, "model", "metadata.pkl"))
    return model, le, meta


model, le, meta = load_artifacts()
locations        = meta["locations"]
r2               = meta["r2_score"]
accuracy_pct     = round(r2 * 100, 1)


# ── Session state for reset ───────────────────────────────────────────────────
if "predicted" not in st.session_state:
    st.session_state.predicted = False
if "price" not in st.session_state:
    st.session_state.price = 0


# ── Hero banner ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <span class="hero-emoji">🏙️</span>
        <p class="hero-title">Hyderabad House<br>Price Predictor</p>
        <p class="hero-sub">ML-powered estimates for properties across the city</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Accuracy badge
st.markdown(
    f"""
    <div class="accuracy-badge">
        <span class="accuracy-dot"></span>
        Model Accuracy: {accuracy_pct}% &nbsp;|&nbsp; Linear Regression &nbsp;|&nbsp; {len(locations)} locations
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Input card ────────────────────────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">Property Details</div>', unsafe_allow_html=True)

location = st.selectbox(
    "📍 Select Location",
    options=sorted(locations),
    help="Choose the neighbourhood in Hyderabad",
)

col1, col2 = st.columns(2)
with col1:
    bhk = st.number_input(
        "🛏 BHK",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        help="Number of bedrooms",
    )
with col2:
    sqyds = st.number_input(
        "📐 Square Yards",
        min_value=5,
        max_value=500,
        value=35,
        step=1,
        help="Total area of the property",
    )

st.markdown("</div>", unsafe_allow_html=True)


# ── Predict button ────────────────────────────────────────────────────────────
predict_clicked = st.button("🔍 Predict House Price", use_container_width=True)

if predict_clicked:
    loc_encoded  = le.transform([location])[0]
    features     = np.array([[loc_encoded, bhk, sqyds]])
    predicted    = model.predict(features)[0]
    predicted    = max(predicted, 100_000)   # floor sanity check

    st.session_state.predicted = True
    st.session_state.price     = predicted
    st.session_state.location  = location
    st.session_state.bhk       = bhk
    st.session_state.sqyds     = sqyds


# ── Result display ────────────────────────────────────────────────────────────
if st.session_state.predicted:
    price  = st.session_state.price
    cr     = price / 1_00_00_000
    lac    = price / 1_00_000

    if cr >= 1:
        display = f"₹ {cr:.2f} Cr"
    else:
        display = f"₹ {lac:.1f} Lac"

    formatted = f"₹ {price:,.0f}"

    st.markdown(
        f"""
        <div class="price-box">
            <div class="price-label">Estimated House Price</div>
            <div class="price-value">{display}</div>
            <div class="price-note">{formatted} &nbsp;·&nbsp;
                {st.session_state.location}, {st.session_state.bhk} BHK,
                {st.session_state.sqyds} sq.yds
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Reset button
    with st.container():
        if st.button("↺  Reset", key="reset"):
            st.session_state.predicted = False
            st.session_state.price     = 0
            st.rerun()


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        Built with Python · Scikit-learn · Streamlit &nbsp;|&nbsp;
        Prices are estimates based on a Linear Regression model trained on sample data.
    </div>
    """,
    unsafe_allow_html=True,
)
