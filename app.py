import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "laptop_price_ann_model.keras"
SCALER_PATH = BASE / "scaler.pkl"
FEATURES_PATH = BASE / "features_list.pkl"

CAT_COLS = ["Company", "TypeName", "ScreenResolution", "Cpu", "Memory", "Gpu", "OpSys"]
OTHER = "Other (baseline)"
DEFAULT_EUR_INR = 105.0

# ─────────────────────────────────────────────────────────────
# Custom CSS — compact professional theme
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Hide sidebar & collapsed control ── */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}

    /* ── Global spacing (tighter) ── */
    .block-container {padding-top: 1rem; padding-bottom: 1.5rem; max-width: 1280px;}
    div[data-testid="stVerticalBlock"] > div {gap: 0.6rem;}

    /* ── Hero banner (compact) ── */
    .hero {
        padding: 1.6rem 1.9rem;
        border-radius: 20px;
        margin-bottom: 0.9rem;
        background: radial-gradient(circle at 15% 20%, #6366f1 0%, #7c3aed 45%, #db2777 100%);
        color: white;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(124,58,237,.30);
    }
    .hero:after {
        content: "";
        position: absolute;
        right: -70px; top: -70px;
        width: 220px; height: 220px;
        border-radius: 50%;
        background: rgba(255,255,255,.10);
    }
    .hero:before {
        content: "";
        position: absolute;
        left: -35px; bottom: -50px;
        width: 150px; height: 150px;
        border-radius: 50%;
        background: rgba(255,255,255,.06);
    }
    .hero h1 {margin:0; font-size:2.1rem; font-weight:800; letter-spacing:-.5px;}
    .hero p {margin:.35rem 0 0; opacity:.92; font-size:.98rem; max-width:600px; line-height:1.45;}
    .hero .pill {
        display:inline-block; margin-top:.7rem; padding:.28rem .85rem;
        border-radius:999px; font-size:.76rem; font-weight:600;
        background: rgba(255,255,255,.18); backdrop-filter: blur(4px);
        border: 1px solid rgba(255,255,255,.25);
    }

    /* ── Section titles ── */
    .section-title {
        display:flex; align-items:center; gap:.5rem;
        font-weight:700; font-size:1.02rem; margin:0 0 .3rem;
    }

    /* ── Badges / chips ── */
    .badge {
        display:inline-block; padding:.26rem .75rem; border-radius:999px;
        font-size:.78rem; font-weight:600;
        background: rgba(124,58,237,.14); color:#7c3aed;
        border:1px solid rgba(124,58,237,.30);
        margin:.12rem .25rem .12rem 0;
    }

    /* ── Price result card (compact) ── */
    .price-card {
        padding: 1.6rem 1.2rem; border-radius: 20px; text-align:center;
        margin-top:.2rem;
        background: linear-gradient(145deg, rgba(99,102,241,.12), rgba(219,39,119,.12));
        border: 1px solid rgba(124,58,237,.35);
        animation: fadeIn .45s ease;
    }
    @keyframes fadeIn {from {opacity:0; transform:translateY(8px);} to {opacity:1; transform:translateY(0);}}
    .price-card .label {
        text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; opacity:.7;
    }
    .price-card .big {
        font-size:3rem; font-weight:800; line-height:1.1; margin:.2rem 0;
        background: linear-gradient(90deg,#6366f1,#db2777);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    }
    .price-card .sub {opacity:.75; margin-top:.1rem; font-size:.88rem;}
    .price-card .tier {
        display:inline-block; margin-top:.7rem; padding:.28rem 1rem;
        border-radius:999px; font-weight:700; font-size:.85rem; color:white;
        background: linear-gradient(90deg,#6366f1,#db2777);
    }

    /* ── Primary button ── */
    div.stButton > button {
        height: 2.9rem; font-size: 1.05rem; font-weight: 700; border-radius: 12px;
        background: linear-gradient(90deg,#6366f1,#db2777);
        color: white; border: none;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(124,58,237,.4);
    }

    /* ── Metric strip (compact) ── */
    .metric-strip {
        display:flex; gap:.7rem; flex-wrap:wrap; margin-top:.7rem;
    }
    .metric-box {
        flex:1; min-width:130px; padding:.7rem 1rem; border-radius:14px;
        background: rgba(124,58,237,.07);
        border: 1px solid rgba(124,58,237,.20);
    }
    .metric-box .k {font-size:.72rem; opacity:.65; text-transform:uppercase; letter-spacing:.07em;}
    .metric-box .v {font-size:1.15rem; font-weight:700; margin-top:.15rem;}

    /* ── Streamlit element tweaks ── */
    div[data-testid="stExpander"] {margin-top: .2rem;}
    div[data-testid="stExpander"] details {border-radius: 12px !important;}
    div[data-testid="stCaptionContainer"] {margin: 0; padding: 0;}
    hr {margin: .2rem 0 !important;}

    /* ── Hide Streamlit default footer ── */
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────
# Artifact loading
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        features = pickle.load(f)
    return model, scaler, [str(c) for c in list(features)]


def parse_features(features):
    cat_options = {c: [] for c in CAT_COLS}
    numeric = []
    for f in features:
        if f == "Price_euros":
            continue
        for c in CAT_COLS:
            if f.startswith(c + "_"):
                cat_options[c].append(f[len(c) + 1:])
                break
        else:
            numeric.append(f)
    return cat_options, numeric


def tier_for(eur):
    if eur < 500:
        return "💸 Budget"
    if eur < 900:
        return "👍 Mid-range"
    if eur < 1500:
        return "🚀 Premium"
    return "👑 Flagship"


def cat_input(label, col, container):
    opts = sorted(cat_options.get(col, []))
    if not opts:
        return None
    return container.selectbox(label, opts + [OTHER], key=col)


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero">'
    "<h1>💻 Laptop Price Predictor</h1>"
    "<p>Configure your ideal laptop and let our neural network estimate its market price.</p>"
    '<span class="pill">⚡ Instant &nbsp;·&nbsp; 🧠 Deep learning &nbsp;·&nbsp; ₹ INR</span>'
    "</div>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Validate artifacts
# ─────────────────────────────────────────────────────────────
missing = [p.name for p in (MODEL_PATH, SCALER_PATH, FEATURES_PATH) if not p.exists()]
if missing:
    st.error(f"Missing files next to app.py: {', '.join(missing)}")
    st.stop()

model, scaler, features = load_artifacts()
cat_options, numeric_feats = parse_features(features)

choices, numeric_vals = {}, {}

# ─────────────────────────────────────────────────────────────
# Input form
# ─────────────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown(
        '<div class="section-title">🛠️ Configure your laptop</div>',
        unsafe_allow_html=True,
    )

    # ── Row 1: identity ──
    st.caption("Identity & display")
    c1, c2, c3, c4 = st.columns(4)
    choices["Company"] = cat_input("Brand", "Company", c1)
    choices["TypeName"] = cat_input("Laptop type", "TypeName", c2)
    choices["OpSys"] = cat_input("Operating system", "OpSys", c3)
    choices["ScreenResolution"] = cat_input("Screen resolution", "ScreenResolution", c4)

    # ── Row 2: internals ──
    st.caption("Performance & storage")
    c1, c2, c3, c4 = st.columns(4)
    choices["Cpu"] = cat_input("Processor (CPU)", "Cpu", c1)
    choices["Gpu"] = cat_input("Graphics (GPU)", "Gpu", c2)
    choices["Memory"] = cat_input("Storage (Memory)", "Memory", c3)
    if "Ram" in numeric_feats:
        with c4:
            numeric_vals["Ram"] = st.select_slider(
                "RAM (GB)",
                options=[2, 4, 6, 8, 12, 16, 24, 32, 64],
                value=8,
            )

    # ── Row 3: physical ──
    st.caption("Size & weight")
    extras = [f for f in numeric_feats if f not in ("Ram", "Inches", "Weight")]

    if extras:
        cols = st.columns(2 + len(extras))
        c1, c2, rest = cols[0], cols[1], cols[2:]
    else:
        c1, c2 = st.columns(2)
        rest = []

    if "Inches" in numeric_feats:
        numeric_vals["Inches"] = c1.slider("Screen size (inches)", 10.0, 18.4, 15.6, 0.1)
    if "Weight" in numeric_feats:
        numeric_vals["Weight"] = c2.slider("Weight (kg)", 0.7, 4.7, 2.0, 0.05)
    for col, f in zip(rest, extras):
        numeric_vals[f] = col.number_input(f, value=0.0)

# ─────────────────────────────────────────────────────────────
# Advanced settings
# ─────────────────────────────────────────────────────────────
with st.expander("⚙️ Advanced settings"):
    a1, a2 = st.columns(2)
    rate = a1.number_input(
        "EUR → INR rate",
        value=DEFAULT_EUR_INR,
        step=0.5,
        help="Approximate rate, not live. Edit to match today's rate.",
    )
    log_target = a2.checkbox(
        "Model predicts log(price)",
        value=False,
        help="Tick only if you trained on np.log(Price_euros).",
    )

# ─────────────────────────────────────────────────────────────
# Predict button
# ─────────────────────────────────────────────────────────────
predict = st.button("🔮 Predict price", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Prediction & results
# ─────────────────────────────────────────────────────────────
if predict:
    try:
        # Build input row
        row = pd.DataFrame(np.zeros((1, len(features))), columns=features)
        for f, v in numeric_vals.items():
            row.loc[0, f] = float(v)
        for col, val in choices.items():
            if val and val != OTHER:
                name = f"{col}_{val}"
                if name in row.columns:
                    row.loc[0, name] = 1.0

        # Apply scaler
        scaled = row.copy()
        n_in = getattr(scaler, "n_features_in_", None)
        names = getattr(scaler, "feature_names_in_", None)
        if names is not None and all(n in scaled.columns for n in names):
            cols = list(names)
            scaled[cols] = scaler.transform(scaled[cols])
        elif n_in == len(numeric_feats):
            scaled[numeric_feats] = scaler.transform(scaled[numeric_feats].values)
        elif n_in == len(features):
            scaled = pd.DataFrame(scaler.transform(scaled.values), columns=features)
        else:
            raise ValueError(f"Scaler expects {n_in} features but the app has {len(features)}.")

        # Predict
        pred_eur = float(np.ravel(model.predict(scaled.values, verbose=0))[0])
        if log_target:
            pred_eur = float(np.exp(pred_eur))
        pred_eur = max(pred_eur, 0.0)
        inr = pred_eur * rate

        # Result card
        st.markdown(
            f"""
            <div class="price-card">
                <div class="label">Estimated price</div>
                <div class="big">₹{inr:,.0f}</div>
                <div class="sub">Likely range: ₹{inr*0.9:,.0f} – ₹{inr*1.1:,.0f}</div>
                <div class="tier">{tier_for(pred_eur)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Spec chips
        chips = [str(v) for v in choices.values() if v and v != OTHER]
        if "Ram" in numeric_vals:
            chips.append(f"{numeric_vals['Ram']} GB RAM")
        if "Inches" in numeric_vals:
            chips.append(f"{numeric_vals['Inches']}\"")
        if "Weight" in numeric_vals:
            chips.append(f"{numeric_vals['Weight']} kg")

        st.markdown(
            "<div style='margin-top:.6rem'>"
            + "".join(f'<span class="badge">{c}</span>' for c in chips)
            + "</div>",
            unsafe_allow_html=True,
        )

        # Metric strip
        st.markdown(
            f"""
            <div class="metric-strip">
                <div class="metric-box">
                    <div class="k">Model output</div>
                    <div class="v">€{pred_eur:,.0f}</div>
                </div>
                <div class="metric-box">
                    <div class="k">Exchange rate</div>
                    <div class="v">₹{rate:g}/€</div>
                </div>
                <div class="metric-box">
                    <div class="k">Confidence band</div>
                    <div class="v">±10%</div>
                </div>
                <div class="metric-box">
                    <div class="k">Tier</div>
                    <div class="v">{tier_for(pred_eur)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"Model output: €{pred_eur:,.0f}, converted at ₹{rate:g} per euro. "
            "The range is a rough ±10% band, not a statistical confidence interval."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ─────────────────────────────────────────────────────────────
# Debug (collapsed)
# ─────────────────────────────────────────────────────────────
with st.expander("🛠️ Debug: model features"):
    st.write(f"**{len(features)}** features expected by the model")
    st.write("**Numeric features:**", numeric_feats)
    st.write("**Categorical feature counts:**", {c: len(v) for c, v in cat_options.items()})