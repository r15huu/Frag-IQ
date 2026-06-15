from __future__ import annotations

import base64
from pathlib import Path

import joblib
import json
import pandas as pd
import streamlit as st

from src.features import make_prediction_row


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models/fragiq_round_win_pipeline.joblib"
COMPARISON_PATH = PROJECT_ROOT / "reports/model_comparison_pipeline.csv"
IMPORTANCE_PATH = PROJECT_ROOT / "reports/feature_importance_pipeline.csv"
METADATA_PATH = PROJECT_ROOT / "reports/training_metadata.json"
BACKGROUND_PATH = PROJECT_ROOT / "assets/fragiq-agent-background.png"

MAPS = ["Abyss", "Ascent", "Bind", "Fracture", "Haven", "Icebox", "Lotus", "Pearl", "Split", "Sunset"]
BUY_TYPES = ["Eco: 0-5k", "Semi-eco: 5-10k", "Semi-buy: 10-20k", "Full buy: 20k+"]
TEAMS = [
    "100 Thieves",
    "BBL Esports",
    "Cloud9",
    "DRX",
    "EDward Gaming",
    "FNATIC",
    "Gen.G",
    "G2 Esports",
    "NRG",
    "Paper Rex",
    "Rex Regum Qeon",
    "Sentinels",
    "T1",
    "Team Heretics",
    "Team Liquid",
    "Team Secret",
    "Xi Lai Gaming",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_report(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_background_image(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


st.set_page_config(page_title="FragIQ", page_icon="FIQ", layout="wide")

background_image = load_background_image(BACKGROUND_PATH)
background_url = "none"
if background_image:
    background_url = f"url('data:image/png;base64,{background_image}')"

style_block = """
    <style>
    :root {
        --frag-bg: #0f1117;
        --frag-panel: #171a22;
        --frag-panel-strong: #1f232d;
        --frag-line: #343946;
        --frag-text: #f3efe7;
        --frag-muted: #a5acb8;
        --frag-red: #ff4655;
        --frag-cyan: #27d7c6;
    }

    .stApp {
        background:
            linear-gradient(135deg, rgba(255, 70, 85, 0.08), transparent 28%),
            linear-gradient(315deg, rgba(39, 215, 198, 0.05), transparent 26%),
            var(--frag-bg);
        background-size: cover, cover;
        background-position: center, center;
        background-attachment: fixed;
        color: var(--frag-text);
    }

    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background-image:
            linear-gradient(rgba(15, 17, 23, 0.70), rgba(15, 17, 23, 0.88)),
            __BACKGROUND_IMAGE__;
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }

    .stApp > * {
        position: relative;
        z-index: 1;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, label, .stMarkdown, .stMetric {
        color: var(--frag-text) !important;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: var(--frag-bg);
    }

    div[data-testid="stVerticalBlock"] > div:has(.frag-section-title) {
        background: var(--frag-panel);
        border: 1px solid var(--frag-line);
        border-left: 4px solid var(--frag-red);
        padding: 1.05rem 1.1rem 1.25rem;
        clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
    }

    .frag-header {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        align-items: flex-end;
        border-bottom: 1px solid var(--frag-line);
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }

    .frag-kicker {
        color: var(--frag-red);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08rem;
        text-transform: uppercase;
    }

    .frag-title {
        color: var(--frag-text);
        font-size: 3rem;
        font-weight: 900;
        line-height: 0.95;
        margin: 0.15rem 0 0.25rem;
    }

    .frag-subtitle {
        color: var(--frag-muted);
        font-size: 1rem;
    }

    .frag-chip-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        justify-content: flex-end;
    }

    .frag-chip {
        border: 1px solid rgba(255, 70, 85, 0.45);
        color: var(--frag-text);
        background: rgba(255, 70, 85, 0.09);
        padding: 0.35rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 700;
    }

    .frag-section-title {
        color: var(--frag-text);
        font-size: 1rem;
        font-weight: 850;
        text-transform: uppercase;
        letter-spacing: 0.04rem;
        margin-bottom: 0.75rem;
    }

    .frag-prediction {
        background: linear-gradient(135deg, rgba(255, 70, 85, 0.16), rgba(31, 35, 45, 0.96));
        border: 1px solid rgba(255, 70, 85, 0.38);
        border-left: 5px solid var(--frag-red);
        padding: 1.35rem 1.5rem;
        margin: 1.25rem 0;
        clip-path: polygon(0 0, calc(100% - 18px) 0, 100% 18px, 100% 100%, 0 100%);
    }

    .frag-probability {
        color: var(--frag-text);
        font-size: 3.15rem;
        font-weight: 950;
        line-height: 1;
        margin-bottom: 0.35rem;
    }

    .frag-result {
        color: var(--frag-red);
        font-size: 1.08rem;
        font-weight: 850;
        text-transform: uppercase;
        letter-spacing: 0.06rem;
    }

    .frag-mini-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 1rem;
    }

    .frag-mini-metric {
        background: rgba(15, 17, 23, 0.65);
        border: 1px solid var(--frag-line);
        padding: 0.85rem 0.95rem;
    }

    .frag-mini-label {
        color: var(--frag-muted);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04rem;
    }

    .frag-mini-value {
        color: var(--frag-text);
        font-size: 1.25rem;
        font-weight: 850;
        margin-top: 0.15rem;
    }

    .stButton button,
    .stSelectbox [data-baseweb="select"],
    .stNumberInput input,
    .stSlider [data-testid="stTickBar"] {
        border-radius: 0 !important;
    }

    div[data-testid="stMetric"] {
        background: var(--frag-panel);
        border: 1px solid var(--frag-line);
        padding: 0.9rem;
    }

    button[data-baseweb="tab"] {
        color: var(--frag-muted);
        border-radius: 0;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--frag-text);
        border-bottom-color: var(--frag-red);
    }

    @media (max-width: 760px) {
        .frag-header {
            display: block;
        }

        .frag-chip-row {
            justify-content: flex-start;
            margin-top: 0.9rem;
        }

        .frag-title {
            font-size: 2.2rem;
        }

        .frag-probability {
            font-size: 2.35rem;
        }

        .frag-mini-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """

st.markdown(
    style_block.replace("__BACKGROUND_IMAGE__", background_url),
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="frag-header">
        <div>
            <div class="frag-kicker">Valorant Economy Model</div>
            <div class="frag-title">FragIQ</div>
            <div class="frag-subtitle">Round Win Probability Predictor</div>
        </div>
        <div class="frag-chip-row">
            <div class="frag-chip">V5 Gradient Boosting</div>
            <div class="frag-chip">Grouped Holdout 62.0%</div>
            <div class="frag-chip">Live Predictor</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("Model file is missing. Run `python -m src.train_model` first.")
    st.stop()

model = load_model()
metadata = load_metadata(METADATA_PATH)

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="frag-section-title">Round Setup</div>', unsafe_allow_html=True)
    round_number = st.slider("Round number", min_value=1, max_value=48, value=12)
    map_name = st.selectbox("Map", MAPS, index=1)
    team = st.selectbox("Team", TEAMS, index=9)
    buy_type = st.selectbox("Team buy type", BUY_TYPES, index=3)
    score_left, score_right = st.columns(2)
    with score_left:
        team_rounds_won_before = st.number_input("Team score", min_value=0, max_value=24, value=6, step=1)
    with score_right:
        opponent_rounds_won_before = st.number_input(
            "Opponent score", min_value=0, max_value=24, value=5, step=1
        )

with right:
    st.markdown('<div class="frag-section-title">Economy</div>', unsafe_allow_html=True)
    loadout_value = st.number_input("Team loadout value", min_value=0, max_value=40000, value=22000, step=500)
    remaining_credits = st.number_input("Team remaining credits", min_value=0, max_value=40000, value=4000, step=500)
    opponent_loadout_value = st.number_input(
        "Opponent loadout value", min_value=0, max_value=40000, value=18000, step=500
    )
    opponent_remaining_credits = st.number_input(
        "Opponent remaining credits", min_value=0, max_value=40000, value=3000, step=500
    )

prediction_row = make_prediction_row(
    round_number=round_number,
    map_name=map_name,
    team=team,
    buy_type=buy_type,
    loadout_value=loadout_value,
    remaining_credits=remaining_credits,
    opponent_loadout_value=opponent_loadout_value,
    opponent_remaining_credits=opponent_remaining_credits,
    team_rounds_won_before=team_rounds_won_before,
    opponent_rounds_won_before=opponent_rounds_won_before,
)

probability = model.predict_proba(prediction_row)[0][1]
prediction = "Win" if probability >= 0.5 else "Loss"
edge = abs(probability - 0.5)
confidence_label = "Low" if edge < 0.07 else "Medium" if edge < 0.15 else "High"

expected_rounds_played = max(round_number - 1, 0)
actual_rounds_played = team_rounds_won_before + opponent_rounds_won_before

if actual_rounds_played != expected_rounds_played:
    st.warning(
        "The score context does not match the selected round number. "
        "For most rounds, the two scores before the round should add up to round number minus one."
    )

loadout_advantage = prediction_row["Loadout_Value_Advantage"].iloc[0]
st.markdown(
    f"""
    <div class="frag-prediction">
        <div class="frag-result">Predicted: {prediction}</div>
        <div class="frag-probability">{probability:.1%} Win Probability</div>
        <div class="frag-mini-grid">
            <div class="frag-mini-metric">
                <div class="frag-mini-label">Loadout Advantage</div>
                <div class="frag-mini-value">{loadout_advantage:+,.0f}</div>
            </div>
            <div class="frag-mini-metric">
                <div class="frag-mini-label">Strength</div>
                <div class="frag-mini-value">{confidence_label}</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.progress(float(probability))

selected_model = metadata.get("selected_model", "Saved FragIQ model")
rows_after_feature_engineering = metadata.get("rows_after_feature_engineering")
model_caption = selected_model
if rows_after_feature_engineering:
    model_caption += f" | {rows_after_feature_engineering:,} training rows after feature engineering"

st.caption(model_caption)

tab_model, tab_features = st.tabs(["Model Results", "Feature Importance"])

with tab_model:
    if COMPARISON_PATH.exists():
        comparison = load_report(COMPARISON_PATH)
        st.bar_chart(comparison.set_index("Model")["Accuracy"])
        st.dataframe(comparison, width="stretch")
    else:
        st.info("Model comparison report has not been generated yet.")

with tab_features:
    if IMPORTANCE_PATH.exists():
        importance = load_report(IMPORTANCE_PATH).head(15)
        st.bar_chart(importance.set_index("Feature")["Importance"])
        st.dataframe(importance, width="stretch")
    else:
        st.info("Feature importance report has not been generated yet.")
