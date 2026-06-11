from __future__ import annotations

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


st.set_page_config(page_title="FragIQ", page_icon="FIQ", layout="wide")

st.title("FragIQ")
st.caption("Valorant round win probability from economy context")

if not MODEL_PATH.exists():
    st.error("Model file is missing. Run `python -m src.train_model` first.")
    st.stop()

model = load_model()
metadata = load_metadata(METADATA_PATH)

left, right = st.columns([1, 1])

with left:
    st.subheader("Round Setup")
    round_number = st.slider("Round number", min_value=1, max_value=48, value=12)
    map_name = st.selectbox("Map", MAPS, index=1)
    team = st.selectbox("Team", TEAMS, index=9)
    buy_type = st.selectbox("Team buy type", BUY_TYPES, index=3)
    team_rounds_won_before = st.number_input(
        "Team rounds won before this round", min_value=0, max_value=24, value=6, step=1
    )
    opponent_rounds_won_before = st.number_input(
        "Opponent rounds won before this round", min_value=0, max_value=24, value=5, step=1
    )

with right:
    st.subheader("Economy")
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

st.divider()

if actual_rounds_played != expected_rounds_played:
    st.warning(
        "The score context does not match the selected round number. "
        "For most rounds, the two scores before the round should add up to round number minus one."
    )

metric_left, metric_mid, metric_right, metric_fourth = st.columns(4)
metric_left.metric("Predicted outcome", prediction)
metric_mid.metric("Win probability", f"{probability:.1%}")
metric_right.metric(
    "Loadout advantage",
    f"{prediction_row['Loadout_Value_Advantage'].iloc[0]:,.0f}",
)
metric_fourth.metric("Prediction strength", confidence_label)

st.progress(float(probability))

tab_summary, tab_predict, tab_model, tab_features = st.tabs(
    ["Summary", "Input Row", "Model Results", "Feature Importance"]
)

with tab_summary:
    selected_model = metadata.get("selected_model", "Saved FragIQ model")
    rows_after_feature_engineering = metadata.get("rows_after_feature_engineering")
    summary_left, summary_right = st.columns(2)
    with summary_left:
        st.subheader("Model")
        st.write(selected_model)
        if rows_after_feature_engineering:
            st.metric("Training rows after feature engineering", f"{rows_after_feature_engineering:,}")
    with summary_right:
        st.subheader("Read")
        st.write(
            "The prediction is strongest when the probability is far from 50%. "
            "Close calls should be treated as toss-up rounds."
        )

with tab_predict:
    st.dataframe(prediction_row, use_container_width=True)

with tab_model:
    if COMPARISON_PATH.exists():
        comparison = load_report(COMPARISON_PATH)
        st.bar_chart(comparison.set_index("Model")["Accuracy"])
        st.dataframe(comparison, use_container_width=True)
    else:
        st.info("Model comparison report has not been generated yet.")

with tab_features:
    if IMPORTANCE_PATH.exists():
        importance = load_report(IMPORTANCE_PATH).head(15)
        st.bar_chart(importance.set_index("Feature")["Importance"])
        st.dataframe(importance, use_container_width=True)
    else:
        st.info("Feature importance report has not been generated yet.")
