from __future__ import annotations

import numpy as np
import pandas as pd


ROUND_GROUP_COLUMNS = [
    "Tournament",
    "Stage",
    "Match Type",
    "Match Name",
    "Map",
    "Round Number",
]

V2_FEATURE_COLUMNS = [
    "Round Number",
    "Map",
    "Team",
    "Type",
    "Loadout_Value_Filled",
    "Remaining_Credits_Num",
    "Opponent_Loadout_Value",
    "Opponent_Remaining_Credits",
    "Loadout_Value_Advantage",
    "Remaining_Credits_Advantage",
]

V4_FEATURE_COLUMNS = V2_FEATURE_COLUMNS + [
    "Is_Pistol_Round",
    "Is_Second_Round",
    "Is_Bonus_Round",
    "Is_Late_Round",
    "Is_Overtime_Round",
    "Loadout_Value_Ratio",
    "Remaining_Credits_Ratio",
    "Total_Economy_Value",
    "Opponent_Total_Economy_Value",
    "Total_Economy_Advantage",
]

SCORE_CONTEXT_COLUMNS = [
    "Team_Rounds_Won_Before",
    "Opponent_Rounds_Won_Before",
    "Score_Difference_Before",
    "Total_Rounds_Played_Before",
]

V5_FEATURE_COLUMNS = V4_FEATURE_COLUMNS + SCORE_CONTEXT_COLUMNS

PRESSURE_CONTEXT_COLUMNS = [
    "Half_Number",
    "Round_In_Half",
    "Rounds_To_Win_For_Team",
    "Rounds_To_Win_For_Opponent",
    "Is_Team_Leading",
    "Is_Team_Trailing",
    "Is_Tied_Before",
    "Is_Close_Score",
    "Is_Team_Map_Point",
    "Is_Opponent_Map_Point",
    "Loadout_Advantage_Per_Round",
    "Credits_Advantage_Per_Round",
    "Has_Loadout_Advantage",
    "Has_Credit_Advantage",
    "Is_Better_Buy_Type",
    "Is_Worse_Buy_Type",
]

V6_FEATURE_COLUMNS = V5_FEATURE_COLUMNS + PRESSURE_CONTEXT_COLUMNS

CATEGORICAL_FEATURES = ["Map", "Team", "Type"]
NUMERIC_FEATURES = [column for column in V6_FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES]


def convert_credit_value(value: object) -> float:
    """Convert values like '10.2k' into 10200.0."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace(",", "")
    if text.endswith("k"):
        return float(text[:-1]) * 1000

    return float(text)


def add_basic_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    model_df["Round_Won"] = model_df["Outcome"].map({"Win": 1, "Loss": 0})
    model_df["Loadout_Value_Num"] = model_df["Loadout Value"].apply(convert_credit_value)
    model_df["Remaining_Credits_Num"] = model_df["Remaining Credits"].apply(convert_credit_value)

    loadout_median_by_type = model_df.groupby("Type")["Loadout_Value_Num"].median()
    model_df["Loadout_Value_Filled"] = model_df["Loadout_Value_Num"].fillna(
        model_df["Type"].map(loadout_median_by_type)
    )

    return model_df


def add_opponent_economy_features(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    teams_per_round = model_df.groupby(ROUND_GROUP_COLUMNS)["Team"].transform("count")
    model_df = model_df[teams_per_round == 2].copy()

    model_df["Opponent_Loadout_Value"] = (
        model_df.groupby(ROUND_GROUP_COLUMNS)["Loadout_Value_Filled"].transform("sum")
        - model_df["Loadout_Value_Filled"]
    )
    model_df["Opponent_Remaining_Credits"] = (
        model_df.groupby(ROUND_GROUP_COLUMNS)["Remaining_Credits_Num"].transform("sum")
        - model_df["Remaining_Credits_Num"]
    )
    model_df["Loadout_Value_Advantage"] = (
        model_df["Loadout_Value_Filled"] - model_df["Opponent_Loadout_Value"]
    )
    model_df["Remaining_Credits_Advantage"] = (
        model_df["Remaining_Credits_Num"] - model_df["Opponent_Remaining_Credits"]
    )

    return model_df


def add_round_phase_features(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    round_number = model_df["Round Number"]

    model_df["Is_Pistol_Round"] = round_number.isin([1, 13]).astype(int)
    model_df["Is_Second_Round"] = round_number.isin([2, 14]).astype(int)
    model_df["Is_Bonus_Round"] = round_number.isin([3, 15]).astype(int)
    model_df["Is_Late_Round"] = (round_number >= 20).astype(int)
    model_df["Is_Overtime_Round"] = (round_number > 24).astype(int)

    return model_df


def add_economy_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()

    model_df["Loadout_Value_Ratio"] = model_df["Loadout_Value_Filled"] / (
        model_df["Opponent_Loadout_Value"] + 1
    )
    model_df["Remaining_Credits_Ratio"] = model_df["Remaining_Credits_Num"] / (
        model_df["Opponent_Remaining_Credits"] + 1
    )
    model_df["Total_Economy_Value"] = (
        model_df["Loadout_Value_Filled"] + model_df["Remaining_Credits_Num"]
    )
    model_df["Opponent_Total_Economy_Value"] = (
        model_df["Opponent_Loadout_Value"] + model_df["Opponent_Remaining_Credits"]
    )
    model_df["Total_Economy_Advantage"] = (
        model_df["Total_Economy_Value"] - model_df["Opponent_Total_Economy_Value"]
    )

    return model_df


def add_score_context_features(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    team_round_columns = [
        "Tournament",
        "Stage",
        "Match Type",
        "Match Name",
        "Map",
        "Team",
    ]

    model_df = model_df.sort_values(team_round_columns + ["Round Number"]).copy()
    model_df["Team_Cumulative_Wins"] = model_df.groupby(team_round_columns)["Round_Won"].cumsum()
    model_df["Team_Rounds_Won_Before"] = (
        model_df.groupby(team_round_columns)["Team_Cumulative_Wins"].shift(1).fillna(0)
    )
    model_df["Opponent_Rounds_Won_Before"] = (
        model_df.groupby(ROUND_GROUP_COLUMNS)["Team_Rounds_Won_Before"].transform("sum")
        - model_df["Team_Rounds_Won_Before"]
    )
    model_df["Score_Difference_Before"] = (
        model_df["Team_Rounds_Won_Before"] - model_df["Opponent_Rounds_Won_Before"]
    )
    model_df["Total_Rounds_Played_Before"] = (
        model_df["Team_Rounds_Won_Before"] + model_df["Opponent_Rounds_Won_Before"]
    )

    return model_df


def add_pressure_context_features(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    round_number = model_df["Round Number"]
    team_score = model_df["Team_Rounds_Won_Before"]
    opponent_score = model_df["Opponent_Rounds_Won_Before"]

    model_df["Half_Number"] = np.select(
        [round_number <= 12, round_number <= 24],
        [1, 2],
        default=3,
    )
    model_df["Round_In_Half"] = np.where(
        round_number <= 12,
        round_number,
        np.where(round_number <= 24, round_number - 12, round_number - 24),
    )
    model_df["Rounds_To_Win_For_Team"] = (13 - team_score).clip(lower=0)
    model_df["Rounds_To_Win_For_Opponent"] = (13 - opponent_score).clip(lower=0)
    model_df["Is_Team_Leading"] = (team_score > opponent_score).astype(int)
    model_df["Is_Team_Trailing"] = (team_score < opponent_score).astype(int)
    model_df["Is_Tied_Before"] = (team_score == opponent_score).astype(int)
    model_df["Is_Close_Score"] = (model_df["Score_Difference_Before"].abs() <= 2).astype(int)
    model_df["Is_Team_Map_Point"] = (team_score >= 12).astype(int)
    model_df["Is_Opponent_Map_Point"] = (opponent_score >= 12).astype(int)
    model_df["Loadout_Advantage_Per_Round"] = (
        model_df["Loadout_Value_Advantage"] / (round_number + 1)
    )
    model_df["Credits_Advantage_Per_Round"] = (
        model_df["Remaining_Credits_Advantage"] / (round_number + 1)
    )
    model_df["Has_Loadout_Advantage"] = (model_df["Loadout_Value_Advantage"] > 0).astype(int)
    model_df["Has_Credit_Advantage"] = (model_df["Remaining_Credits_Advantage"] > 0).astype(int)

    buy_type_strength = {
        "Eco: 0-5k": 0,
        "Semi-eco: 5-10k": 1,
        "Semi-buy: 10-20k": 2,
        "Full buy: 20k+": 3,
    }
    model_df["Buy_Type_Strength"] = model_df["Type"].map(buy_type_strength).fillna(0)
    if all(column in model_df.columns for column in ROUND_GROUP_COLUMNS):
        opponent_buy_strength = (
            model_df.groupby(ROUND_GROUP_COLUMNS)["Buy_Type_Strength"].transform("sum")
            - model_df["Buy_Type_Strength"]
        )
    else:
        opponent_buy_strength = model_df["Buy_Type_Strength"]
    model_df["Is_Better_Buy_Type"] = (model_df["Buy_Type_Strength"] > opponent_buy_strength).astype(int)
    model_df["Is_Worse_Buy_Type"] = (model_df["Buy_Type_Strength"] < opponent_buy_strength).astype(int)

    return model_df


def build_model_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    model_df = add_basic_model_columns(raw_df)
    model_df = add_opponent_economy_features(model_df)
    model_df = add_round_phase_features(model_df)
    model_df = add_economy_ratio_features(model_df)
    model_df = add_score_context_features(model_df)
    model_df = add_pressure_context_features(model_df)
    model_df = model_df.dropna(subset=V6_FEATURE_COLUMNS + ["Round_Won"]).copy()
    return model_df


def make_prediction_row(
    round_number: int,
    map_name: str,
    team: str,
    buy_type: str,
    loadout_value: float,
    remaining_credits: float,
    opponent_loadout_value: float,
    opponent_remaining_credits: float,
    team_rounds_won_before: float = 0,
    opponent_rounds_won_before: float = 0,
    opponent_buy_type: str | None = None,
) -> pd.DataFrame:
    row = pd.DataFrame(
        [
            {
                "Round Number": round_number,
                "Map": map_name,
                "Team": team,
                "Type": buy_type,
                "Loadout_Value_Filled": loadout_value,
                "Remaining_Credits_Num": remaining_credits,
                "Opponent_Loadout_Value": opponent_loadout_value,
                "Opponent_Remaining_Credits": opponent_remaining_credits,
            }
        ]
    )
    row["Loadout_Value_Advantage"] = row["Loadout_Value_Filled"] - row["Opponent_Loadout_Value"]
    row["Remaining_Credits_Advantage"] = (
        row["Remaining_Credits_Num"] - row["Opponent_Remaining_Credits"]
    )
    row = add_round_phase_features(row)
    row = add_economy_ratio_features(row)
    row["Team_Rounds_Won_Before"] = team_rounds_won_before
    row["Opponent_Rounds_Won_Before"] = opponent_rounds_won_before
    row["Score_Difference_Before"] = team_rounds_won_before - opponent_rounds_won_before
    row["Total_Rounds_Played_Before"] = team_rounds_won_before + opponent_rounds_won_before
    row = add_pressure_context_features(row)

    if opponent_buy_type is not None:
        buy_type_strength = {
            "Eco: 0-5k": 0,
            "Semi-eco: 5-10k": 1,
            "Semi-buy: 10-20k": 2,
            "Full buy: 20k+": 3,
        }
        team_strength = buy_type_strength.get(buy_type, 0)
        opponent_strength = buy_type_strength.get(opponent_buy_type, 0)
        row["Is_Better_Buy_Type"] = int(team_strength > opponent_strength)
        row["Is_Worse_Buy_Type"] = int(team_strength < opponent_strength)

    return row[V6_FEATURE_COLUMNS]
