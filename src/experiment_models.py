from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    ROUND_GROUP_COLUMNS,
    V2_FEATURE_COLUMNS,
    V4_FEATURE_COLUMNS,
    V5_FEATURE_COLUMNS,
    V6_FEATURE_COLUMNS,
    build_model_table,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/valorant-vct-2021-2025/vct_2025/matches/eco_rounds.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"


def make_pipeline(feature_columns: list[str], model_name: str) -> Pipeline:
    categorical_features = [column for column in CATEGORICAL_FEATURES if column in feature_columns]
    numeric_features = [column for column in feature_columns if column not in categorical_features]

    dense_models = {"HistGB", "GradientBoosting"}
    scaled_models = {"LogisticRegression", "RidgeClassifier"}

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=model_name not in dense_models)
    numeric_transformer = StandardScaler() if model_name in scaled_models else "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", encoder, categorical_features),
            ("numeric", numeric_transformer, numeric_features),
        ]
    )

    if model_name == "LogisticRegression":
        model = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    elif model_name == "RidgeClassifier":
        model = RidgeClassifier(class_weight="balanced")
    elif model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "ExtraTrees":
        model = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "HistGB":
        model = HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            random_state=42,
        )
    elif model_name == "GradientBoosting":
        model = GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=3,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)

    raw_df = pd.read_csv(RAW_DATA_PATH)
    model_df = build_model_table(raw_df)
    groups = model_df[ROUND_GROUP_COLUMNS].astype(str).agg("|".join, axis=1)

    feature_sets = {
        "V2 Economy Advantage": V2_FEATURE_COLUMNS,
        "V4 Ratios": V4_FEATURE_COLUMNS,
        "V5 Score Context": V5_FEATURE_COLUMNS,
        "V6 Pressure Context": V6_FEATURE_COLUMNS,
    }
    model_names = [
        "LogisticRegression",
        "RidgeClassifier",
        "RandomForest",
        "ExtraTrees",
        "HistGB",
        "GradientBoosting",
    ]

    rows = []
    splitter = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)

    for split_number, (train_index, test_index) in enumerate(
        splitter.split(model_df, model_df["Round_Won"], groups),
        start=1,
    ):
        train_df = model_df.iloc[train_index].copy()
        test_df = model_df.iloc[test_index].copy()
        y_train = train_df["Round_Won"]
        y_test = test_df["Round_Won"]

        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(train_df[V6_FEATURE_COLUMNS], y_train)
        baseline_predictions = baseline.predict(test_df[V6_FEATURE_COLUMNS])
        rows.append(
            {
                "split": split_number,
                "feature_set": "Baseline",
                "model": "MostFrequent",
                "accuracy": accuracy_score(y_test, baseline_predictions),
                "balanced_accuracy": balanced_accuracy_score(y_test, baseline_predictions),
                "f1": f1_score(y_test, baseline_predictions, zero_division=0),
            }
        )

        for feature_set_name, feature_columns in feature_sets.items():
            for model_name in model_names:
                model = make_pipeline(feature_columns, model_name)
                model.fit(train_df[feature_columns], y_train)
                predictions = model.predict(test_df[feature_columns])
                rows.append(
                    {
                        "split": split_number,
                        "feature_set": feature_set_name,
                        "model": model_name,
                        "accuracy": accuracy_score(y_test, predictions),
                        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                        "f1": f1_score(y_test, predictions, zero_division=0),
                    }
                )
        print(f"Finished split {split_number}")

    raw_results = pd.DataFrame(rows)
    raw_results.to_csv(REPORTS_DIR / "model_experiment_results.csv", index=False)

    leaderboard = (
        raw_results.groupby(["feature_set", "model"], as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_f1=("f1", "mean"),
        )
        .sort_values(["mean_accuracy", "mean_balanced_accuracy"], ascending=False)
    )
    leaderboard.to_csv(REPORTS_DIR / "model_experiment_leaderboard.csv", index=False)

    print(leaderboard.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
