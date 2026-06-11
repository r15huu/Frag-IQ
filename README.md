# FragIQ

FragIQ is a Valorant analytics project that predicts whether a team is likely to win a round using round economy information from the Valorant Champions Tour dataset.

The project started as notebook analysis and now includes a small live app. The goal is not to claim perfect prediction. The goal is to show a complete data project: cleaning data, building features, training a model, checking results, and turning the model into something usable.

## Project Status

- Data cleaning notebook: `notebooks/01_load_data.ipynb`
- Machine learning notebook: `notebooks/02_machine_learning.ipynb`
- Reusable feature engineering: `src/features.py`
- Reproducible training script: `src/train_model.py`
- Live demo app: `app.py`
- Main app-ready model: `models/fragiq_round_win_pipeline.joblib`

## Current Model

The app uses a Gradient Boosting classifier trained on 2025 VCT round economy data.

The main features are:

- round number
- map
- team
- buy type
- team loadout value
- team remaining credits
- opponent loadout value
- opponent remaining credits
- loadout value advantage
- remaining credits advantage
- round phase flags
- economy ratio features
- previous score context before the round

The model is saved as a full scikit-learn pipeline, so preprocessing and prediction stay together.

## How To Run

Create or activate the virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Train the app-ready model:

```bash
python -m src.train_model
```

Run the live app:

```bash
streamlit run app.py
```

## Results

The original notebook found that adding opponent economy and economy advantage improved the first Random Forest model from about 58.3% accuracy to about 60.2%.

The newer training script uses a grouped train/test split by tournament, stage, match, map, and round. That keeps the two team rows from the same round together and gives a more honest evaluation.

The latest app model is V5, which adds safe previous-score context and uses tuned Gradient Boosting. Its grouped test accuracy is about 62.0%.

I also tested a V6 pressure-context feature set and several model families. The useful gains started to flatten around 62%, so the final app keeps the simpler V5 Gradient Boosting model.

Model reports are saved in:

- `reports/model_comparison_pipeline.csv`
- `reports/feature_importance_pipeline.csv`
- `reports/training_metadata.json`
- `reports/model_experiment_leaderboard.csv`
- `reports/tuning_results_single_split.csv`

## Why This Project Matters

Valorant rounds are not decided by economy alone, but economy is one of the clearest structured signals available before a round is played. FragIQ tests how much signal exists in that information.

The most useful lesson from the project is that relative economy matters more than isolated economy. A team having a high loadout value is helpful, but it means more when compared against the opponent's loadout.

## Limitations

- The model only uses economy and basic round context.
- It does not use agent composition, player form, side, strategy, map control, or kill events.
- The dataset is historical and may not fully represent future patches or metas.
- The app is a demo, not a betting tool or professional scouting system.

## Next Steps

- Add attack/defense side if it can be connected safely without leaking the result.
- Train on earlier years and test on a later year.
- Add agent composition features.
- Compare against more models and tune hyperparameters with cross-validation.
- Improve the app with examples from real matches.
