import nfl_data_py as nfl
import pandas as pd
from xgboost import XGBClassifier

# 1. Load Model
model = XGBClassifier()
model.load_model('models/nfl_model_v1.json')

# 2. Fetch the LATEST schedule (automatically finds upcoming games)
print("📥 Fetching latest schedule...")
full_schedule = nfl.import_schedules([2024]) # Use current season year

# 3. Filter for "Upcoming" games (where scores are NaN)
upcoming_games = full_schedule[full_schedule['home_score'].isna()].copy()

# 4. Map the same features used in training
# (Example: using the same logic from your feature_engineering.py)
upcoming_games['home_rolling_diff'] = 0 # You would calculate this from historical data
features = ['spread_line', 'total_line', 'home_rest', 'away_rest', 'home_rolling_diff']

# 5. Bulk Predict
predictions = model.predict_proba(upcoming_games[features])[:, 1]

# 6. Display Results
upcoming_games['win_probability'] = predictions
print(upcoming_games[['gameday', 'home_team', 'away_team', 'win_probability']])