import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, roc_auc_score
import os

class SportsTrainer:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
            eval_metric='logloss'
        )

    def train_and_evaluate(self, df):
        # Must match feature_engineering.py exactly
        features = ['spread_line', 'total_line', 'home_rest', 'away_rest', 'home_rolling_diff']
        X = df[features]
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"Training on {len(X_train)} games...")
        self.model.fit(X_train, y_train)
        
        # Get probability predictions
        preds = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "Log Loss": log_loss(y_test, preds),
            "AUC-ROC": roc_auc_score(y_test, preds)
        }
        
        return self.model, X_test, metrics

    def save_model(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)