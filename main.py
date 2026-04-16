import os
from src.data import run_downloads
from src.feature_engineering import prepare_data
from src.trainer import SportsTrainer
from src.interpreter import explain_model

def main():
    # --- STAGE 1: DATA ---
    if not run_downloads():
        print("🛑 Data Acquisition failed.")
        return

    # --- STAGE 2: FEATURES ---
    print("\n--- Stage 2: Feature Engineering ---")
    df = prepare_data()
    if df is None or df.empty:
        print("🛑 No data found for training.")
        return
    print(f"✅ Data ready! Shape: {df.shape}")

    # --- STAGE 3: TRAINING ---
    print("\n--- Stage 3: Training & Evaluation ---")
    trainer = SportsTrainer()
    model, X_test, metrics = trainer.train_and_evaluate(df)
    
    print("\n🏆 Model Success Metrics:")
    for key, value in metrics.items():
        print(f"   {key}: {value:.4f}")

    # --- STAGE 4: INTERPRETATION ---
    print("\n--- Stage 4: SHAP Analysis ---")
    try:
        explain_model(model, X_test)
        trainer.save_model('models/nfl_model_v1.json')
        print("✅ Pipeline complete. Model and plots saved.")
    except Exception as e:
        print(f"⚠️ SHAP failed (check if matplotlib/shap are installed): {e}")

if __name__ == "__main__":
    main()