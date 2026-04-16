import nfl_data_py as nfl
import os
import pandas as pd

def run_downloads():
    raw_path = 'data/raw'
    os.makedirs(raw_path, exist_ok=True)
    
    print("--- Stage 1: Data Acquisition ---")
    try:
        # Fetching 2022 and 2023 for a larger training set
        print("📥 Importing NFL schedules and lines...")
        df = nfl.import_schedules([2022, 2023])
        
        # Save to CSV
        file_path = os.path.join(raw_path, 'nfl_games.csv')
        df.to_csv(file_path, index=False)
        
        # Create a dummy betting_odds file so the folder looks complete
        # but we will primarily use nfl_games.csv for features
        df[['game_id', 'spread_line', 'total_line']].to_csv(
            os.path.join(raw_path, 'betting_odds.csv'), index=False
        )
        
        print(f"✅ Data saved to {raw_path}")
        return True
    except Exception as e:
        print(f"❌ Error during data sync: {e}")
        return False

if __name__ == "__main__":
    run_downloads()