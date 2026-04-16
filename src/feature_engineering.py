import pandas as pd
import os

def prepare_data():
    raw_file = 'data/raw/nfl_games.csv'
    if not os.path.exists(raw_file):
        return None

    df = pd.read_csv(raw_file)
    
    # 1. Clean data: only finished games
    df = df.dropna(subset=['home_score', 'away_score'])
    
    # 2. Define Target (1 if Home wins)
    df['target'] = (df['home_score'] > df['away_score']).astype(int)
    
    # 3. Handle Betting Lines (Fill NaNs with averages or 0)
    df['spread_line'] = df['spread_line'].fillna(0)
    df['total_line'] = df['total_line'].fillna(df['total_line'].mean())

    # 4. Create Momentum Features (Rolling Averages)
    df = df.sort_values('gameday')
    df['home_pts_avg'] = df.groupby('home_team')['home_score'].transform(lambda x: x.rolling(3).mean())
    df['away_pts_avg'] = df.groupby('away_team')['away_score'].transform(lambda x: x.rolling(3).mean())
    
    # FIX: Create the missing column the trainer is looking for
    df['home_rolling_diff'] = df['home_pts_avg'] - df['away_pts_avg']
    
    # 5. Select Final Features
    features = [
        'spread_line', 
        'total_line', 
        'home_rest', 
        'away_rest', 
        'home_rolling_diff', 
        'target'
    ]
    
    # Drop rows where rolling average couldn't be calculated (first 3 games of season)
    final_df = df[features].dropna()
    return final_df