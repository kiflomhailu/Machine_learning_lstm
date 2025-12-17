"""
NFL Player Tracking Data Explorer
By: Kiflom Berhe
Project: NFL Big Data Bowl 2026

CONTRIBUTION TO TEAM REPOSITORY:
This script was created by Kiflom to explore and understand the NFL tracking dataset
before building the LSTM model. It provides insights into:
- Dataset structure and dimensions
- Feature distributions
- Player position patterns
- Data quality checks

This exploration informed the feature selection and model design for the LSTM implementation.
"""

import pandas as pd
import numpy as np

# Load a sample of the data (first 100,000 rows for speed)
print("Loading data sample...")
df = pd.read_csv('merged_input_output.csv', nrows=100000)

print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)

print(f"\n📊 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"💾 Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB (for this sample)")

print("\n" + "=" * 80)
print("COLUMN INFORMATION")
print("=" * 80)

# Group columns by category
identification_cols = ['game_id', 'play_id', 'nfl_id', 'week', 'player_to_predict']
player_info_cols = ['player_name', 'player_position', 'player_side', 'player_role', 
                    'player_height', 'player_weight', 'player_birth_date']
current_frame_cols = ['frame_id_curr', 'x_curr', 'y_curr', 's', 'a', 'dir', 'o', 
                      'vx_curr', 'vy_curr', 'dir_rad']
future_frame_cols = ['frame_id_future', 'x_future', 'y_future', 'frame_offset']
context_cols = ['play_direction', 'absolute_yardline_number', 'ball_land_x', 
                'ball_land_y', 'dist_to_land_curr', 'num_frames_output']

print("\n🏷️  IDENTIFICATION & CONTEXT:")
for col in identification_cols:
    if col in df.columns:
        print(f"   • {col}: {df[col].nunique():,} unique values")

print("\n👤 PLAYER INFORMATION:")
for col in player_info_cols:
    if col in df.columns:
        if col == 'player_name':
            print(f"   • {col}: {df[col].nunique()} unique players")
        elif col == 'player_position':
            print(f"   • {col}: {df[col].unique().tolist()}")
        else:
            print(f"   • {col}")

print("\n📍 CURRENT FRAME DATA (Input Features):")
for col in current_frame_cols:
    if col in df.columns:
        print(f"   • {col}: min={df[col].min():.2f}, max={df[col].max():.2f}, mean={df[col].mean():.2f}")

print("\n🎯 FUTURE FRAME DATA (Prediction Targets):")
for col in future_frame_cols:
    if col in df.columns:
        if col == 'frame_offset':
            print(f"   • {col}: Predicting {df[col].min():.0f} to {df[col].max():.0f} frames ahead")
        else:
            print(f"   • {col}: min={df[col].min():.2f}, max={df[col].max():.2f}")

print("\n" + "=" * 80)
print("DATA SAMPLE")
print("=" * 80)
print("\n🔍 First few rows:")
print(df.head(3).to_string())

print("\n" + "=" * 80)
print("KEY STATISTICS")
print("=" * 80)

print(f"\n🎮 Unique Games: {df['game_id'].nunique()}")
print(f"🏈 Unique Plays: {df['play_id'].nunique()}")
print(f"👥 Unique Players: {df['player_name'].nunique()}")
print(f"⚡ Players to Predict: {df['player_to_predict'].sum()} instances")

print("\n📊 Player Positions Distribution:")
position_counts = df['player_position'].value_counts()
for pos, count in position_counts.head(10).items():
    print(f"   {pos}: {count:,} ({count/len(df)*100:.1f}%)")

print("\n⚔️  Offensive vs Defensive:")
side_counts = df['player_side'].value_counts()
for side, count in side_counts.items():
    print(f"   {side}: {count:,} ({count/len(df)*100:.1f}%)")

print("\n" + "=" * 80)
print("UNDERSTANDING THE DATA STRUCTURE")
print("=" * 80)

print("""
🎯 PURPOSE: Predict future player positions using LSTM models

📝 HOW IT WORKS:
   • Each row = one prediction task
   • INPUT: Current position (x_curr, y_curr), velocity (vx, vy), 
            speed (s), acceleration (a), direction (dir)
   • OUTPUT: Future position (x_future, y_future) at a specific frame
   
🔄 MULTIPLE PREDICTIONS PER PLAYER:
   • Same player appears multiple times for different future frames
   • frame_offset shows how many frames ahead to predict (1-21 frames)
   
🏈 FOOTBALL CONTEXT:
   • Field coordinates: x (length), y (width)
   • play_direction: which way the play is going
   • ball_land_x/y: where the ball will land
   • dist_to_land_curr: how far player is from ball landing spot

💡 KEY FEATURES FOR LSTM:
   ✓ Position: (x_curr, y_curr)
   ✓ Velocity: (vx_curr, vy_curr)
   ✓ Speed & Acceleration: (s, a)
   ✓ Direction & Orientation: (dir, o)
   ✓ Context: distance to ball, play direction
""")

print("\n" + "=" * 80)
print("NEXT STEPS")
print("=" * 80)

print("""
📚 To work with this data:

1. Load data in chunks (it's 971 MB!):
   df = pd.read_csv('merged_input_output.csv', chunksize=10000)

2. Split by player/play for time series:
   Group by (game_id, play_id, nfl_id, frame_id_curr)

3. Create sequences for LSTM:
   Sort by frame_id_curr, create windows of past frames

4. Normalize features:
   Scale positions, velocities, and other numeric features

5. Train/Test split:
   Split by games or plays to avoid data leakage
""")

print("\n✅ Exploration complete!\n")
