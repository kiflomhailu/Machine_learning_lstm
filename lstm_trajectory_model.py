"""
LSTM Model for NFL Player Trajectory Prediction
By: Kiflom Berhe
Project: NFL Big Data Bowl 2026
Date: December 12, 2025

CONTRIBUTION TO TEAM REPOSITORY:
This is Kiflom's baseline LSTM implementation for the NFL Big Data Bowl 2026 project.
This is the original version - see lstm_improved.py for the optimized version.

BASELINE CONFIGURATION:
- 500K training samples
- 8 input features
- 5-frame sequences
- 3 LSTM layers (128→64→32 units)
- StandardScaler normalization
- 30 training epochs

This version is useful for understanding the basic LSTM approach before moving to the improved version.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("NFL PLAYER TRAJECTORY PREDICTION - LSTM MODEL")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("\n[1/6] Loading data...")
# Load a manageable sample for training (adjust nrows based on your RAM)
df = pd.read_csv('merged_input_output.csv', nrows=500000)
print(f"✓ Loaded {len(df):,} rows")

# ============================================================================
# 2. DATA PREPARATION
# ============================================================================
print("\n[2/6] Preparing data...")

# Select relevant features for LSTM input
feature_columns = [
    'x_curr', 'y_curr',           # Current position
    's', 'a',                      # Speed, acceleration
    'vx_curr', 'vy_curr',         # Velocity components
    'dir_rad',                     # Direction in radians
    'dist_to_land_curr'           # Distance to ball landing
]

target_columns = ['x_future', 'y_future']  # What we want to predict

# Remove any rows with missing values
df_clean = df[feature_columns + target_columns + ['game_id', 'play_id', 'nfl_id', 'frame_id_curr']].dropna()
print(f"✓ Cleaned data: {len(df_clean):,} rows")

# ============================================================================
# 3. CREATE SEQUENCES FOR LSTM
# ============================================================================
print("\n[3/6] Creating time sequences...")

# For LSTM, we need sequences of frames
# Let's create sequences of 5 frames to predict the next position
SEQUENCE_LENGTH = 5

def create_sequences(group_df, seq_len=5):
    """Create sequences from player tracking data"""
    sequences = []
    targets = []
    
    # Sort by frame
    group_df = group_df.sort_values('frame_id_curr')
    
    # Only proceed if we have enough frames
    if len(group_df) >= seq_len:
        features = group_df[feature_columns].values
        target = group_df[target_columns].values
        
        for i in range(len(group_df) - seq_len):
            sequences.append(features[i:i+seq_len])
            targets.append(target[i+seq_len])  # Predict next position
    
    return sequences, targets

# Group by play and player to create sequences
all_sequences = []
all_targets = []

print("Creating sequences for each player in each play...")
grouped = df_clean.groupby(['game_id', 'play_id', 'nfl_id'])

count = 0
for name, group in grouped:
    seqs, targs = create_sequences(group, SEQUENCE_LENGTH)
    all_sequences.extend(seqs)
    all_targets.extend(targs)
    count += 1
    if count % 1000 == 0:
        print(f"  Processed {count} player-play combinations...")

X = np.array(all_sequences)
y = np.array(all_targets)

print(f"✓ Created sequences: X shape = {X.shape}, y shape = {y.shape}")
print(f"  (samples, time_steps, features) = ({X.shape[0]}, {X.shape[1]}, {X.shape[2]})")

# ============================================================================
# 4. NORMALIZE DATA
# ============================================================================
print("\n[4/6] Normalizing features...")

# Reshape for scaling
n_samples, n_timesteps, n_features = X.shape
X_reshaped = X.reshape(-1, n_features)

# Scale features
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_reshaped)
X_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)

# Scale targets
scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)

print("✓ Data normalized")

# ============================================================================
# 5. SPLIT DATA
# ============================================================================
print("\n[5/6] Splitting into train/validation/test sets...")

# Split: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y_scaled, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)  # 0.176 of 0.85 ≈ 0.15 of total

print(f"✓ Train set: {X_train.shape[0]:,} samples")
print(f"✓ Validation set: {X_val.shape[0]:,} samples")
print(f"✓ Test set: {X_test.shape[0]:,} samples")

# ============================================================================
# 6. BUILD LSTM MODEL
# ============================================================================
print("\n[6/6] Building LSTM model...")

model = keras.Sequential([
    # First LSTM layer with return sequences
    layers.LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, n_features)),
    layers.Dropout(0.2),
    
    # Second LSTM layer
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.2),
    
    # Third LSTM layer
    layers.LSTM(32),
    layers.Dropout(0.2),
    
    # Dense layers
    layers.Dense(16, activation='relu'),
    layers.Dense(2)  # Output: x and y coordinates
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

print("✓ Model built successfully!")
print("\nModel Architecture:")
model.summary()

# ============================================================================
# 7. TRAIN MODEL
# ============================================================================
print("\n" + "=" * 80)
print("TRAINING MODEL")
print("=" * 80)

# Callbacks
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

print("\n✓ Training completed!")

# ============================================================================
# 8. EVALUATE MODEL
# ============================================================================
print("\n" + "=" * 80)
print("EVALUATION")
print("=" * 80)

# Evaluate on test set
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\n📊 Test Results:")
print(f"   Loss (MSE): {test_loss:.4f}")
print(f"   MAE: {test_mae:.4f}")

# Make predictions
y_pred_scaled = model.predict(X_test[:1000], verbose=0)  # Predict first 1000 samples

# Inverse transform to get actual coordinates
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_actual = scaler_y.inverse_transform(y_test[:1000])

# Calculate metrics in actual coordinates
mae_x = np.mean(np.abs(y_pred[:, 0] - y_actual[:, 0]))
mae_y = np.mean(np.abs(y_pred[:, 1] - y_actual[:, 1]))
rmse = np.sqrt(np.mean((y_pred - y_actual)**2))

print(f"\n📍 Prediction Accuracy (in yards):")
print(f"   MAE for X-coordinate: {mae_x:.2f} yards")
print(f"   MAE for Y-coordinate: {mae_y:.2f} yards")
print(f"   Overall RMSE: {rmse:.2f} yards")

# ============================================================================
# 9. VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 80)
print("GENERATING VISUALIZATIONS")
print("=" * 80)

# Create figure with subplots
fig = plt.figure(figsize=(16, 12))

# Plot 1: Training History - Loss
ax1 = plt.subplot(2, 3, 1)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Training History - MAE
ax2 = plt.subplot(2, 3, 2)
plt.plot(history.history['mae'], label='Training MAE', linewidth=2)
plt.plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
plt.title('Model MAE Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Predicted vs Actual X-coordinates
ax3 = plt.subplot(2, 3, 3)
plt.scatter(y_actual[:, 0], y_pred[:, 0], alpha=0.5, s=10)
plt.plot([y_actual[:, 0].min(), y_actual[:, 0].max()], 
         [y_actual[:, 0].min(), y_actual[:, 0].max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.title('X-Coordinate: Predicted vs Actual', fontsize=14, fontweight='bold')
plt.xlabel('Actual X (yards)')
plt.ylabel('Predicted X (yards)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 4: Predicted vs Actual Y-coordinates
ax4 = plt.subplot(2, 3, 4)
plt.scatter(y_actual[:, 1], y_pred[:, 1], alpha=0.5, s=10)
plt.plot([y_actual[:, 1].min(), y_actual[:, 1].max()], 
         [y_actual[:, 1].min(), y_actual[:, 1].max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.title('Y-Coordinate: Predicted vs Actual', fontsize=14, fontweight='bold')
plt.xlabel('Actual Y (yards)')
plt.ylabel('Predicted Y (yards)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 5: Prediction Error Distribution
ax5 = plt.subplot(2, 3, 5)
errors = np.sqrt(np.sum((y_pred - y_actual)**2, axis=1))
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.axvline(errors.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors.mean():.2f}')
plt.title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
plt.xlabel('Error (yards)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 6: Sample Trajectories
ax6 = plt.subplot(2, 3, 6)
# Plot 20 sample trajectories
n_samples_to_plot = 20
for i in range(n_samples_to_plot):
    plt.plot([y_actual[i, 0], y_pred[i, 0]], 
             [y_actual[i, 1], y_pred[i, 1]], 
             'o-', alpha=0.6, markersize=8)
    plt.plot(y_actual[i, 0], y_actual[i, 1], 'go', markersize=10, label='Actual' if i == 0 else '')
    plt.plot(y_pred[i, 0], y_pred[i, 1], 'rx', markersize=10, label='Predicted' if i == 0 else '')

plt.title('Sample Trajectory Predictions', fontsize=14, fontweight='bold')
plt.xlabel('X-coordinate (yards)')
plt.ylabel('Y-coordinate (yards)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved visualization: lstm_results.png")

# Additional plot: Football field view
fig2, ax = plt.subplots(figsize=(14, 8))

# Draw field
field_length = 120
field_width = 53.3
ax.set_xlim(0, field_length)
ax.set_ylim(0, field_width)
ax.set_facecolor('#2d5016')

# Add yard lines
for x in range(0, 121, 10):
    ax.axvline(x, color='white', alpha=0.3, linewidth=1)

# Plot predictions on field
sample_indices = np.random.choice(len(y_actual), 100, replace=False)
for idx in sample_indices:
    # Actual position
    ax.plot(y_actual[idx, 0], y_actual[idx, 1], 'o', color='yellow', markersize=6, alpha=0.6)
    # Predicted position
    ax.plot(y_pred[idx, 0], y_pred[idx, 1], 'x', color='red', markersize=8, alpha=0.8)
    # Connection line
    ax.plot([y_actual[idx, 0], y_pred[idx, 0]], 
            [y_actual[idx, 1], y_pred[idx, 1]], 
            color='white', alpha=0.3, linewidth=1)

ax.plot([], [], 'o', color='yellow', markersize=10, label='Actual Position')
ax.plot([], [], 'x', color='red', markersize=10, label='Predicted Position')

ax.set_xlabel('X - Field Length (yards)', fontsize=12, color='white')
ax.set_ylabel('Y - Field Width (yards)', fontsize=12, color='white')
ax.set_title('LSTM Predictions on Football Field', fontsize=16, fontweight='bold', color='white')
ax.legend(loc='upper right', fontsize=12)
ax.tick_params(colors='white')

plt.tight_layout()
plt.savefig('field_predictions.png', dpi=300, bbox_inches='tight', facecolor='#2d5016')
print("✓ Saved visualization: field_predictions.png")

plt.show()

# ============================================================================
# 10. SAVE MODEL
# ============================================================================
print("\n" + "=" * 80)
print("SAVING MODEL")
print("=" * 80)

model.save('lstm_trajectory_model.h5')
print("✓ Model saved: lstm_trajectory_model.h5")

# Save scalers
import pickle
with open('scaler_X.pkl', 'wb') as f:
    pickle.dump(scaler_X, f)
with open('scaler_y.pkl', 'wb') as f:
    pickle.dump(scaler_y, f)
print("✓ Scalers saved: scaler_X.pkl, scaler_y.pkl")

print("\n" + "=" * 80)
print("✅ LSTM MODEL TRAINING COMPLETE!")
print("=" * 80)
print("\n📁 Generated files:")
print("   • lstm_trajectory_model.h5 - Trained model")
print("   • lstm_results.png - Training and evaluation graphs")
print("   • field_predictions.png - Predictions on football field")
print("   • scaler_X.pkl, scaler_y.pkl - Data scalers")
print("\n🎯 Model Performance:")
print(f"   • X-coordinate MAE: {mae_x:.2f} yards")
print(f"   • Y-coordinate MAE: {mae_y:.2f} yards")
print(f"   • Overall RMSE: {rmse:.2f} yards")
print("\n" + "=" * 80)
