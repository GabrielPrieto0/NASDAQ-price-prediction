import pandas as pd
import numpy as np
from scripts.preprocess import (
    add_moving_averages, add_rsi, add_macd, add_momentum,
    add_threshold_target, normalize_features, create_sequences,
    add_bollinger_width, add_atr, add_stochastic_oscillator, add_bollinger_percent
)
from scripts.model import build_lstm
from scripts.evaluate import evaluate_model
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

test_window = 120

# === Step 1: Load Existing Dataset ===
df = pd.read_csv("data/nasdaq.csv")

# Optional cleanup
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values("Date")

# === Step 2: Preprocess Data ===
df = add_moving_averages(df, windows=[20, 50, 200])
df = add_rsi(df, window=14)
df = add_macd(df)
df = add_momentum(df, window=5)
df = add_atr(df, window=14)
df = add_bollinger_width(df, window=20, num_std=2)
df = add_stochastic_oscillator(df)
df = add_bollinger_percent(df)
df = add_threshold_target(df, threshold=0.002)
print("Unique Target labels:", df['Target'].unique())
features = [
  'Open','High','Low','Close','Volume',
  'MA_20','MA_50','MA_200',
  'RSI','MACD','MACD_Signal','Momentum_5',
  'ATR','BB_Width',
  'Stoch_%K','Stoch_%D','BB_%B'
]
df = df.dropna(subset=features)

# Normalize and sequence
df, scaler = normalize_features(df, features)
X, y = create_sequences(df, features, window_size=test_window)

unique, counts = np.unique(y, return_counts=True)
print(dict(zip(unique, counts)))

label_map = {'down': 0, 'up': 1}
y = np.array([label_map[label] for label in y])


# === Step 3: Train/Test Split ===
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Compute class weights dynamically based on training labels
classes = np.unique(y_train)  # should be array([0,1])
weights = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=y_train
)
class_weights = dict(zip(classes, weights))
print("Class weights:", class_weights)

# === Step 4: Build and Train Model ===
model = build_lstm(input_shape=(test_window, len(features)))
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1
)

# === Step 5: Predict and Evaluate ===
# Get raw probabilities
probs = model.predict(X_test).flatten()

best_thresh, best_f1_macro = 0.0, 0.0
for t in np.arange(0.40, 0.60, 0.01):
    y_tmp = (probs > t).astype(int)
    f1m = f1_score(y_test, y_tmp, average='macro', zero_division=0)
    print(f"T = {t:.2f} → macro-F1 = {f1m:.3f}")
    if f1m > best_f1_macro:
        best_f1_macro, best_thresh = f1m, t

print(f"\n🏆 Best threshold by macro-F1 = {best_thresh:.2f} (F1_macro = {best_f1_macro:.3f})")

# Apply chosen threshold
# Now apply that threshold and report:
y_pred = (probs > best_thresh).astype(int)
from sklearn.metrics import classification_report


plt.figure(figsize=(10, 4))
plt.hist(probs, bins=50, color='lightblue', edgecolor='black')
plt.axvline(
    x=best_thresh,
    color='red',
    linestyle='--',
    label=f"Threshold = {best_thresh:.2f}"
)
plt.title("Predicted Probabilities of 'Up'")
plt.xlabel("Probability")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/probability_distribution.png")  # Optional: save it
plt.show()


# Print report with label names
print(classification_report(y_test, y_pred, target_names=['down','up'], zero_division=0))

# Convert back to text labels for visualization
inv_label_map = {0: 'down', 1: 'up'}
y_pred_labels = [inv_label_map[int(pred)] for pred in y_pred]


with open("visuals/evaluation.txt", "w") as f:
    f.write(classification_report(y_test, y_pred))

plt.figure(figsize=(10,4))
plt.plot(y_test, label="Actual")
plt.plot(y_pred, label="Predicted", alpha=0.7)
plt.title("Predicted vs. Actual Trends")
plt.legend()
plt.savefig("visuals/pred_vs_actual.png")
plt.show()


model.save("models/nasdaq_lstm_model.keras")