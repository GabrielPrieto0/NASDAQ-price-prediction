# NASDAQ Stock Trend Prediction using LSTM

## 1. **Create & activate a virtual environment**

    python3 -m venv .venv

    source .venv/bin/activate -> Linux/Mac

    .venv\Scripts\activate -> Windows
## 2. **Install dependencies**
    pip install --upgrade pip
    pip install \
    pandas numpy \
    scikit-learn \
    tensorflow
## 1. **Running the Code**
    python main.py
This will:

Load data/nasdaq_index.csv

Compute technical indicators, normalize, build sequences

Train and evaluate an LSTM on an 80/20 chronological split

Print classification report with precision, recall, F1 scores

## 2. Threshold Tuning
Inside main.py, after getting raw probabilities from:

    probs = model.predict(X_test).flatten()
there’s a small loop to sweep thresholds between 0.40 and 0.60 by macro-F1:

    from sklearn.metrics import f1_score
    import numpy as np
    
    best_thresh, best_f1 = 0, 0
    for t in np.arange(0.40, 0.60, 0.01):
        y_tmp = (probs > t).astype(int)
        f1 = f1_score(y_test, y_tmp, average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    print(f"Best threshold = {best_thresh:.2f}, macro-F1 = {best_f1:.3f}")
Then apply:

    y_pred = (probs > best_thresh).astype(int)

for your final classification.

## 3. sCustomization
* Sequence length
  * In `main.py`, adjust `test_window` (e.g., 90, 180, 365).

* Model hyperparameters
  * In `scripts/model.py`, edit LSTM units, learning rate, dropout, epochs.

* Indicators
  * In `scripts/preprocess.py`, add/remove feature functions and update the `features` list in `main.py`.

## References 

1. Fischer, T. & Krauss, C. (2018). Deep Learning with LSTM Networks for Financial Market Predictions. 
2. Brownlee, J. (2020). How to Develop LSTM Models for Time Series Forecasting. 
3. yllvar. (2021). Stock-Prediction-LSTM (GitHub).

