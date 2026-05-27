#!/usr/bin/env python3
"""
train_model.py  —  Nadi Chikitsak ML Pipeline
=============================================

STEP 1: Load the real PPG_Dataset.csv (2000 raw time-steps + Label)
STEP 2: Extract clinically meaningful features (HR, HRV, Amplitude, etc.)
STEP 3: Train Random Forest classifier  → ML Prediction (Normal / MI)
STEP 4: Rule-based Disorder Interpretation (Tachycardia, Bradycardia, Stress …)
STEP 5: Ayurvedic Dosha Mapping (Vata / Pitta / Kapha)
STEP 6: Save model + scaler for use in predict.py

Usage:
  py -3 scripts/train_model.py
"""

import os
import json
import pickle

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE       = r"d:\Nadi 2"
CSV_PATH   = os.path.join(BASE, "PPG_Dataset.csv")
MODEL_PATH = os.path.join(BASE, "libs", "ppg_model.pkl")
SCALER_PATH= os.path.join(BASE, "libs", "ppg_scaler.pkl")
META_PATH  = os.path.join(BASE, "libs", "ppg_meta.json")
os.makedirs(os.path.join(BASE, "libs"), exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1 — Load dataset
# ─────────────────────────────────────────────
print("📂  Loading PPG_Dataset.csv …")
df = pd.read_csv(CSV_PATH)
print(f"    Shape: {df.shape}")
print(f"    Labels: {df['Label'].value_counts().to_dict()}")

# Raw signal columns are everything except 'Label'
signal_cols = [c for c in df.columns if c != "Label"]
X_raw = df[signal_cols].values          # (2576, 2000)
y_str = df["Label"].values              # ['MI', 'Normal', …]

# ─────────────────────────────────────────────
# STEP 2 — Feature Extraction from raw PPG
# ─────────────────────────────────────────────
SAMPLE_RATE = 125   # Hz — Kaggle PPG dataset standard

def extract_features(signal: np.ndarray, fs: int = SAMPLE_RATE) -> dict:
    """
    From a raw PPG array compute clinical + morphological features.
    """
    x = np.asarray(signal, dtype=float)
    x_norm = x - np.mean(x)                         # detrend

    n = len(x_norm)
    min_dist = max(1, int(0.35 * fs))
    prom     = max((x_norm.max() - x_norm.min()) * 0.15, 1e-6)
    peaks, _ = find_peaks(x_norm, distance=min_dist, prominence=prom)

    # — Heart Rate ——————————————————————
    if peaks.size >= 2:
        rr        = np.diff(peaks) / float(fs)
        mean_rr   = float(np.mean(rr))
        hr        = round(60.0 / mean_rr, 2) if mean_rr > 0 else 0.0
        hrv_sdnn  = round(float(np.std(rr)) * 1000.0, 2)
    else:
        hr, hrv_sdnn = 0.0, 0.0

    # — Dominant Frequency (FFT) ——————————
    freqs   = np.fft.rfftfreq(n, d=1.0 / fs)
    spec    = np.abs(np.fft.rfft(x_norm * np.hanning(n)))
    band    = (freqs >= 0.5) & (freqs <= 4.0)
    dom_freq = float(freqs[band][np.argmax(spec[band])]) if np.any(band) else 0.0

    # — Amplitude ————————————————————————
    valleys, _ = find_peaks(-x_norm, distance=min_dist, prominence=prom)
    amps = []
    for p in peaks:
        lv = valleys[valleys < p]
        if lv.size:
            amps.append(x_norm[p] - x_norm[lv[-1]])
    amplitude = round(float(np.mean(amps)), 4) if amps else 0.0

    # — Pulse Width ——————————————————————
    if peaks.size >= 1:
        try:
            widths_samp  = peak_widths(x_norm, peaks, rel_height=0.5)[0]
            pulse_width  = round(float(np.mean(widths_samp)) / float(fs), 4)
        except Exception:
            pulse_width  = 0.0
    else:
        pulse_width = 0.0

    # — SpO2 proxy (AC/DC ratio) ————————
    dc       = float(np.mean(np.abs(x)))
    ac       = float(np.std(x))
    spo2_proxy = round(min(100.0, 95.0 + (ac / (dc + 1e-9)) * 10), 2)

    # — Waveform stats ———————————————————
    skewness = float(pd.Series(x_norm).skew())
    kurtosis = float(pd.Series(x_norm).kurt())

    return {
        "hr":          hr,
        "hrv":         hrv_sdnn,
        "dom_freq":    dom_freq,
        "amplitude":   amplitude,
        "pulse_width": pulse_width,
        "spo2_proxy":  spo2_proxy,
        "skewness":    round(skewness, 4),
        "kurtosis":    round(kurtosis, 4),
        "n_peaks":     int(peaks.size),
    }

print("\n🔬  Extracting features from 2576 PPG signals …  (may take ~1 min)")
features = [extract_features(row) for row in X_raw]
feat_df  = pd.DataFrame(features)
print("    Feature columns:", feat_df.columns.tolist())
print(feat_df.describe().round(3))

# ─────────────────────────────────────────────
# STEP 3 — Train ML Model
# ─────────────────────────────────────────────
le = LabelEncoder()
y  = le.fit_transform(y_str)          # Normal→1, MI→0 (sorted alphabetically)

X = feat_df.values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\n🤖  Training Random Forest …")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\n✅  Accuracy : {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importances
fi = pd.Series(model.feature_importances_, index=feat_df.columns)
print("\n📊  Feature Importances:")
print(fi.sort_values(ascending=False).round(4))

# ─────────────────────────────────────────────
# STEP 4 — Rule-based Disorder Interpretation
# ─────────────────────────────────────────────
def interpret_disorder(hr, hrv, spo2_proxy):
    """Clinical disorder rule engine."""
    if hr > 100:
        return "Tachycardia"
    elif hr < 60 and hr > 0:
        return "Bradycardia"
    elif hrv < 50:
        return "Stress / Autonomic Imbalance"
    elif spo2_proxy < 92:
        return "Respiratory Issue"
    else:
        return "Normal"

# ─────────────────────────────────────────────
# STEP 5 — Ayurvedic Dosha Mapping
# ─────────────────────────────────────────────
def map_dosha(hr, hrv):
    """Ayurvedic prakriti classification."""
    if hrv > 150:
        return "Vata"       # erratic, airy
    elif hr > 85:
        return "Pitta"      # sharp, intense
    else:
        return "Kapha"      # slow, steady

# ─────────────────────────────────────────────
#  Demo — run full pipeline on a sample patient
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  🧪  DEMO — Full Patient Pipeline")
print("="*55)

sample_signal = X_raw[0]
sample_feat   = extract_features(sample_signal)
feat_vec      = scaler.transform([list(sample_feat.values())])
ml_label_idx  = model.predict(feat_vec)[0]
ml_label      = le.inverse_transform([ml_label_idx])[0]
ml_proba      = model.predict_proba(feat_vec)[0]

disorder = interpret_disorder(
    sample_feat["hr"],
    sample_feat["hrv"],
    sample_feat["spo2_proxy"]
)
dosha = map_dosha(sample_feat["hr"], sample_feat["hrv"])

print(f"\n  HR           : {sample_feat['hr']} BPM")
print(f"  HRV (SDNN)   : {sample_feat['hrv']} ms")
print(f"  SpO2 (proxy) : {sample_feat['spo2_proxy']} %")
print(f"  Amplitude    : {sample_feat['amplitude']}")
print(f"  Pulse Width  : {sample_feat['pulse_width']} s")
print()
print(f"  ── Patient Result ──────────────────────")
print(f"  ML Prediction : {ml_label}  (conf: {max(ml_proba)*100:.1f}%)")
print(f"  Disorder      : {disorder}")
print(f"  Dosha         : {dosha}")
print(f"  ────────────────────────────────────────")

# ─────────────────────────────────────────────
# STEP 6 — Save model, scaler, metadata
# ─────────────────────────────────────────────
with open(MODEL_PATH,  "wb") as f: pickle.dump(model,  f)
with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)

meta = {
    "classes":      le.classes_.tolist(),
    "feature_cols": feat_df.columns.tolist(),
    "accuracy":     round(acc, 4),
    "sample_rate":  SAMPLE_RATE,
    "n_estimators": 200,
}
with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n💾  Model  saved → {MODEL_PATH}")
print(f"💾  Scaler saved → {SCALER_PATH}")
print(f"💾  Meta   saved → {META_PATH}")
print("\n🏁  Done! Now run:  py -3 scripts/predict.py")
