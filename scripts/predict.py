#!/usr/bin/env python3
"""
predict.py  —  Nadi Chikitsak Inference Script
===============================================

Run a full prediction on any PPG sample from PPG_Dataset.csv
OR pass manual vitals (hr, hrv, spo2) for a quick demo.

Usage:
  py -3 scripts/predict.py                    # auto demo (first sample)
  py -3 scripts/predict.py --index 100        # sample at row 100
  py -3 scripts/predict.py --hr 105 --hrv 35 --spo2 94  # manual input
"""

import os
import sys
import json
import pickle
import argparse

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

BASE        = r"d:\Nadi 2"
CSV_PATH    = os.path.join(BASE, "PPG_Dataset.csv")
MODEL_PATH  = os.path.join(BASE, "libs", "ppg_model.pkl")
SCALER_PATH = os.path.join(BASE, "libs", "ppg_scaler.pkl")
META_PATH   = os.path.join(BASE, "libs", "ppg_meta.json")


# ─── Feature Extraction (same as train_model.py) ────────────────────────────
def extract_features(signal, fs=125):
    x = np.asarray(signal, dtype=float)
    x_norm = x - np.mean(x)
    n = len(x_norm)
    min_dist = max(1, int(0.35 * fs))
    prom = max((x_norm.max() - x_norm.min()) * 0.15, 1e-6)
    peaks, _ = find_peaks(x_norm, distance=min_dist, prominence=prom)

    if peaks.size >= 2:
        rr = np.diff(peaks) / float(fs)
        mean_rr = float(np.mean(rr))
        hr = round(60.0 / mean_rr, 2) if mean_rr > 0 else 0.0
        hrv_sdnn = round(float(np.std(rr)) * 1000.0, 2)
    else:
        hr, hrv_sdnn = 0.0, 0.0

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(x_norm * np.hanning(n)))
    band = (freqs >= 0.5) & (freqs <= 4.0)
    dom_freq = float(freqs[band][np.argmax(spec[band])]) if np.any(band) else 0.0

    valleys, _ = find_peaks(-x_norm, distance=min_dist, prominence=prom)
    amps = []
    for p in peaks:
        lv = valleys[valleys < p]
        if lv.size:
            amps.append(x_norm[p] - x_norm[lv[-1]])
    amplitude = round(float(np.mean(amps)), 4) if amps else 0.0

    if peaks.size >= 1:
        try:
            pulse_width = round(float(np.mean(peak_widths(x_norm, peaks, rel_height=0.5)[0])) / float(fs), 4)
        except Exception:
            pulse_width = 0.0
    else:
        pulse_width = 0.0

    dc = float(np.mean(np.abs(x)))
    ac = float(np.std(x))
    spo2_proxy = round(min(100.0, 95.0 + (ac / (dc + 1e-9)) * 10), 2)
    skewness = round(float(pd.Series(x_norm).skew()), 4)
    kurtosis = round(float(pd.Series(x_norm).kurt()), 4)

    return {
        "hr": hr, "hrv": hrv_sdnn, "dom_freq": dom_freq,
        "amplitude": amplitude, "pulse_width": pulse_width,
        "spo2_proxy": spo2_proxy, "skewness": skewness,
        "kurtosis": kurtosis, "n_peaks": int(peaks.size),
    }


# ─── Rule-based Disorder Logic ───────────────────────────────────────────────
def interpret_disorder(hr, hrv, spo2):
    if hr > 100:
        return "Tachycardia"
    elif hr < 60 and hr > 0:
        return "Bradycardia"
    elif hrv < 50:
        return "Stress / Autonomic Imbalance"
    elif spo2 < 92:
        return "Respiratory Issue"
    else:
        return "Normal"


# ─── Ayurvedic Dosha Mapping ─────────────────────────────────────────────────
def map_dosha(hr, hrv):
    if hrv > 150:
        return "Vata 🌬️  (Air — irregular, creative, anxious)"
    elif hr > 85:
        return "Pitta 🔥 (Fire — sharp, intense, driven)"
    else:
        return "Kapha 🌊 (Water — calm, stable, grounded)"


# ─── Print Result ────────────────────────────────────────────────────────────
def print_result(feat, ml_label, ml_conf, true_label=None):
    print("\n" + "━"*52)
    print("  🩺  NADI CHIKITSAK — Patient Analysis")
    print("━"*52)
    print(f"  Vital Signs Extracted:")
    print(f"    HR               : {feat['hr']} BPM")
    print(f"    HRV (SDNN)       : {feat['hrv']} ms")
    print(f"    SpO2 (proxy)     : {feat['spo2_proxy']} %")
    print(f"    Amplitude        : {feat['amplitude']}")
    print(f"    Pulse Width      : {feat['pulse_width']} s")
    print(f"    Dominant Freq    : {feat['dom_freq']} Hz")
    print(f"    Peaks Detected   : {feat['n_peaks']}")
    if true_label:
        print(f"\n  Ground Truth      : {true_label}")
    print()
    print(f"  ┌─── 🤖 ML Prediction ─────────────────┐")
    print(f"  │  Result     : {ml_label:<28}│")
    print(f"  │  Confidence : {ml_conf*100:.1f}%{'':<28}│")
    print(f"  └──────────────────────────────────────┘")
    disorder = interpret_disorder(feat['hr'], feat['hrv'], feat['spo2_proxy'])
    dosha    = map_dosha(feat['hr'], feat['hrv'])
    print(f"\n  ┌─── 📋 Disorder Interpretation ───────┐")
    print(f"  │  {disorder:<49}│")
    print(f"  └──────────────────────────────────────┘")
    print(f"\n  ┌─── 🕉️  Ayurvedic Dosha ──────────────┐")
    print(f"  │  {dosha:<49}│")
    print(f"  └──────────────────────────────────────┘")
    print()
    # Combined output (as requested in project plan)
    print("  ── Final Summary ──────────────────────")
    print(f"  ML Prediction  : {ml_label}")
    print(f"  Disorder       : {disorder}")
    print(f"  Dosha          : {dosha.split('(')[0].strip()}")
    print("━"*52 + "\n")


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Nadi Chikitsak Predictor")
    parser.add_argument("--index", type=int, default=0,    help="Row index in PPG_Dataset.csv")
    parser.add_argument("--hr",    type=float, default=None)
    parser.add_argument("--hrv",   type=float, default=None)
    parser.add_argument("--spo2",  type=float, default=None)
    args = parser.parse_args()

    # Load model artifacts
    for p in [MODEL_PATH, SCALER_PATH, META_PATH]:
        if not os.path.exists(p):
            print(f"❌  Missing: {p}\n   Run train_model.py first.")
            sys.exit(1)

    with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    with open(META_PATH)         as f: meta   = json.load(f)
    classes = meta["classes"]

    print(f"\n✅  Model loaded  |  Accuracy: {meta['accuracy']*100:.2f}%  |  Classes: {classes}")

    # ── Manual vitals mode ──────────────────────────────────────────────────
    if args.hr is not None:
        # Build a synthetic feature vector using provided vitals
        feat = {
            "hr": args.hr,
            "hrv": args.hrv if args.hrv else 80.0,
            "dom_freq": round(args.hr / 60.0, 3),
            "amplitude": 1.5,
            "pulse_width": round(60.0 / (args.hr + 1e-9) * 0.3, 4),
            "spo2_proxy": args.spo2 if args.spo2 else 97.0,
            "skewness": 0.0,
            "kurtosis": 0.0,
            "n_peaks": int(args.hr),
        }
        vec = scaler.transform([list(feat.values())])
        ml_idx  = model.predict(vec)[0]
        ml_prob = model.predict_proba(vec)[0]
        print_result(feat, classes[ml_idx], max(ml_prob))
        return

    # ── Signal mode ─────────────────────────────────────────────────────────
    print(f"📂  Loading PPG_Dataset.csv … (row {args.index})")
    df = pd.read_csv(CSV_PATH)
    row = df.iloc[args.index]
    true_label = row["Label"]
    signal = row[[c for c in df.columns if c != "Label"]].values.astype(float)

    feat = extract_features(signal)
    vec  = scaler.transform([list(feat.values())])
    ml_idx  = model.predict(vec)[0]
    ml_prob = model.predict_proba(vec)[0]
    print_result(feat, classes[ml_idx], max(ml_prob), true_label)


if __name__ == "__main__":
    main()
