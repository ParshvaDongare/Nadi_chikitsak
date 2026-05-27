#!/usr/bin/env python3
"""
compute_pulse_params.py

Compute Pulse Rate (BPM), Frequency (Hz), Amplitude (A.U.), Pulse Width (s),
and HRV (SDNN ms) for three pulses (Vata, Pitta, Kapha) by splitting the main
PPG signal into three equal segments.

Usage:
  py -3 scripts/compute_pulse_params.py --input "bidmc_data (1).mat" --output pulses.json
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

try:
    import numpy as np
    from scipy.io import loadmat
    from scipy.signal import find_peaks, peak_widths
except Exception:
    print("Missing dependencies. Install with: pip install scipy numpy")
    raise


def to_py(val):
    if isinstance(val, np.ndarray):
        try:
            if val.size == 1:
                return to_py(val.flat[0])
            return np.asarray(val).tolist()
        except Exception:
            return str(val)
    if isinstance(val, np.generic):
        return val.item()
    return val


def is_struct(obj):
    return isinstance(obj, np.ndarray) and obj.dtype == np.object_


def walk_mat(obj, prefix="", out=None):
    if out is None:
        out = OrderedDict()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("__"):
                continue
            walk_mat(v, f"{prefix}{k}.", out)
    elif is_struct(obj):
        try:
            arr = np.atleast_1d(obj)
            for item in arr.flat:
                walk_mat(item, prefix, out)
        except Exception:
            out[prefix.rstrip('.')] = to_py(obj)
    elif isinstance(obj, np.ndarray) and obj.dtype.names is not None:
        for name in obj.dtype.names:
            walk_mat(obj[name], f"{prefix}{name}.", out)
    elif hasattr(obj, '__dict__'):
        walk_mat(vars(obj), prefix, out)
    else:
        out[prefix.rstrip('.')] = to_py(obj)
    return out


def find_ppg_keys(flat):
    ppg_v = None
    ppg_fs = None
    for k in flat.keys():
        lk = k.lower()
        if '.ppg.v' in lk or 'ppg.v' in lk:
            ppg_v = k
        if '.ppg.fs' in lk or 'ppg.fs' in lk:
            ppg_fs = k
    return ppg_v, ppg_fs


def analyze_segment(x, fs):
    res = {
        'Pulse Rate (BPM)': None,
        'Frequency (Hz)': None,
        'Amplitude (A.U.)': None,
        'Pulse Width (s)': None,
        'HRV (SDNN ms)': None,
    }
    x = np.asarray(x, dtype=float)
    if x.size < 10:
        return res

    # Basic filtering: detrend
    x = x - np.mean(x)

    # Peak detection: min distance ~ 0.35s
    min_dist = max(1, int(0.35 * fs))
    prom = max( (np.max(x)-np.min(x)) * 0.2, 1e-6 )
    peaks, props = find_peaks(x, distance=min_dist, prominence=prom)

    if peaks.size >= 2:
        # RR intervals in seconds
        intervals = np.diff(peaks) / float(fs)
        mean_rr = np.mean(intervals)
        res['Pulse Rate (BPM)'] = float(np.round(60.0 / mean_rr, 2)) if mean_rr>0 else None
        res['HRV (SDNN ms)'] = float(np.round(np.std(intervals) * 1000.0, 2))
    else:
        # fallback: estimate using dominant frequency
        res['HRV (SDNN ms)'] = None

    # Frequency: use FFT to find dominant frequency in physiological band (0.5-4 Hz)
    try:
        n = len(x)
        freqs = np.fft.rfftfreq(n, d=1.0/fs)
        spec = np.abs(np.fft.rfft(x * np.hanning(n)))
        band = (freqs >= 0.4) & (freqs <= 4.0)
        if np.any(band):
            idx = np.argmax(spec[band])
            dom_freq = freqs[band][idx]
            res['Frequency (Hz)'] = float(np.round(dom_freq, 3))
            if res['Pulse Rate (BPM)'] is None:
                res['Pulse Rate (BPM)'] = float(np.round(dom_freq * 60.0, 2))
        else:
            res['Frequency (Hz)'] = None
    except Exception:
        res['Frequency (Hz)'] = None

    # Amplitude: mean peak-to-trough using peaks and valleys
    if peaks.size >= 1:
        valleys, _ = find_peaks(-x, distance=min_dist, prominence=prom)
        # pair peaks to nearest preceding valley
        amps = []
        for p in peaks:
            left_valleys = valleys[valleys < p]
            if left_valleys.size:
                v = left_valleys[-1]
                amps.append(x[p] - x[v])
        if amps:
            res['Amplitude (A.U.)'] = float(np.round(np.mean(amps), 4))

    # Pulse width: use scipy peak_widths
    if peaks.size >= 1:
        try:
            w_results = peak_widths(x, peaks, rel_height=0.5)
            widths_sec = w_results[0] / float(fs)
            res['Pulse Width (s)'] = float(np.round(np.mean(widths_sec), 4))
        except Exception:
            res['Pulse Width (s)'] = None

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input','-i', required=True)
    parser.add_argument('--output','-o', default='pulses.json')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input not found: {args.input}")
        sys.exit(2)

    mat = loadmat(args.input, struct_as_record=False, squeeze_me=True)
    flat = walk_mat(mat)

    ppg_key, fs_key = find_ppg_keys(flat)
    if not ppg_key:
        print("Could not find PPG signal key automatically. Sample keys:")
        for k in list(flat.keys())[:60]:
            print(' -', k)
        sys.exit(3)

    ppg = np.asarray(flat[ppg_key], dtype=float)
    fs = float(flat[fs_key]) if fs_key and flat.get(fs_key, None) is not None else None
    if fs is None:
        print("Sampling frequency not found; expected data.ppg.fs")
        sys.exit(4)

    # Ensure 1D
    ppg = ppg.flatten()

    n = len(ppg)
    thirds = [(0, n//3), (n//3, 2*n//3), (2*n//3, n)]
    names = ['vata', 'pitta', 'kapha']
    out = OrderedDict()

    for name, (s,e) in zip(names, thirds):
        seg = ppg[s:e]
        stats = analyze_segment(seg, fs)
        out[name] = stats

    with open(args.output, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print(f"Wrote {args.output}")


if __name__ == '__main__':
    main()
