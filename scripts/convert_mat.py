#!/usr/bin/env python3
"""
convert_mat.py

Reads a MATLAB .mat file and extracts pulse parameters for Vata, Pitta, Kapha.
Outputs a JSON file with the parameters so the web page can consume it.

Usage:
  python scripts/convert_mat.py --input /path/to/bidmc_data.mat --output "d:/Nadi 2/data.json"

This script tries to be robust to different .mat structures by searching for
keys containing 'vata', 'pitta', 'kapha' and parameter names.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

try:
    from scipy.io import loadmat
    import numpy as np
except Exception as e:
    print("Missing dependencies. Install with: pip install scipy numpy")
    raise


PARAM_KEYS = [
    "pulse rate",
    "pulse_rate",
    "pulserate",
    "pulserate",
    "pulseRate",
    "pr",
    "frequency",
    "freq",
    "amplitude",
    "amp",
    "pulse width",
    "pulse_width",
    "pulsewidth",
    "width",
    "hrv",
    "sdnn",
]

PULSE_NAMES = ["vata", "pitta", "kapha"]


def is_struct(obj):
    return isinstance(obj, np.ndarray) and obj.dtype == np.object_


def to_py(val):
    # Convert MATLAB arrays/scalars to Python native types where possible
    if isinstance(val, np.ndarray):
        if val.size == 1:
            v = val.flat[0]
            return to_py(v)
        try:
            return val.tolist()
        except Exception:
            return str(val)
    if isinstance(val, np.generic):
        return np.asscalar(val) if hasattr(np, 'asscalar') else val.item()
    return val


def walk_mat(obj, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("__"):
                continue
            walk_mat(v, f"{prefix}{k}.", out)
    elif is_struct(obj):
        # structured MATLAB array with fields -> object dtype array
        # often shape (1,1) containing ndarray of objects
        try:
            arr = np.atleast_1d(obj)
            for i, item in enumerate(arr.flat):
                walk_mat(item, prefix, out)
        except Exception:
            out[prefix.rstrip('.')] = to_py(obj)
    elif isinstance(obj, np.ndarray) and obj.dtype.names is not None:
        # numpy recarray-like with field names
        for name in obj.dtype.names:
            walk_mat(obj[name], f"{prefix}{name}.", out)
    elif hasattr(obj, '__dict__'):
        walk_mat(vars(obj), prefix, out)
    else:
        out[prefix.rstrip('.')] = to_py(obj)
    return out


def find_params(flat):
    # flat: dict of key path -> value
    results = {n: {} for n in PULSE_NAMES}
    # First, group keys by pulse name if present
    for key, val in flat.items():
        lower = key.lower()
        for pulse in PULSE_NAMES:
            if pulse in lower:
                # find the parameter name part
                for pkey in PARAM_KEYS:
                    if pkey in lower:
                        results[pulse][pkey] = val
                # also try common short forms
                if any(x in lower for x in ["hrv", "sdnn"]) and 'hrv' not in results[pulse]:
                    results[pulse]['hrv'] = val

    # As fallback, if keys like 'vata' map to dict/struct containing fields
    for pulse in PULSE_NAMES:
        if pulse in flat and isinstance(flat[pulse], (dict, list)):
            nested = flat[pulse]
            if isinstance(nested, list):
                nested = nested[0] if nested else {}
            if isinstance(nested, dict):
                for k, v in nested.items():
                    lower = k.lower()
                    for pkey in PARAM_KEYS:
                        if pkey in lower:
                            results[pulse][pkey] = v

    # Normalize the parameter names to the image labels
    normalized = {}
    for pulse in PULSE_NAMES:
        pdata = results[pulse]
        if not pdata:
            continue
        normalized[pulse] = {
            "Pulse Rate (BPM)": pick_any(pdata, ["pulse rate", "pulserate", "pulse_rate", "pr"]),
            "Frequency (Hz)": pick_any(pdata, ["frequency", "freq"]),
            "Amplitude (A.U.)": pick_any(pdata, ["amplitude", "amp"]),
            "Pulse Width (s)": pick_any(pdata, ["pulse width", "pulse_width", "pulsewidth", "width"]),
            "HRV (SDNN ms)": pick_any(pdata, ["hrv", "sdnn"]),
        }
    return normalized


def pick_any(d, keys):
    for k in keys:
        if k in d:
            return to_py(d[k])
    # also try substring match
    for key, val in d.items():
        lk = key.lower()
        for k in keys:
            if k in lk:
                return to_py(val)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Path to .mat file")
    parser.add_argument("--output", "-o", default="data.json", help="Output JSON path")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        sys.exit(2)

    mat = loadmat(args.input, struct_as_record=False, squeeze_me=True)
    flat = walk_mat(mat)

    # Show some keys to help debugging
    print("Collected keys (sample):")
    for k in list(flat.keys())[:60]:
        print(" -", k)

    data = find_params(flat)

    if not data:
        print("No pulse parameters found automatically. Inspect keys above to adapt script.")

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Wrote JSON to {args.output}")


if __name__ == '__main__':
    main()
