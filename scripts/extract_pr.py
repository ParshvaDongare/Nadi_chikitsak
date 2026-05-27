#!/usr/bin/env python3
"""
extract_pr.py

Extracts pulse-rate vector from a .mat file and writes CSV and JSON.

Usage:
  py -3 scripts/extract_pr.py --input "bidmc_data (1).mat" --csv pr.csv --json pr.json
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

try:
    from scipy.io import loadmat
    import numpy as np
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
            out[prefix.rstrip('.')]= to_py(obj)
    elif isinstance(obj, np.ndarray) and obj.dtype.names is not None:
        for name in obj.dtype.names:
            walk_mat(obj[name], f"{prefix}{name}.", out)
    elif hasattr(obj, '__dict__'):
        walk_mat(vars(obj), prefix, out)
    else:
        out[prefix.rstrip('.')] = to_py(obj)
    return out


def find_pr(flat):
    # Try common keys for pulse-rate vector and time
    pr_keys = [k for k in flat.keys() if k.lower().endswith('.pr.v') or '.params.pr.v' in k.lower()]
    t_keys = [k for k in flat.keys() if k.lower().endswith('.pr.t') or '.params.pr.t' in k.lower()]
    if not pr_keys:
        # fallback: keys containing '.pr.' and a short name
        pr_keys = [k for k in flat.keys() if '.pr.' in k.lower() and (k.lower().endswith('.v') or 'value' in k.lower())]
    pr_key = pr_keys[0] if pr_keys else None
    t_key = t_keys[0] if t_keys else None
    return pr_key, t_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input','-i', required=True)
    parser.add_argument('--csv', default='pr.csv')
    parser.add_argument('--json', default='pr.json')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input not found: {args.input}")
        sys.exit(2)

    mat = loadmat(args.input, struct_as_record=False, squeeze_me=True)
    flat = walk_mat(mat)

    pr_key, t_key = find_pr(flat)
    if not pr_key:
        print("Could not find pulse-rate vector automatically. Available keys sample:")
        for k in list(flat.keys())[:60]:
            print(' -', k)
        sys.exit(3)

    pr = flat[pr_key]
    t = flat.get(t_key, None)

    # Convert to lists
    pr_list = to_py(pr)
    t_list = to_py(t) if t is not None else None

    # Ensure pr_list is a 1D list
    import itertools
    if isinstance(pr_list, list) and any(isinstance(x, list) for x in pr_list):
        pr_list = list(itertools.chain.from_iterable(pr_list))

    # Write CSV
    import csv
    with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        if t_list is not None:
            writer.writerow(['time','pr'])
            for ti, pi in zip(t_list, pr_list):
                writer.writerow([ti, pi])
        else:
            writer.writerow(['index','pr'])
            for i, pi in enumerate(pr_list):
                writer.writerow([i, pi])

    # Write JSON
    out = {'pr_key': pr_key, 'pr': pr_list}
    if t_list is not None:
        out['t_key'] = t_key
        out['t'] = t_list
    with open(args.json, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print(f"Wrote {args.csv} and {args.json} (pr_key={pr_key})")


if __name__ == '__main__':
    main()
