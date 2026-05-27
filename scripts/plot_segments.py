#!/usr/bin/env python3
"""
plot_segments.py

Generate PNG plots for the three PPG segments (Vata/Pitta/Kapha) by splitting
the primary PPG signal into three equal parts.

Usage:
  py -3 scripts/plot_segments.py --input "bidmc_data (1).mat" --outdir plots
"""
import argparse
import os
import sys
try:
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.io import loadmat
except Exception:
    print('Missing dependencies. Install with: pip install numpy matplotlib scipy')
    raise


def walk_mat(obj, prefix='', out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k,v in obj.items():
            if k.startswith('__'): continue
            walk_mat(v, f"{prefix}{k}.", out)
    elif hasattr(obj, 'dtype') and obj.dtype == object:
        try:
            arr = np.atleast_1d(obj)
            for item in arr.flat:
                walk_mat(item, prefix, out)
        except Exception:
            out[prefix.rstrip('.')] = obj
    elif hasattr(obj, 'dtype') and obj.dtype.names is not None:
        for name in obj.dtype.names:
            walk_mat(obj[name], f"{prefix}{name}.", out)
    elif hasattr(obj, '__dict__'):
        walk_mat(vars(obj), prefix, out)
    else:
        out[prefix.rstrip('.')] = obj
    return out


def find_ppg(flat):
    for k in flat.keys():
        if 'ppg.v' in k.lower():
            return k
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input','-i', required=True)
    parser.add_argument('--outdir','-o', default='plots')
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print('Input not found:', args.input); sys.exit(2)
    mat = loadmat(args.input, struct_as_record=False, squeeze_me=True)
    flat = walk_mat(mat)
    ppg_key = find_ppg(flat)
    fs_key = None
    for k in flat.keys():
        if 'ppg.fs' in k.lower(): fs_key = k

    if not ppg_key:
        print('PPG key not found in MAT file. Keys sample:')
        for k in list(flat.keys())[:40]: print(' -',k)
        sys.exit(3)

    ppg = np.asarray(flat[ppg_key], dtype=float).flatten()
    fs = float(flat[fs_key]) if fs_key and flat.get(fs_key) is not None else 40.0

    n = len(ppg)
    thirds = [(0,n//3),(n//3,2*n//3),(2*n//3,n)]
    names = ['vata','pitta','kapha']
    os.makedirs(args.outdir, exist_ok=True)

    for name,(s,e) in zip(names, thirds):
        seg = ppg[s:e]
        t = np.arange(len(seg))/fs
        plt.figure(figsize=(6,2.5))
        plt.plot(t, seg, color='#0d9488')
        plt.title(name.capitalize())
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        outpath = os.path.join(args.outdir, f"{name}.png")
        plt.savefig(outpath, dpi=150)
        plt.close()
        print('Wrote', outpath)


if __name__ == '__main__':
    main()
