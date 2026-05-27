# Nadi project — MAT to JSON + Web visualization

This workspace contains a small web UI (`main.html`) and a Python script to extract pulse parameters from a MATLAB `.mat` file and produce `data.json` for the web UI.

Files added:
- `scripts/convert_mat.py` — load a `.mat` file and write `data.json` with Vata/Pitta/Kapha parameters.
- `main.html` — UI (already in workspace) updated to read `data.json` and show parameters + charts.

Quick steps
1. Install Python dependencies:

```bash
python -m pip install --user scipy numpy
```

2. Convert your .mat into JSON (adjust path as needed):

```bash
python "d:/Nadi 2/scripts/convert_mat.py" -i "C:/path/to/bidmc_data.mat" -o "d:/Nadi 2/data.json"
```

3. Serve the folder and open the app in a browser (so `fetch('data.json')` works):

```bash
cd "d:/Nadi 2"
python -m http.server 8000
# then open http://localhost:8000/main.html
```

Notes
- The converter attempts to auto-detect fields named like `vata`, `pitta`, `kapha` and parameter keys such as pulse rate, frequency, amplitude, pulse width, and HRV/SDNN. If your `.mat` uses different names/structure you'll see a sample of keys printed by the script — adapt `scripts/convert_mat.py` accordingly.
- The UI reads `data.json` from the same folder. After re-running the converter, reload the page to see updates.

If you want, I can run the conversion here (if you place or point to the `.mat` file in the workspace) and preview the generated `data.json` and the browser output.
