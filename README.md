# ModelGuard AI Dashboard

## Included
- `app.py`: Streamlit dashboard
- `requirements.txt`: Python dependencies
- `data/`: the 12 files from the uploaded ModelGuard artifact ZIP

## Windows setup (PowerShell)
1. Extract this ZIP to a folder, preferably on D: drive.
2. Open PowerShell in that folder.
3. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Start the dashboard:

```powershell
python -m streamlit run app.py
```

6. Open the local URL printed by Streamlit (normally http://localhost:8501).

## Important
- The dashboard uses saved experiment snapshots, not live production telemetry.
- The uploaded artifact ZIP did not include drift-report or SHAP-export files. Those pages are marked unavailable rather than displaying invented values.
- `random_forest.joblib` is included as an artifact but is not loaded by the dashboard yet.
- Health score and incident thresholds are prototype choices and need validation before research claims.
