# NASA Exoplanet Detection Project

End-to-end toolkit for fetching NASA exoplanet mission data (Kepler, TESS, K2), training a machine learning model to classify candidates, monitoring for new discoveries, and now a FastAPI-powered web dashboard serving LIVE data + model predictions.

## Features
- Unified API manager for NASA Exoplanet Archive, MAST, Horizons, and NASA Open APIs
- Rate limiting + retry logic
- ML pipeline (fallback baseline + optional XGBoost GPU acceleration) to classify confirmed / candidate / false positive
- CLI for training, prediction, news fetch, and monitoring
- Web API + dashboard (FastAPI + static HTML) for interactive exploration
- Challenge prompt endpoint `/api/prompt` describing the Space Apps AI/ML exoplanet solution requirements

## Project Structure
```
nasa_exoplanet/
  api_manager.py      # Fetch mission data & related endpoints
  ml_pipeline.py      # Train & predict candidate classification (GPU-aware XGBoost optional)
  webapp.py           # FastAPI app (status, train, predict, latest, news, lightcurve, orbital, prompt)
  monitor.py          # Polling monitor for new discoveries
  cli.py              # Command-line interface
  config.py           # Environment/config handling
  constants.py        # Query strings and base URLs
  utils.py            # Logging, rate limiting, retry helpers
static/
  index.html          # Minimal dashboard UI (served at /)
tests/
  test_pipeline.py    # Pipeline training & prediction tests
  test_cli.py         # CLI parser smoke test
  test_webapp.py      # Web API smoke tests
```

## Live Data Sources (Used Programmatically)
1. NASA Exoplanet Archive TAP (Kepler KOI, TESS TOI, K2 Candidates) – `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
2. MAST (light curve metadata) – `https://mast.stsci.edu/api/v0/invoke`
3. NASA Open APIs (APOD as contextual news) – `https://api.nasa.gov/planetary/apod`
4. JPL Horizons (orbital elements) – `https://ssd-api.jpl.nasa.gov/horizons.api`

## Authentication
Set environment variables (or create a `.env` file):
```
NASA_API_KEY=YOUR_NASA_KEY  # Get from https://api.nasa.gov (DEMO_KEY works but is rate limited)
MAST_TOKEN=YOUR_MAST_TOKEN  # Optional: Create account & generate at https://mast.stsci.edu
```
If `MAST_TOKEN` is missing, light curve endpoint returns an error.

## Installation
```
python -m venv .venv
".venv\\Scripts\\activate"  # Windows CMD
pip install --upgrade pip
pip install -r requirements.txt
```

## CLI Quick Start
Train (fresh data):
```
python -m nasa_exoplanet.cli train --force --model exoplanet_model.pkl --backend auto
```
Predict on latest candidates (requires trained model):
```
python -m nasa_exoplanet.cli predict --model exoplanet_model.pkl --min-confidence 0.8
```
Fetch recent discoveries:
```
python -m nasa_exoplanet.cli fetch-latest --days 14
```
Get APOD items:
```
python -m nasa_exoplanet.cli news --count 3
```
Monitor (poll loop):
```
python -m nasa_exoplanet.cli monitor --interval 3600 --min-confidence 0.9
```

## Web API & Dashboard
Start development server (after installing):
```
uvicorn nasa_exoplanet.webapp:app --reload --port 8000
```
Or with console script (if installed):
```
exoplanet-web --port 8000 --reload
```
Open: http://localhost:8000 for dashboard, http://localhost:8000/docs for interactive Swagger.

### Core Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/status` | GET | Service + model status |
| `/api/train` | POST | Train / retrain model (`{"backend":"auto","force_refresh":false}`) |
| `/api/predict` | GET | Predict current candidates (`?min_confidence=0.8`) |
| `/api/latest` | GET | Recent discoveries (`?days=30`) |
| `/api/news` | GET | APOD news items (`?count=5`) |
| `/api/lightcurve` | GET | Light curve metadata (needs `target`, optional `mission`) |
| `/api/orbital` | GET | Orbital elements (`?object=...`) |
| `/api/prompt` | GET | Returns challenge prompt text |

### Example Train Request (cURL)
```
curl -X POST http://localhost:8000/api/train -H "Content-Type: application/json" -d "{\"backend\":\"auto\",\"force_refresh\":true}" 
```

### Example Prediction Request
```
curl "http://localhost:8000/api/predict?min_confidence=0.85" > predictions.json
```

## GPU Usage (XGBoost)
If you have a CUDA-capable GPU + proper drivers and `xgboost` detects it, training endpoint will attempt GPU acceleration. It falls back automatically if GPU is unavailable.

## Model Output
Predictions add:
- `ml_prediction`: 1 (confirmed-like), 0 (candidate-like), -1 (false positive)
- `confidence`: Highest class probability

## Testing
```
pytest -q
```

## Space Apps Challenge Prompt
Accessible live via `/api/prompt` and embedded in dashboard. Contains detailed requirements mapping for AI/ML exoplanet detection using NASA open data.

## Extending
- Add new mission queries: `constants.py`
- Additional APIs: implement in `api_manager.py`
- New features / models: extend `ml_pipeline.py`
- Web routes: add to `webapp.py`

## Safety & Rate Limits
- Uses basic in-process rate limiting; still respect NASA/MAST published policies.
- Avoid scripting excessive /api/train calls.

## License
MIT. Verify NASA data usage terms separately.
