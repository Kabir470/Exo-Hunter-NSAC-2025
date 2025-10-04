"""FastAPI web application exposing NASA Exoplanet Toolkit functionality.

Beginner friendly endpoints:
  GET  /              -> Simple landing page (served from static index.html)
  GET  /api/status    -> Service + model status
  POST /api/train     -> Train (or retrain) model (optional backend selection)
  GET  /api/predict   -> Run predictions on latest candidate data
  GET  /api/latest    -> Recent discoveries (days param)
  GET  /api/news      -> NASA APOD news items (count param)
  GET  /api/lightcurve?target=ID&mission=TESS -> Light curve metadata (needs MAST token)
  GET  /api/orbital?object=OBJECT_ID -> Orbital elements (Horizons API)

All endpoints use LIVE data (NASA Exoplanet Archive / NASA Open APIs) each time they are called
unless already cached during the request lifecycle.

Run locally:
  pip install -r requirements.txt
  set NASA_API_KEY=YOUR_KEY   (Windows CMD)
  uvicorn nasa_exoplanet.webapp:app --reload --port 8000

Console script (after editable install):
  exoplanet-web --port 8000 --reload

Notes:
- Training can take ~seconds (XGBoost) or be fast (fallback baseline). For demo speed you can
  pass backend=fallback in POST /api/train body.
- This is intentionally simple; not production hardened (no auth / rate limiting at HTTP layer).
"""
from __future__ import annotations

from typing import Optional
import threading
import time
import math

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api_manager import NASAExoplanetAPIManager
from .ml_pipeline import ExoplanetMLPipeline, TrainingResult
from .utils import get_logger

logger = get_logger("nasa_exoplanet.webapp")

# Global singletons (simple pattern for demo) guarded by a lock
_api_manager: Optional[NASAExoplanetAPIManager] = None
_pipeline: Optional[ExoplanetMLPipeline] = None
_model_lock = threading.Lock()
_last_training_result: Optional[TrainingResult] = None
_last_training_time: Optional[float] = None
_training_history: list[dict] = []
# New simple cache for mission data to avoid re-fetching too often
_data_cache: dict = { 'timestamp': 0.0, 'ttl': 300.0, 'data': None }


def get_api() -> NASAExoplanetAPIManager:
    global _api_manager
    if _api_manager is None:
        _api_manager = NASAExoplanetAPIManager()
    return _api_manager


def get_pipeline() -> ExoplanetMLPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = ExoplanetMLPipeline(get_api())
    return _pipeline


app = FastAPI(title="NASA Exoplanet Live ML Service", version="0.1.0")

# Serve a minimal static index (created separately) from /static
try:  # mount only if directory exists (created by setup step)
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:  # pragma: no cover - directory might not exist in some envs
    pass


@app.get("/", include_in_schema=False)
async def root():  # pragma: no cover - simple static redirect
    # Try to serve static/index.html if present
    index_path = "static/index.html"
    try:
        return FileResponse(index_path)
    except Exception:  # Fallback JSON
        return JSONResponse({"message": "NASA Exoplanet ML API - see /docs for Swagger UI"})


@app.get("/api/status")
async def status():
    pipeline = get_pipeline()
    trained = pipeline.model is not None
    backend = getattr(pipeline, 'backend', 'unknown') if trained else None
    api_routes = [r.path for r in app.router.routes if r.path.startswith('/api/')]
    return {
        "service": "ok",
        "model_trained": trained,
        "backend": backend,
        "feature_count": len(pipeline.feature_columns) if pipeline.feature_columns else 0,
        "last_training_time": _last_training_time,
        "routes": api_routes,
    }


@app.post("/api/train")
async def train(backend: Optional[str] = Body(None, embed=True), force_refresh: bool = Body(False, embed=True)):
    pipeline = get_pipeline()
    if backend and backend not in {"auto", "xgboost", "fallback"}:
        raise HTTPException(status_code=400, detail="Invalid backend value")
    if backend and backend != "auto":
        global _pipeline
        _pipeline = ExoplanetMLPipeline(get_api(), backend=backend)
        pipeline = _pipeline
    with _model_lock:
        try:
            result = pipeline.train_model(force_refresh=force_refresh)
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Training failed ({exc.__class__.__name__}): {exc}")
            raise HTTPException(status_code=500, detail=str(exc))
        global _last_training_result, _last_training_time
        _last_training_result = result
        _last_training_time = time.time()
        _training_history.append({
            'timestamp': _last_training_time,
            'accuracy': result.accuracy,
            'backend': result.backend,
            'samples': result.n_samples,
            'feature_count': result.feature_count,
            'used_missions': result.used_missions,
            'skipped_missions': result.skipped_missions,
        })
    return {
        'accuracy': result.accuracy,
        'samples': result.n_samples,
        'backend': result.backend,
        'feature_count': result.feature_count,
        'features': result.features,
        'mission_counts': result.mission_counts or {},
        'raw_counts': result.raw_counts or {},
        'used_missions': result.used_missions or [],
        'skipped_missions': result.skipped_missions or [],
        'message': result.message,
    }


def _get_cached_mission_data(force: bool = False):
    now = time.time()
    if (not force) and _data_cache['data'] is not None and (now - _data_cache['timestamp'] < _data_cache['ttl']):
        return _data_cache['data']
    api = get_api()
    data = api.fetch_all_exoplanet_data()
    _data_cache['data'] = data
    _data_cache['timestamp'] = now
    return data


def ensure_trained(auto_backend: str = 'fallback'):
    pipeline = get_pipeline()
    if pipeline.model is None:
        with _model_lock:
            if pipeline.model is None:  # double-check inside lock
                # train quickly with fallback backend (no force refresh to use cache)
                if auto_backend and auto_backend != pipeline.backend:
                    global _pipeline
                    _pipeline = ExoplanetMLPipeline(get_api(), backend=auto_backend)
                    pipeline = _pipeline
                # use cached mission data if available
                data = _get_cached_mission_data(force=False)
                pipeline.train_model(force_refresh=False, provided_data=data)
                global _last_training_result, _last_training_time
                _last_training_time = time.time()
                _last_training_result = TrainingResult(
                    accuracy=0.0,
                    n_samples=sum(len(v) for v in data.values()),
                    feature_count=len(pipeline.feature_columns or []),
                    features=pipeline.feature_columns or [],
                    backend=pipeline.backend,
                )
    return pipeline


@app.get("/api/predict")
async def predict(min_confidence: float = Query(0.0, ge=0.0, le=1.0), autotrain: bool = Query(False)):
    pipeline = get_pipeline()
    if pipeline.model is None:
        if autotrain:
            ensure_trained(auto_backend='fallback')
            pipeline = get_pipeline()
        else:
            raise HTTPException(status_code=400, detail="Model not trained yet. POST /api/train first or use ?autotrain=1.")
    try:
        preds = pipeline.predict_new_candidates()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    if preds.empty:
        return {"predictions": [], "count": 0}
    preds = preds[preds['confidence'] >= min_confidence]
    # Limit size to avoid huge payloads
    records = preds.head(200).to_dict(orient='records')
    records = _sanitize_records(records)
    return {"count": len(records), "predictions": records}


@app.get("/api/latest")
async def latest(days: int = Query(30, ge=1, le=365)):
    api = get_api()
    try:
        df = api.get_latest_discoveries(days=days)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    if df.empty:
        return {"count": 0, "discoveries": []}
    view = df.head(200)
    records = view.to_dict(orient='records')
    records = _sanitize_records(records)
    return {"count": len(records), "discoveries": records}


@app.get("/api/news")
async def news(count: int = Query(5, ge=1, le=10)):
    api = get_api()
    try:
        items = api.fetch_nasa_exoplanet_news(count=count)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return {"count": len(items), "items": items}


@app.get("/api/lightcurve")
async def lightcurve(target: str = Query(..., description="Target identifier"), mission: str = Query("TESS")):
    api = get_api()
    data = api.fetch_light_curve(target, mission=mission.upper())
    if data is None:
        raise HTTPException(status_code=400, detail="MAST token not configured or no data")
    return data


@app.get("/api/orbital")
async def orbital(object: str = Query(..., description="Object ID, e.g. 'Kepler-10 b' or small body id")):
    api = get_api()
    try:
        data = api.fetch_orbital_data(object)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return data


@app.get("/api/history")
async def history():
    # Return last 50 training events
    return {'count': len(_training_history), 'history': _training_history[-50:]}


@app.get("/api/mission-counts")
async def mission_counts(force: bool = Query(False)):
    try:
        data = _get_cached_mission_data(force=force)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    counts = {k: len(v) for k, v in data.items()}
    return { 'counts': counts, 'cache_age_seconds': time.time() - _data_cache['timestamp'] }


@app.get("/api/mission-sample")
async def mission_sample(mission: str = Query(..., description="kepler|tess|k2"), n: int = Query(3, ge=1, le=20)):
    mission = mission.lower()
    if mission not in { 'kepler','tess','k2' }:
        raise HTTPException(status_code=400, detail='Invalid mission')
    try:
        data = _get_cached_mission_data(force=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    df = data.get(mission)
    if df is None or df.empty:
        return { 'mission': mission, 'count': 0, 'sample': [] }
    sample_df = df.head(n)
    records = _sanitize_records(sample_df.to_dict(orient='records'))
    return { 'mission': mission, 'count': len(df), 'sample': records }


@app.get("/api/mission-page")
async def mission_page(
    mission: str = Query(..., description="kepler|tess|k2"),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    cols: str | None = Query(None, description="Optional comma-separated subset of columns")
):
    mission_l = mission.lower()
    if mission_l not in { 'kepler','tess','k2' }:
        raise HTTPException(status_code=400, detail='Invalid mission')
    try:
        data = _get_cached_mission_data(force=False)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    df = data.get(mission_l)
    if df is None or df.empty:
        return { 'mission': mission_l, 'total': 0, 'offset': offset, 'limit': limit, 'columns': [], 'rows': [] }
    total = len(df)
    if offset >= total:
        return { 'mission': mission_l, 'total': total, 'offset': offset, 'limit': limit, 'columns': list(df.columns), 'rows': [] }
    end = min(offset + limit, total)
    view = df.iloc[offset:end].copy()
    if cols:
        wanted = [c for c in [c.strip() for c in cols.split(',')] if c in view.columns]
        if wanted:
            view = view[wanted]
    # Limit very wide tables by default if no cols specified
    if not cols:
        view = view.iloc[:, :25]
    records = view.to_dict(orient='records')
    records = _sanitize_records(records)
    return {
        'mission': mission_l,
        'total': total,
        'offset': offset,
        'limit': limit,
        'columns': list(view.columns),
        'rows': records
    }


# ------------------------- Prompt Helper (for challenge) ------------------- #
CHALLENGE_PROMPT = """AI/ML NASA Exoplanet Detection Challenge Live Data Prompt\n\nYou are building an AI/ML system that (1) fetches LIVE exoplanet candidate and confirmed planet data from NASA and partner archives, (2) trains a multi-class classifier to distinguish confirmed / candidate / false positive across Kepler, TESS, and K2 missions, and (3) serves predictions + discovery insights via an API/website. \n\nData Sources (all accessed programmatically):\n1. NASA Exoplanet Archive TAP (Kepler KOI, TESS TOI, K2 Candidates) via synchronous TAP endpoint: https://exoplanetarchive.ipac.caltech.edu/TAP/sync . Use tailored SQL-like ADQL queries for mission-specific feature sets and disposition labels.\n2. MAST (Barbara A. Mikulski Archive for Space Telescopes) for light curve metadata via REST: https://mast.stsci.edu/api/v0/invoke with token auth header `Authorization: token <MAST_TOKEN>`.\n3. NASA Open APIs (APOD for contextual astronomy news) at https://api.nasa.gov/planetary/apod with `api_key`.\n4. JPL Horizons API for orbital/ephemeris elements: https://ssd-api.jpl.nasa.gov/horizons.api .\n\nAuthentication: Obtain a NASA API key at https://api.nasa.gov (fallback DEMO_KEY has heavy rate limits). Obtain a MAST auth token by creating an account at https://archive.stsci.edu/ and visiting the user profile token section. Export as environment variables `NASA_API_KEY` and `MAST_TOKEN`. \n\nMandatory Functional Requirements: \n- Pull fresh mission tables (Kepler KOI, TESS TOI, K2 Candidates) each training cycle; do not rely on stale bundled CSV files. \n- Normalize feature columns per mission and unify label taxonomy into numerical targets: +1 confirmed-like, 0 candidate-like, -1 false positive. \n- Train a model (prefer gradient boosted trees w/ GPU acceleration if available; fallback baseline permitted) and report accuracy + sample counts. \n- Provide prediction endpoint scoring current candidate entries and returning predicted class + confidence. \n- Expose recent discoveries (publication date filter) and related stellar/planetary parameters. \n- Provide optional light curve metadata retrieval (if MAST token supplied) and orbital elements for specified objects. \n- Include rate-limiting and retry logic to respect external service quotas. \n- Log all external requests and model training summaries. \n\nNon-Functional Requirements: \n- Deterministic preprocessing (handle NaN/inf, drop incomplete rows, consistent mapping). \n- Avoid over-fetching: one call per mission per training or prediction cycle (cache within the request). \n- Scalable to add new missions by extending a constant mission feature map. \n- GPU usage: if xgboost installed and CUDA device available, set `device=cuda` and `tree_method=hist`; otherwise CPU fallback. \n\nOutput JSON Schema Examples: \n- /api/train -> { accuracy: float, samples: int, backend: str, feature_count: int, features: string[] } \n- /api/predict -> { count: int, predictions: [ { mission: str, ml_prediction: int, confidence: float, <mission_columns> } ] } \n\nEvaluation Emphasis: correctness of live data ingestion, robustness to schema drift, clarity of feature engineering, explainability of predicted dispositions, and adherence to API limits.\n\nDeliver a modular, well-documented codebase enabling rapid iteration for additional classification techniques (e.g., ensemble stacking, calibration, SHAP explainability)."""


@app.get("/api/prompt")
async def challenge_prompt():  # returns the full challenge prompt text
    return {"prompt": CHALLENGE_PROMPT}


@app.get("/api/routes")
async def list_routes():
    return { 'routes': [ { 'path': r.path, 'name': getattr(r, 'name', None) } for r in app.router.routes if r.path.startswith('/api/') ] }


@app.get("/api/diagnostics")
async def diagnostics():
    api = get_api()
    # pull cached data (do not force refresh here)
    try:
        data = _get_cached_mission_data(force=False)
    except Exception as exc:  # noqa: BLE001
        data = {}
    counts = {k: (len(v) if v is not None else 0) for k, v in (data or {}).items()}
    last_errors = getattr(api, 'last_errors', {})
    last_success = getattr(api, 'last_success', {})
    cache_age = time.time() - _data_cache['timestamp'] if _data_cache['timestamp'] else None
    healthy = any(c > 0 for c in counts.values())
    return {
        'counts': counts,
        'last_errors': last_errors,
        'last_success': last_success,
        'cache_age_seconds': cache_age,
        'model_trained': get_pipeline().model is not None,
        'feature_count': len(get_pipeline().feature_columns) if get_pipeline().feature_columns else 0,
        'healthy': healthy,
    }


# --------------------------- Runner --------------------------------------- #

def run(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):  # pragma: no cover - convenience wrapper
    import uvicorn
    uvicorn.run("nasa_exoplanet.webapp:app", host=host, port=port, reload=reload)


if __name__ == "__main__":  # pragma: no cover
    run()
