"""NASA Exoplanet Detection Package

Provides:
- API management for NASA Exoplanet Archive, MAST, Horizons, NASA Open APIs
- ML pipeline for classifying exoplanet candidates
- Monitoring utilities for new discoveries

Usage Example:
    from nasa_exoplanet.api_manager import NASAExoplanetAPIManager
    from nasa_exoplanet.ml_pipeline import ExoplanetMLPipeline

    api_mgr = NASAExoplanetAPIManager()
    pipeline = ExoplanetMLPipeline(api_mgr)
    pipeline.train_model(force_refresh=True)
    preds = pipeline.predict_new_candidates()
"""

from .config import APIConfig
from .api_manager import NASAExoplanetAPIManager
from .ml_pipeline import ExoplanetMLPipeline
from .monitor import ExoplanetMonitor

__all__ = [
    "APIConfig",
    "NASAExoplanetAPIManager",
    "ExoplanetMLPipeline",
    "ExoplanetMonitor",
]

