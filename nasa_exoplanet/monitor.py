"""Real-time (polling-based) monitoring for new exoplanet discoveries."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Callable, Awaitable, Optional
import pandas as pd

from .api_manager import NASAExoplanetAPIManager
from .ml_pipeline import ExoplanetMLPipeline
from .utils import get_logger


class ExoplanetMonitor:
    """Monitors for new exoplanet discoveries and applies ML predictions.

    Since a public streaming WebSocket for the NASA Exoplanet Archive is not
    documented, this class uses periodic polling (default hourly).
    """

    def __init__(self, api_manager: NASAExoplanetAPIManager, ml_pipeline: ExoplanetMLPipeline):
        self.api_manager = api_manager
        self.ml_pipeline = ml_pipeline
        self.logger = get_logger()
        self.last_check: datetime = datetime.utcnow()

    async def check_once(self, *, days: int = 1, confidence_threshold: float = 0.9) -> pd.DataFrame:
        new_data = self.api_manager.get_latest_discoveries(days=days)
        if new_data.empty:
            self.logger.info("No new discoveries in the given window.")
            return pd.DataFrame()
        self.logger.info(f"Found {len(new_data)} new published entries in last {days} day(s). Running predictions...")
        try:
            preds = self.ml_pipeline.predict_new_candidates()
            if preds.empty:
                self.logger.info("No candidate predictions generated.")
                return pd.DataFrame()
            high_conf = preds[preds['confidence'] >= confidence_threshold]
            if high_conf.empty:
                self.logger.info("No high-confidence candidates this cycle.")
            else:
                self.logger.info(f"High-confidence candidates: {len(high_conf)}")
            return high_conf
        except Exception as exc:  # noqa: BLE001
            self.logger.error(f"Prediction error during monitoring: {exc}")
            return pd.DataFrame()

    async def run(self, *, interval_seconds: int = 3600, days: int = 1, confidence_threshold: float = 0.9,
                  on_alert: Optional[Callable[[pd.DataFrame], Awaitable[None]]] = None):
        while True:
            results = await self.check_once(days=days, confidence_threshold=confidence_threshold)
            if on_alert and not results.empty:
                try:
                    await on_alert(results)
                except Exception as exc:  # noqa: BLE001
                    self.logger.error(f"Alert callback failed: {exc}")
            await asyncio.sleep(interval_seconds)

