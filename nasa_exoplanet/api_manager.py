"""Centralized API management for NASA exoplanet-related data sources."""
from __future__ import annotations

from typing import Optional, Dict, List, Callable
import time
import json
from datetime import datetime

import requests
import pandas as pd

from .config import APIConfig
from .constants import (
    EXOPLANET_ARCHIVE_SYNC,
    MAST_BASE,
    HORIZONS_API,
    NASA_OPEN_BASE,
    KEPLER_QUERY,
    TESS_QUERY,
    TESS_QUERY_MIN,  # new fallback
    TESS_COLUMN_PRIORITIES,  # adaptive
    K2_QUERY,
)
from .utils import get_logger, RateLimiter, retry


class NASAExoplanetAPIManager:
    """Manages access to multiple NASA and related exoplanet data APIs.

    Features:
    - Configurable API keys via environment or constructor
    - Simple in-memory rate limiting
    - Fetch helpers for Kepler, TESS, K2 mission data (with fallback for TESS)
    - Helper for recent discoveries and light curves (MAST)
    - Extensible design for additional endpoints
    """

    def __init__(
        self,
        nasa_api_key: Optional[str] = None,
        mast_token: Optional[str] = None,
        config: Optional[APIConfig] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config or APIConfig()
        self.nasa_api_key = nasa_api_key or self.config.NASA_API_KEY
        self.mast_token = mast_token or self.config.MAST_TOKEN
        self.session = session or requests.Session()
        self.logger = get_logger()

        # Build rate limiter
        limits = {
            'nasa_open': self.config.RATE_LIMITS['nasa_open'],
            'mast': self.config.RATE_LIMITS['mast'],
            'exoplanet_archive': self.config.RATE_LIMITS['exoplanet_archive'],
        }
        self.rate_limiter = RateLimiter(limits)
        self.last_errors: dict[str, str] = {}  # capture last error per mission or endpoint
        self.last_success: dict[str, str] = {}  # capture variant or note of success per mission

    # ----------------------------- Internal Helpers ------------------------- #
    def _get_json(self, url: str, *, params: Dict | None = None, api_name: str = 'exoplanet_archive') -> any:
        self.rate_limiter.wait_if_needed(api_name, self.logger)

        def op():
            resp = self.session.get(url, params=params, timeout=60)
            resp.raise_for_status()
            return resp.json()

        return retry(op, retries=3, logger=self.logger)

    def _post_json(self, url: str, *, data: Dict, headers: Dict, api_name: str) -> any:
        self.rate_limiter.wait_if_needed(api_name, self.logger)

        def op():
            resp = self.session.post(url, data=json.dumps(data), headers=headers, timeout=120)
            resp.raise_for_status()
            return resp.json()

        return retry(op, retries=3, logger=self.logger)

    @staticmethod
    def _query_params(query: str) -> Dict:
        return {'query': query, 'format': 'json'}

    # ----------------------------- Public API Methods ----------------------- #
    def fetch_tess_toi(self) -> pd.DataFrame:
        """Adaptive fetch for TESS TOI table.

        Tries progressively smaller column sets defined in TESS_COLUMN_PRIORITIES.
        Records first successful variant and returns its DataFrame.
        Returns empty DataFrame if all variants fail.
        """
        # Build queries from priorities
        variants: list[tuple[str, str]] = []
        for cols in TESS_COLUMN_PRIORITIES:
            select_clause = ", ".join(cols)
            q = f"select {select_clause} from toi where tfopwg_disp is not null"
            variants.append((f"{len(cols)}c", q))
        # Append legacy full + minimal as last resort (if not already included)
        variants.append(("legacy_full", TESS_QUERY.replace('\n', ' ')))
        variants.append(("legacy_min", TESS_QUERY_MIN.replace('\n', ' ')))

        for label, query in variants:
            try:
                data = self._get_json(EXOPLANET_ARCHIVE_SYNC, params=self._query_params(query))
                df = pd.DataFrame(data)
                if not df.empty:
                    df['mission'] = 'TESS'
                self.logger.info(f"TESS fetch succeeded with variant {label} (rows={len(df)})")
                self.last_success['tess'] = label
                return df
            except Exception as exc:  # noqa: BLE001
                self.last_errors['tess'] = f"variant {label} failed: {exc}"  # record last failure
                self.logger.warning(f"TESS variant {label} failed: {exc}")
                continue
        self.logger.error("All TESS variants failed; returning empty DataFrame.")
        if 'tess' not in self.last_errors:
            self.last_errors['tess'] = 'All variants failed (no specific exception captured).'
        self.last_success.pop('tess', None)
        return pd.DataFrame()

    def fetch_kepler_koi(self) -> pd.DataFrame:
        data = self._get_json(EXOPLANET_ARCHIVE_SYNC, params=self._query_params(KEPLER_QUERY))
        df = pd.DataFrame(data)
        if not df.empty:
            df['mission'] = 'Kepler'
            self.last_success['kepler'] = f"rows={len(df)}"
        else:
            self.last_success.pop('kepler', None)
        return df

    def fetch_k2_candidates(self) -> pd.DataFrame:
        data = self._get_json(EXOPLANET_ARCHIVE_SYNC, params=self._query_params(K2_QUERY))
        df = pd.DataFrame(data)
        if not df.empty:
            df['mission'] = 'K2'
            self.last_success['k2'] = f"rows={len(df)}"
        else:
            self.last_success.pop('k2', None)
        return df

    def fetch_all_exoplanet_data(self) -> Dict[str, pd.DataFrame]:
        results: Dict[str, pd.DataFrame] = {}
        try:
            self.logger.info("Fetching Kepler KOI data...")
            results['kepler'] = self.fetch_kepler_koi()
        except Exception as exc:  # noqa: BLE001
            msg = f"Kepler fetch failed: {exc}"
            self.logger.error(msg)
            self.last_errors['kepler'] = str(exc)
            results['kepler'] = pd.DataFrame()
        try:
            self.logger.info("Fetching TESS TOI data...")
            results['tess'] = self.fetch_tess_toi()
        except Exception as exc:  # noqa: BLE001
            msg = f"TESS fetch failed (outer): {exc}"
            self.logger.error(msg)
            self.last_errors['tess'] = str(exc)
            results['tess'] = pd.DataFrame()
        try:
            self.logger.info("Fetching K2 candidates data...")
            results['k2'] = self.fetch_k2_candidates()
        except Exception as exc:  # noqa: BLE001
            msg = f"K2 fetch failed: {exc}"
            self.logger.error(msg)
            self.last_errors['k2'] = str(exc)
            results['k2'] = pd.DataFrame()
        return results

    def get_latest_discoveries(self, days: int = 30) -> pd.DataFrame:
        cutoff = (datetime.utcnow() - pd.Timedelta(days=days)).strftime('%Y-%m-%d')
        full_query = f"""
        select pl_name, hostname, disc_year, discoverymethod,
               pl_orbper, pl_rade, pl_masse, pl_eqt, pl_insol,
               st_teff, st_rad, st_mass, sy_dist, disc_pubdate
        from ps
        where disc_pubdate > '{cutoff}'
        """
        minimal_query = f"""
        select pl_name, disc_year, discoverymethod, disc_pubdate
        from ps
        where disc_pubdate > '{cutoff}'
        """
        try:
            data = self._get_json(EXOPLANET_ARCHIVE_SYNC, params=self._query_params(full_query))
            df = pd.DataFrame(data)
            return df
        except Exception as exc_full:  # noqa: BLE001
            self.last_errors['latest_full'] = str(exc_full)
            self.logger.warning(f"Latest discoveries full query failed; trying minimal. Error={exc_full}")
            try:
                data_min = self._get_json(EXOPLANET_ARCHIVE_SYNC, params=self._query_params(minimal_query))
                df_min = pd.DataFrame(data_min)
                return df_min
            except Exception as exc_min:  # noqa: BLE001
                self.last_errors['latest_min'] = str(exc_min)
                self.logger.error(f"Latest discoveries minimal query failed: {exc_min}")
                return pd.DataFrame()

    def fetch_light_curve(self, target_id: str, mission: str = 'TESS') -> Optional[Dict]:
        if not self.mast_token:
            self.logger.warning("MAST token not provided; cannot fetch light curves.")
            return None
        headers = {
            'Authorization': f'token {self.mast_token}',
            'Content-Type': 'application/json'
        }
        request = {
            "service": "Mast.Caom.Filtered",
            "params": {
                "columns": "*",
                "filters": [
                    {"paramName": "target_name", "values": [target_id]},
                    {"paramName": "obs_collection", "values": [mission]}
                ]
            }
        }
        return self._post_json(f"{MAST_BASE}/invoke", data=request, headers=headers, api_name='mast')

    def fetch_orbital_data(self, object_id: str) -> Dict:
        params = {
            'format': 'json',
            'COMMAND': object_id,
            'EPHEM_TYPE': 'ELEMENTS',
            'CENTER': '500@10'
        }
        self.rate_limiter.wait_if_needed('exoplanet_archive', self.logger)
        resp = self.session.get(HORIZONS_API, params=params, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def fetch_nasa_exoplanet_news(self, count: int = 5) -> List[Dict]:
        params = {'api_key': self.nasa_api_key, 'count': count}
        url = f"{NASA_OPEN_BASE}/planetary/apod"
        data = self._get_json(url, params=params, api_name='nasa_open')
        # ensure list form
        return data if isinstance(data, list) else [data]

    # Placeholder for streaming (not implemented due to no public endpoint)
    def stream_real_time_updates(self, callback: Callable[[pd.DataFrame], None], poll_seconds: int = 3600):
        self.logger.info("Starting simulated polling for new discoveries...")
        while True:
            try:
                latest = self.get_latest_discoveries(days=1)
                if not latest.empty:
                    callback(latest)
            except Exception as exc:  # noqa: BLE001
                self.logger.error(f"Streaming loop error: {exc}")
            time.sleep(poll_seconds)
