"""Utility helpers: logging setup, rate limiting, retry logic."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional
import time
import logging
import threading

_logger: Optional[logging.Logger] = None


def get_logger(name: str = "nasa_exoplanet") -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = logging.getLogger(name)
        if not _logger.handlers:
            handler = logging.StreamHandler()
            fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
            handler.setFormatter(fmt)
            _logger.addHandler(handler)
            _logger.setLevel(logging.INFO)
    return _logger


class RateLimiter:
    """Simple in-memory rate limiter supporting multiple buckets.

    Maintains per-API call timestamps and enforces (max_calls, period_seconds).
    Thread-safe, allows injection of time provider for tests.
    """
    def __init__(self, limits: Dict[str, tuple[int, int]], time_func: Callable[[], float] | None = None):
        self.limits = limits
        self.history: Dict[str, List[float]] = {k: [] for k in limits}
        self._lock = threading.Lock()
        self.time_func = time_func or time.time

    def register(self, name: str) -> float:
        """Register a call; returns required sleep seconds (0 if none)."""
        if name not in self.limits:
            return 0.0
        with self._lock:
            now = self.time_func()
            max_calls, period = self.limits[name]
            window_start = now - period
            self.history[name] = [t for t in self.history[name] if t >= window_start]
            if len(self.history[name]) < max_calls:
                self.history[name].append(now)
                return 0.0
            # Need to wait; compute until earliest timestamp exits window
            earliest = self.history[name][0]
            wait = period - (now - earliest)
            return max(wait, 0.0)

    def wait_if_needed(self, name: str, logger: logging.Logger | None = None):
        delay = self.register(name)
        if delay > 0:
            if logger:
                logger.warning(f"Rate limit reached for {name}; sleeping {delay:.2f}s")
            time.sleep(delay)


def exponential_backoff(retries: int) -> List[float]:
    return [min(2 ** i, 30) for i in range(retries)]


def retry(operation: Callable[[], any], *, retries: int = 3, logger: logging.Logger | None = None):
    for attempt, delay in enumerate(exponential_backoff(retries)):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            if logger:
                logger.warning(f"Operation failed (attempt {attempt+1}/{retries}): {exc}; retrying in {delay}s")
            time.sleep(delay)

