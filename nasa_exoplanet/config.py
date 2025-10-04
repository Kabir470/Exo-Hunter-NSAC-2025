from __future__ import annotations
import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

@dataclass(frozen=True)
class APIConfig:
    """Configuration and rate-limits for external services.

    Environment Variables:
        NASA_API_KEY: API key for https://api.nasa.gov (default 'DEMO_KEY').
        MAST_TOKEN: Token for MAST archive (optional).
    """
    NASA_API_KEY: str = os.getenv("NASA_API_KEY", "DEMO_KEY")
    MAST_TOKEN: str | None = os.getenv("MAST_TOKEN")

    # (calls, period_seconds)
    RATE_LIMITS: dict = None  # type: ignore

    def __post_init__(self):
        object.__setattr__(self, "RATE_LIMITS", {
            'nasa_open': (1000, 3600),      # 1000 per hour
            'mast': (10, 1),                # 10 per second
            'exoplanet_archive': (100, 60), # 100 per minute
        })
