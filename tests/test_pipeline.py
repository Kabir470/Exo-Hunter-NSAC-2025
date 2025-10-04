import pandas as pd
import numpy as np
import pytest

from nasa_exoplanet.api_manager import NASAExoplanetAPIManager
from nasa_exoplanet.ml_pipeline import ExoplanetMLPipeline

RNG = np.random.default_rng(42)


def _ensure_labels(series: pd.Series, labels: list[str]):
    """Force at least one of each label at deterministic positions.

    Copy the series to avoid pandas SettingWithCopyWarning when mutating
    a slice-view in tests.
    """
    series = series.copy()
    for i, label in enumerate(labels):
        series.iloc[i] = label
    return series


def _make_kepler(n=30):
    df = pd.DataFrame({
        'koi_period': RNG.uniform(0.5, 50, n),
        'koi_prad': RNG.uniform(0.5, 10, n),
        'koi_teq': RNG.uniform(100, 1500, n),
        'koi_insol': RNG.uniform(0.1, 1000, n),
        'koi_model_snr': RNG.uniform(5, 50, n),
        'koi_depth': RNG.uniform(50, 5000, n),
        'koi_duration': RNG.uniform(0.5, 20, n),
        'koi_impact': RNG.uniform(0, 1, n),
        'koi_steff': RNG.uniform(3500, 6500, n),
        'koi_slogg': RNG.uniform(3.5, 5, n),
        'koi_smet': RNG.uniform(-0.5, 0.5, n),
        'koi_kepmag': RNG.uniform(8, 16, n),
        'koi_disposition': np.random.choice(['CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE'], size=n, p=[0.4,0.4,0.2])
    })
    df['koi_disposition'] = _ensure_labels(df['koi_disposition'], ['CONFIRMED','CANDIDATE','FALSE POSITIVE'])
    return df


def _make_tess(n=30):
    df = pd.DataFrame({
        'toi_period': RNG.uniform(0.5, 50, n),
        'toi_prad': RNG.uniform(0.5, 10, n),
        'toi_insol': RNG.uniform(0.1, 1000, n),
        'toi_model_snr': RNG.uniform(5, 50, n),
        'toi_depth': RNG.uniform(50, 5000, n),
        'toi_dur': RNG.uniform(0.5, 20, n),
        'toi_impact': RNG.uniform(0, 1, n),
        'st_teff': RNG.uniform(3500, 6500, n),
        'st_logg': RNG.uniform(3.5, 5, n),
        'st_met': RNG.uniform(-0.5, 0.5, n),
        'st_tmag': RNG.uniform(5, 15, n),
        'tfopwg_disp': np.random.choice(['CP', 'PC', 'FP'], size=n, p=[0.4,0.4,0.2])
    })
    df['tfopwg_disp'] = _ensure_labels(df['tfopwg_disp'], ['CP','PC','FP'])
    return df


def _make_k2(n=30):
    df = pd.DataFrame({
        'k2c_period': RNG.uniform(0.5, 50, n),
        'k2c_ror': RNG.uniform(0.01, 0.2, n),
        'k2c_depth': RNG.uniform(50, 5000, n),
        'k2c_dur': RNG.uniform(0.5, 20, n),
        'k2c_model_snr': RNG.uniform(5, 50, n),
        'k2c_impact': RNG.uniform(0, 1, n),
        'st_teff': RNG.uniform(3500, 6500, n),
        'st_logg': RNG.uniform(3.5, 5, n),
        'st_metfe': RNG.uniform(-0.5, 0.5, n),
        'st_rad': RNG.uniform(0.5, 2.5, n),
        'k2c_disp': np.random.choice(['CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE'], size=n, p=[0.4,0.4,0.2])
    })
    df['k2c_disp'] = _ensure_labels(df['k2c_disp'], ['CONFIRMED','CANDIDATE','FALSE POSITIVE'])
    return df


def synthetic_dataset():
    return {
        'kepler': _make_kepler(),
        'tess': _make_tess(),
        'k2': _make_k2(),
    }


def test_training_with_synthetic_data():
    api = NASAExoplanetAPIManager()
    pipe = ExoplanetMLPipeline(api)
    data = synthetic_dataset()
    result = pipe.train_model(force_refresh=True, provided_data=data)
    assert result.n_samples > 0
    assert result.feature_count > 0
    assert pipe.model is not None
    assert pipe.feature_columns is not None


def test_prediction_with_monkeypatched_fetch(monkeypatch):
    api = NASAExoplanetAPIManager()
    pipe = ExoplanetMLPipeline(api)
    data = synthetic_dataset()
    pipe.train_model(force_refresh=True, provided_data=data)

    def fake_fetch():
        # Ensure some candidate statuses present
        ds = synthetic_dataset()
        ds['kepler'].loc[:5, 'koi_disposition'] = 'CANDIDATE'
        ds['tess'].loc[:5, 'tfopwg_disp'] = 'PC'
        ds['k2'].loc[:5, 'k2c_disp'] = 'CANDIDATE'
        return ds

    monkeypatch.setattr(api, 'fetch_all_exoplanet_data', fake_fetch)
    preds = pipe.predict_new_candidates()
    assert isinstance(preds, pd.DataFrame)
    if not preds.empty:
        assert 'ml_prediction' in preds.columns
        assert 'confidence' in preds.columns
