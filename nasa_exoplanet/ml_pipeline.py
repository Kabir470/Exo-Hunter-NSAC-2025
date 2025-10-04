"""Machine learning pipeline for exoplanet candidate classification.

Provides a RandomForest-based classifier when scikit-learn is available.
Falls back to a simple majority-class probabilistic baseline when scikit-learn
is not installed (useful for restricted environments, e.g., Python 3.13 before
binary wheels are broadly available).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import joblib

# Attempt optional XGBoost import for GPU/CPU accelerated training
try:  # pragma: no cover - environment dependent
    import xgboost as xgb  # type: ignore
    XGBOOST_AVAILABLE = True
except Exception:  # noqa: BLE001
    XGBOOST_AVAILABLE = False

# Attempt optional LightGBM import for GPU/CPU accelerated training
try:  # pragma: no cover - environment dependent
    import lightgbm as lgb  # type: ignore
    LIGHTGBM_AVAILABLE = True
except Exception:  # noqa: BLE001
    LIGHTGBM_AVAILABLE = False

from .api_manager import NASAExoplanetAPIManager
from .utils import get_logger

# ----------------------------- Optional scikit-learn import ----------------- #
try:  # pragma: no cover - environment dependent
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler as SKStandardScaler
    from sklearn.ensemble import RandomForestClassifier as SKRandomForest
    SKLEARN_AVAILABLE = True
except Exception:  # noqa: BLE001
    SKLEARN_AVAILABLE = False


# ----------------------------- Fallback Implementations --------------------- #
class FallbackScaler:
    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray):
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Scaler not fitted")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray):
        return self.fit(X).transform(X)


class FallbackRandomForest:
    """A minimal classifier that mimics scikit-learn API.

    Behavior: predicts the global majority class; probability distribution
    is the class frequency distribution.
    """
    def __init__(self):
        self.class_counts_: Dict[int, int] = {}
        self.classes_: np.ndarray | None = None
        self.proba_vector_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):  # noqa: D401 - mimic sklearn
        unique, counts = np.unique(y, return_counts=True)
        self.class_counts_ = dict(zip(unique, counts))
        self.classes_ = unique
        total = counts.sum()
        self.proba_vector_ = counts / total
        return self

    def predict(self, X: np.ndarray):
        if self.classes_ is None:
            raise ValueError("Model not fitted")
        majority_class = self.classes_[np.argmax(self.proba_vector_)]
        return np.full(shape=(X.shape[0],), fill_value=majority_class)

    def predict_proba(self, X: np.ndarray):
        if self.proba_vector_ is None or self.classes_ is None:
            raise ValueError("Model not fitted")
        # Repeat distribution for each sample
        return np.tile(self.proba_vector_, (X.shape[0], 1))


# ----------------------------- Data Classes --------------------------------- #
@dataclass
class TrainingResult:
    accuracy: float
    n_samples: int
    feature_count: int
    features: List[str]
    backend: str
    mission_counts: Dict[str, int] | None = None  # prepared sample counts per mission
    raw_counts: Dict[str, int] | None = None      # raw row counts before filtering
    used_missions: List[str] | None = None
    skipped_missions: List[str] | None = None
    message: str | None = None
    gpu_used: bool = False


class ExoplanetMLPipeline:
    """End-to-end ML pipeline with optional scikit-learn backend."""

    FEATURE_SETS = {
        'Kepler': [
            'koi_period', 'koi_prad', 'koi_teq', 'koi_insol', 'koi_model_snr',
            'koi_depth', 'koi_duration', 'koi_impact',
            'koi_steff', 'koi_slogg', 'koi_smet', 'koi_kepmag'
        ],
        'TESS': [
            'toi_period', 'toi_prad', 'toi_insol', 'toi_model_snr',
            'toi_depth', 'toi_dur', 'toi_impact',
            'st_teff', 'st_logg', 'st_met', 'st_tmag'
        ],
        'K2': [
            'k2c_period', 'k2c_ror', 'k2c_depth', 'k2c_dur', 'k2c_model_snr', 'k2c_impact',
            'st_teff', 'st_logg', 'st_metfe', 'st_rad'
        ],
    }

    TARGET_COLUMNS = {
        'Kepler': 'koi_disposition',
        'TESS': 'tfopwg_disp',
        'K2': 'k2c_disp',
    }

    TARGET_MAPPING = {
        'CONFIRMED': 1, 'CP': 1,
        'CANDIDATE': 0, 'PC': 0, 'APC': 0,
        'FALSE POSITIVE': -1, 'FP': -1
    }

    def __init__(self, api_manager: NASAExoplanetAPIManager, backend: str | None = None):
        self.api_manager = api_manager
        self.logger = get_logger()
        self.model = None  # type: ignore
        self.scaler = None
        self.feature_columns: List[str] | None = None
        self.training_data: Dict[str, pd.DataFrame] | None = None
        # Backend resolution order
        requested = (backend or '').lower() if backend else None
        if requested in {"xgboost", "xgb"}:
            if XGBOOST_AVAILABLE:
                self.backend = 'xgboost'
            else:
                self.logger.warning("Requested XGBoost backend not available; falling back.")
                self.backend = 'fallback'
        elif requested in {"lightgbm", "lgb"}:
            if LIGHTGBM_AVAILABLE:
                self.backend = 'lightgbm'
            else:
                self.logger.warning("Requested LightGBM backend not available; falling back.")
                self.backend = 'fallback'
        elif requested in {"fallback", "baseline"}:
            self.backend = 'fallback'
        else:
            # auto detection preference order
            if XGBOOST_AVAILABLE:
                self.backend = 'xgboost'
            elif LIGHTGBM_AVAILABLE:
                self.backend = 'lightgbm'
            else:
                self.backend = 'fallback'
        # Scaler (only meaningful for numeric tree feature scaling sometimes optional)
        if self.backend == 'fallback':
            self.scaler = FallbackScaler()
        else:
            # Identity scaler for tree-based model
            class IdentityScaler:  # noqa: D401 - simple inline
                def fit(self, X):
                    return self
                def transform(self, X):  # noqa: D401
                    return X
                def fit_transform(self, X):
                    return X
            self.scaler = IdentityScaler()
        # XGBoost label mapping (used only when backend == xgboost)
        self._xgb_label_to_index: Dict[int, int] | None = None
        self._xgb_index_to_label: Dict[int, int] | None = None
        # additional LightGBM label mappings
        self._lgb_label_to_index: Dict[int, int] | None = None
        self._lgb_index_to_label: Dict[int, int] | None = None

    # ----------------------------- Feature Engineering ---------------------- #
    def prepare_features(self, df: pd.DataFrame, mission: str) -> Tuple[pd.DataFrame, pd.Series]:
        mission_key = mission.capitalize()
        features = [f for f in self.FEATURE_SETS[mission_key] if f in df.columns]
        target_col = self.TARGET_COLUMNS[mission_key]
        cols_needed = features + [target_col]
        df_subset = df[cols_needed].copy()
        df_subset.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_subset.dropna(inplace=True)
        if df_subset.empty:
            return pd.DataFrame(columns=features), pd.Series(dtype=int)
        df_subset['target'] = df_subset[target_col].map(self.TARGET_MAPPING)
        df_subset = df_subset[df_subset['target'].notna()]
        X = df_subset[features]
        y = df_subset['target'].astype(int)
        return X, y

    # ----------------------------- Training -------------------------------- #
    def train_model(self, *, force_refresh: bool = False, provided_data: Dict[str, pd.DataFrame] | None = None,
                    test_size: float = 0.2, random_state: int = 42) -> TrainingResult:
        self.logger.info(
            ("Fetching live training data from NASA APIs..." if provided_data is None else "Using provided training data...") +
            f" Backend={self.backend}"
        )
        if force_refresh or self.training_data is None:
            self.training_data = provided_data or self.api_manager.fetch_all_exoplanet_data()

        all_X: List[pd.DataFrame] = []
        all_y: List[pd.Series] = []
        mission_counts: Dict[str, int] = {}
        raw_counts: Dict[str, int] = {}
        used_missions: List[str] = []
        skipped_missions: List[str] = []

        for mission_key, df in self.training_data.items():
            raw_counts[mission_key] = len(df) if df is not None else 0
            if df is None or df.empty:
                skipped_missions.append(mission_key)
                continue
            mission_name = mission_key.capitalize()
            if mission_name not in self.FEATURE_SETS:
                skipped_missions.append(mission_key)
                continue
            X, y = self.prepare_features(df, mission_name)
            mission_counts[mission_key] = len(X)
            if not X.empty and not y.empty:
                used_missions.append(mission_key)
                all_X.append(X)
                all_y.append(y)
            else:
                skipped_missions.append(mission_key)
                self.logger.warning(f"No usable rows after preprocessing for mission {mission_key}")

        if not all_X:
            msg = "No training samples prepared from any mission (all empty or filtered out)."
            self.logger.warning(msg)
            return TrainingResult(
                accuracy=0.0,
                n_samples=0,
                feature_count=0,
                features=[],
                backend=self.backend,
                mission_counts=mission_counts or {},
                raw_counts=raw_counts or {},
                used_missions=used_missions,
                skipped_missions=skipped_missions,
                message=msg
            )

        X_all = pd.concat(all_X, ignore_index=True)
        y_all = pd.concat(all_y, ignore_index=True)
        self.feature_columns = X_all.columns.tolist()

        # Split or simple partition depending on backend availability
        if SKLEARN_AVAILABLE and y_all.nunique() > 1:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state,
                stratify=y_all if y_all.nunique() > 1 else None
            )
        else:  # fallback simple split
            split_idx = int(len(X_all) * (1 - test_size))
            X_train, X_test = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
            y_train, y_test = y_all.iloc[:split_idx], y_all.iloc[split_idx:]

        # Scale / prepare arrays
        X_train_np = X_train.to_numpy(dtype=float)
        X_test_np = X_test.to_numpy(dtype=float)
        X_train_scaled = self.scaler.fit_transform(X_train_np)
        X_test_scaled = self.scaler.transform(X_test_np)

        if self.backend == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise RuntimeError("XGBoost backend selected but xgboost is not installed.")
            unique_labels = sorted(y_all.unique())
            self._xgb_label_to_index = {lab: i for i, lab in enumerate(unique_labels)}
            self._xgb_index_to_label = {i: lab for lab, i in self._xgb_label_to_index.items()}
            y_train_idx = y_train.map(self._xgb_label_to_index).to_numpy()
            y_test_idx = y_test.map(self._xgb_label_to_index).to_numpy()
            dtrain = xgb.DMatrix(X_train_scaled, label=y_train_idx, feature_names=self.feature_columns)
            dtest = xgb.DMatrix(X_test_scaled, label=y_test_idx, feature_names=self.feature_columns)
            params = {
                'objective': 'multi:softprob',
                'num_class': len(unique_labels),
                'max_depth': 8,
                'eta': 0.15,
                'subsample': 0.85,
                'colsample_bytree': 0.8,
                'eval_metric': 'mlogloss'
            }
            gpu_used = False
            if self._gpu_supported():
                # Use modern XGBoost device specification; predictor auto-detected
                params['tree_method'] = 'hist'
                params['device'] = 'cuda'
                params['predictor'] = 'gpu_predictor'
            else:
                params['tree_method'] = 'hist'
            watchlist = [(dtrain, 'train'), (dtest, 'eval')]
            try:
                booster = xgb.train(params, dtrain, num_boost_round=140, evals=watchlist, verbose_eval=False)
                gpu_used = ('device' in params and params['device'] == 'cuda')
                self.model = booster
                self.backend = 'xgboost-gpu' if gpu_used else 'xgboost-cpu'
            except Exception as exc:  # noqa: BLE001
                if 'device' in params and params.get('device') == 'cuda':
                    self.logger.warning(f"GPU training failed ({exc}); retrying CPU.")
                    # remove gpu specific params and retry
                    params.pop('device', None)
                    params.pop('predictor', None)
                    try:
                        booster = xgb.train(params, dtrain, num_boost_round=140, evals=watchlist, verbose_eval=False)
                        self.model = booster
                        self.backend = 'xgboost-cpu'
                        gpu_used = False
                    except Exception as exc2:  # noqa: BLE001
                        self.logger.error(f"CPU retry failed: {exc2}; falling back baseline.")
                        self.backend = 'fallback'
                if self.backend.startswith('xgboost') and self.model is None:
                    self.logger.warning("Falling back to baseline model due to XGBoost failure.")
                    self.model = FallbackRandomForest().fit(X_train_scaled, y_train.to_numpy())
                    self.backend = 'fallback'
                    gpu_used = False
            if self.backend.startswith('xgboost'):
                y_pred_idx = np.argmax(self.model.predict(dtest), axis=1)  # type: ignore
                y_pred = np.array([self._xgb_index_to_label[i] for i in y_pred_idx])
                accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
            else:
                y_pred = self.model.predict(X_test_scaled)
                accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
        elif self.backend == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                self.logger.warning("LightGBM not available; falling back baseline.")
                self.backend = 'fallback'
            else:
                # Map labels to 0..K-1 for LightGBM if needed
                unique_labels = sorted(y_all.unique())
                self._lgb_label_to_index = {lab: i for i, lab in enumerate(unique_labels)}
                self._lgb_index_to_label = {i: lab for lab, i in self._lgb_label_to_index.items()}
                y_train_idx = y_train.map(self._lgb_label_to_index).to_numpy()
                y_test_idx = y_test.map(self._lgb_label_to_index).to_numpy()
                params = {
                    'objective': 'multiclass',
                    'num_class': len(unique_labels),
                    'learning_rate': 0.12,
                    'num_leaves': 64,
                    'max_depth': -1,
                    'feature_fraction': 0.85,
                    'bagging_fraction': 0.85,
                    'bagging_freq': 1,
                    'min_data_in_leaf': 20,
                    'verbosity': -1
                }
                # GPU attempt for AMD (OpenCL). User must have built lightgbm with GPU support.
                force_cpu = os.getenv('EXO_FORCE_CPU') == '1'
                if not force_cpu and os.getenv('EXO_FORCE_GPU') == '1':
                    params['device_type'] = 'gpu'
                elif not force_cpu:
                    # heuristic: try gpu first; fallback inside except
                    params['device_type'] = 'gpu'
                try:
                    train_set = lgb.Dataset(X_train_scaled, label=y_train_idx)
                    valid_set = lgb.Dataset(X_test_scaled, label=y_test_idx, reference=train_set)
                    model = lgb.train(params, train_set, num_boost_round=300, valid_sets=[valid_set], verbose_eval=False)
                    self.model = model
                    gpu_used = params.get('device_type') == 'gpu'
                    self.backend = 'lightgbm-gpu' if gpu_used else 'lightgbm-cpu'
                    y_raw = model.predict(X_test_scaled)
                    y_pred_idx = np.argmax(y_raw, axis=1)
                    y_pred = np.array([self._lgb_index_to_label[i] for i in y_pred_idx])
                    accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
                except Exception as exc:  # noqa: BLE001
                    if params.get('device_type') == 'gpu':
                        self.logger.warning(f"LightGBM GPU path failed ({exc}); retrying CPU.")
                        params.pop('device_type', None)
                        try:
                            train_set = lgb.Dataset(X_train_scaled, label=y_train_idx)
                            valid_set = lgb.Dataset(X_test_scaled, label=y_test_idx, reference=train_set)
                            model = lgb.train(params, train_set, num_boost_round=300, valid_sets=[valid_set], verbose_eval=False)
                            self.model = model
                            self.backend = 'lightgbm-cpu'
                            y_raw = model.predict(X_test_scaled)
                            y_pred_idx = np.argmax(y_raw, axis=1)
                            y_pred = np.array([self._lgb_index_to_label[i] for i in y_pred_idx])
                            accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
                        except Exception as exc2:  # noqa: BLE001
                            self.logger.error(f"LightGBM CPU retry failed: {exc2}; using fallback baseline.")
                            self.backend = 'fallback'
                            self.model = FallbackRandomForest().fit(X_train_scaled, y_train.to_numpy())
                            y_pred = self.model.predict(X_test_scaled)
                            accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
                            gpu_used = False
                    else:
                        self.logger.error(f"LightGBM training failed: {exc}; falling back baseline.")
                        self.backend = 'fallback'
                        self.model = FallbackRandomForest().fit(X_train_scaled, y_train.to_numpy())
                        y_pred = self.model.predict(X_test_scaled)
                        accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
                        gpu_used = False
                # ensure gpu_used defined if success path
                if 'gpu_used' not in locals():
                    gpu_used = self.backend == 'lightgbm-gpu'
        else:
            # Baseline (existing logic)
            self.model = FallbackRandomForest().fit(X_train_scaled, y_train.to_numpy())
            y_pred = self.model.predict(X_test_scaled)
            accuracy = float((y_pred == y_test.to_numpy()).mean()) if len(y_test) else 0.0
            gpu_used = False

        self.logger.info(f"Model trained. Accuracy={accuracy:.4f} Samples={len(X_all)} Backend={self.backend}")
        return TrainingResult(
            accuracy=accuracy,
            n_samples=len(X_all),
            feature_count=len(self.feature_columns),
            features=self.feature_columns,
            backend=self.backend,
            mission_counts=mission_counts,
            raw_counts=raw_counts,
            used_missions=used_missions,
            skipped_missions=skipped_missions,
            message=None,
            gpu_used=gpu_used
        )

    # ----------------------------- Prediction ------------------------------- #
    def predict_new_candidates(self) -> pd.DataFrame:
        if self.model is None or self.feature_columns is None:
            raise ValueError("Model not trained. Call train_model() first.")
        self.logger.info("Fetching latest candidate data for prediction...")
        latest = self.api_manager.fetch_all_exoplanet_data()
        prediction_frames: List[pd.DataFrame] = []
        for mission_key, df in latest.items():
            mission_name = mission_key.capitalize()
            if mission_name == 'Kepler':
                candidates = df[df['koi_disposition'] == 'CANDIDATE']
            elif mission_name == 'TESS':
                if 'tfopwg_disp' in df.columns:
                    candidates = df[df['tfopwg_disp'].isin(['PC', 'APC'])]
                else:
                    continue
            elif mission_name == 'K2':
                candidates = df[df['k2c_disp'] == 'CANDIDATE']
            else:
                continue
            if candidates.empty:
                continue
            X, _ = self.prepare_features(candidates, mission_name)
            if X.empty:
                continue
            X_aligned = X.reindex(columns=self.feature_columns, fill_value=0)
            X_scaled = self.scaler.transform(X_aligned.to_numpy(dtype=float))
            if self.backend.startswith('xgboost') and XGBOOST_AVAILABLE:
                dmat = xgb.DMatrix(X_scaled, feature_names=self.feature_columns)
                proba = self.model.predict(dmat)  # type: ignore
                y_pred_idx = np.argmax(proba, axis=1)
                if self._xgb_index_to_label is None:
                    raise ValueError("Missing XGBoost label mapping.")
                y_pred = np.array([self._xgb_index_to_label[i] for i in y_pred_idx])
                confidence = proba.max(axis=1)
            elif self.backend.startswith('lightgbm') and LIGHTGBM_AVAILABLE:
                y_raw = self.model.predict(X_scaled)  # type: ignore
                y_pred_idx = np.argmax(y_raw, axis=1)
                if self._lgb_index_to_label is not None:
                    y_pred = np.array([self._lgb_index_to_label[i] for i in y_pred_idx])
                else:
                    y_pred = y_pred_idx
                confidence = y_raw.max(axis=1)
            else:
                y_pred = self.model.predict(X_scaled)
                proba = self.model.predict_proba(X_scaled)
                confidence = np.max(proba, axis=1)
            df_result = candidates.copy()
            df_result['ml_prediction'] = y_pred
            df_result['confidence'] = confidence
            df_result['mission'] = mission_key
            prediction_frames.append(df_result)
        if not prediction_frames:
            return pd.DataFrame()
        return pd.concat(prediction_frames, ignore_index=True)

    # ----------------------------- Persistence ------------------------------ #
    def save_model(self, path: str = 'exoplanet_model.pkl') -> None:
        if self.model is None or self.feature_columns is None:
            raise ValueError("No trained model to save.")
        payload = {
            'model': self.model,
            'scaler': self.scaler,
            'features': self.feature_columns,
            'backend': self.backend,
            'xgb_label_to_index': self._xgb_label_to_index,
            'xgb_index_to_label': self._xgb_index_to_label
        }
        joblib.dump(payload, path)
        self.logger.info(f"Model saved to {path}")

    def load_model(self, path: str = 'exoplanet_model.pkl') -> None:
        saved = joblib.load(path)
        self.model = saved['model']
        self.scaler = saved['scaler']
        self.feature_columns = saved['features']
        self.backend = saved.get('backend', 'unknown')
        self._xgb_label_to_index = saved.get('xgb_label_to_index')
        self._xgb_index_to_label = saved.get('xgb_index_to_label')
        self.logger.info(f"Model loaded from {path} (backend={self.backend})")

    def _gpu_supported(self) -> bool:  # override previous heuristic
        if not XGBOOST_AVAILABLE:
            return False
        # environment overrides
        if os.getenv('EXO_FORCE_CPU') == '1':
            return False
        if os.getenv('EXO_FORCE_GPU') == '1':  # trust user
            return True
        return _runtime_gpu_check()


# GPU capability cache
_GPU_RUNTIME_CHECKED = False
_GPU_RUNTIME_AVAILABLE = False

def _runtime_gpu_check() -> bool:  # lightweight once-per-process check
    global _GPU_RUNTIME_CHECKED, _GPU_RUNTIME_AVAILABLE
    if _GPU_RUNTIME_CHECKED:
        return _GPU_RUNTIME_AVAILABLE
    if not XGBOOST_AVAILABLE:
        _GPU_RUNTIME_CHECKED = True
        return False
    try:  # attempt a micro train on tiny synthetic data
        import numpy as _np
        import xgboost as _xgb  # type: ignore
        X = _np.random.rand(16, 4)
        y = _np.random.randint(0, 2, 16)
        d = _xgb.DMatrix(X, label=y)
        _xgb.train({'tree_method': 'hist', 'device': 'cuda', 'max_depth': 1, 'objective': 'binary:logistic'}, d, num_boost_round=1, verbose_eval=False)
        _GPU_RUNTIME_AVAILABLE = True
    except Exception:
        _GPU_RUNTIME_AVAILABLE = False
    _GPU_RUNTIME_CHECKED = True
    return _GPU_RUNTIME_AVAILABLE
