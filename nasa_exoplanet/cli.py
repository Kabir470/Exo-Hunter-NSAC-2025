"""Command-line interface for NASA Exoplanet project.

Usage examples (after installing requirements):
    python -m nasa_exoplanet.cli train --force
    python -m nasa_exoplanet.cli predict --output predictions.csv
    python -m nasa_exoplanet.cli news --count 3
    python -m nasa_exoplanet.cli monitor --interval 1800

Environment variables:
    NASA_API_KEY, MAST_TOKEN (optional)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

from .api_manager import NASAExoplanetAPIManager
from .ml_pipeline import ExoplanetMLPipeline
from .monitor import ExoplanetMonitor
from .utils import get_logger


logger = get_logger("nasa_exoplanet.cli")


def cmd_train(args: argparse.Namespace):
    api = NASAExoplanetAPIManager()
    pipeline = ExoplanetMLPipeline(api, backend=args.backend)
    result = pipeline.train_model(force_refresh=args.force)
    pipeline.save_model(args.model)
    print(json.dumps({
        'accuracy': result.accuracy,
        'samples': result.n_samples,
        'features': result.features,
        'feature_count': result.feature_count,
        'model_path': args.model,
        'backend': result.backend
    }, indent=2))


def cmd_predict(args: argparse.Namespace):
    api = NASAExoplanetAPIManager()
    pipeline = ExoplanetMLPipeline(api)
    pipeline.load_model(args.model)
    preds = pipeline.predict_new_candidates()
    if preds.empty:
        print("No predictions generated.")
        return
    if args.min_confidence is not None:
        preds = preds[preds['confidence'] >= args.min_confidence]
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(args.output, index=False)
        print(f"Saved {len(preds)} predictions to {args.output}")
    else:
        # Show head
        print(preds.head(10).to_string())


def cmd_fetch_latest(args: argparse.Namespace):
    api = NASAExoplanetAPIManager()
    df = api.get_latest_discoveries(days=args.days)
    if df.empty:
        print("No recent discoveries in that window.")
        return
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Saved {len(df)} rows to {args.output}")
    else:
        print(df.head(20).to_string())


def cmd_news(args: argparse.Namespace):
    api = NASAExoplanetAPIManager()
    news = api.fetch_nasa_exoplanet_news(count=args.count)
    for item in news:
        title = item.get('title') or item.get('date')
        print(f"- {title}: {item.get('url','(no url)')}")


def cmd_monitor(args: argparse.Namespace):
    import asyncio

    async def main_async():
        api = NASAExoplanetAPIManager()
        pipeline = ExoplanetMLPipeline(api, backend=args.backend)
        if args.model and Path(args.model).exists():
            pipeline.load_model(args.model)
        else:
            pipeline.train_model(force_refresh=True)
            pipeline.save_model(args.model)
        monitor = ExoplanetMonitor(api, pipeline)

        async def on_alert(df: pd.DataFrame):
            print(f"ALERT: {len(df)} high-confidence candidates:")
            cols = [c for c in ('kepoi_name','toipfx','epic_name') if c in df.columns]
            for _, row in df.iterrows():
                name = next((row[c] for c in cols if c in row and pd.notna(row[c])), 'Unknown')
                print(f"  - {name} conf={row['confidence']:.2f} pred={row['ml_prediction']}")

        await monitor.run(interval_seconds=args.interval, days=args.days, confidence_threshold=args.min_confidence, on_alert=on_alert)

    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("Monitoring stopped.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NASA Exoplanet Detection Toolkit")
    sub = p.add_subparsers(dest='command', required=True)

    sp_train = sub.add_parser('train', help='Train model on latest data')
    sp_train.add_argument('--force', action='store_true', help='Force re-fetch of data')
    sp_train.add_argument('--model', default='exoplanet_model.pkl', help='Path to save model file')
    sp_train.add_argument('--backend', choices=['auto','xgboost','fallback'], default='auto', help='Training backend (auto selects best available)')
    sp_train.set_defaults(func=cmd_train)

    sp_predict = sub.add_parser('predict', help='Predict on latest candidates')
    sp_predict.add_argument('--model', default='exoplanet_model.pkl', help='Model file to load')
    sp_predict.add_argument('--min-confidence', type=float, help='Filter predictions below threshold')
    sp_predict.add_argument('--output', help='Optional CSV output path')
    sp_predict.set_defaults(func=cmd_predict)

    sp_latest = sub.add_parser('fetch-latest', help='Fetch recent discoveries')
    sp_latest.add_argument('--days', type=int, default=30)
    sp_latest.add_argument('--output')
    sp_latest.set_defaults(func=cmd_fetch_latest)

    sp_news = sub.add_parser('news', help='Fetch NASA APOD items (general news)')
    sp_news.add_argument('--count', type=int, default=5)
    sp_news.set_defaults(func=cmd_news)

    sp_monitor = sub.add_parser('monitor', help='Run continuous monitor loop (polling)')
    sp_monitor.add_argument('--interval', type=int, default=3600, help='Polling interval seconds')
    sp_monitor.add_argument('--days', type=int, default=1, help='Look-back window for new discoveries')
    sp_monitor.add_argument('--min-confidence', type=float, default=0.9)
    sp_monitor.add_argument('--model', default='exoplanet_model.pkl')
    sp_monitor.add_argument('--backend', choices=['auto','xgboost','fallback'], default='auto', help='Backend for (re)training if needed')
    sp_monitor.set_defaults(func=cmd_monitor)

    return p


def main(argv: list[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':  # pragma: no cover
    main()
