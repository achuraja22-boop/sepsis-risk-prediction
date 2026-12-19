"""Command-line interface for PhysioNet 2019 download, audit, training, cross-hospital eval & serving."""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

import uvicorn

from sepsis_icu.data.downloader import download_physionet_2019
from sepsis_icu.data.loader import audit_cohort, load_cohort
from sepsis_icu.experiment import run_benchmark_suite, run_cross_hospital_benchmark
from sepsis_icu.models.recurrent import RecurrentTrainerConfig


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sepsis-icu",
        description="Early Sepsis Risk Prediction (PhysioNet 2019): XGBoost/LightGBM vs GRU-D/Masked LSTM",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download PhysioNet 2019 .psv stays from AWS S3")
    p_dl.add_argument("--max-per-hospital", type=int, default=2000, help="Stays per hospital (0 = all 40,336 stays)")
    p_dl.add_argument("--concurrency", type=int, default=160, help="Concurrent HTTP connections")

    p_aud = sub.add_parser("audit", help="Audit cohort size, sepsis prevalence, and missingness profile")
    p_aud.add_argument("--source", choices=["auto", "physionet", "synthetic"], default="auto")

    p_tr = sub.add_parser("train", help="Run zero-leakage 5-tier ablation benchmark & save models")
    p_tr.add_argument("--source", choices=["auto", "physionet", "synthetic"], default="auto")
    p_tr.add_argument("--max-per-hospital", type=int, default=0, help="Optional cap per hospital (0 = all loaded)")
    p_tr.add_argument("--epochs", type=int, default=16, help="Max epochs for GRU-D & Masked LSTM")
    p_tr.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension for GRU-D & Masked LSTM")
    p_tr.add_argument("--no-cv", action="store_true", help="Skip 5-fold GroupKFold tree CV")
    p_tr.add_argument("--seed", type=int, default=42)

    p_ch = sub.add_parser("cross-hospital", help="Run Set A -> Set B and Set B -> Set A transfer benchmark")
    p_ch.add_argument("--source", choices=["auto", "physionet", "synthetic"], default="auto")
    p_ch.add_argument("--max-per-hospital", type=int, default=0)
    p_ch.add_argument("--epochs", type=int, default=14)
    p_ch.add_argument("--seed", type=int, default=42)

    p_srv = sub.add_parser("serve", help="Start FastAPI clinical scoring server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "download":
        manifest = download_physionet_2019(
            max_per_hospital=args.max_per_hospital,
            concurrency=args.concurrency,
        )
        print(json.dumps(manifest, indent=2))
        return

    if args.command == "audit":
        cohort = load_cohort(source=args.source)
        print(json.dumps(audit_cohort(cohort), indent=2))
        return

    if args.command == "train":
        cohort = load_cohort(source=args.source, max_per_hospital=args.max_per_hospital)
        cfg = RecurrentTrainerConfig(
            hidden_dim=args.hidden_dim,
            max_epochs=args.epochs,
            seed=args.seed,
        )
        res = run_benchmark_suite(
            cohort,
            seed=args.seed,
            recurrent_cfg=cfg,
            run_cv=not args.no_cv,
            save_artifacts=True,
        )
        compact = {
            "source": res["cohort_audit"]["source"],
            "splits": res["split_counts"],
            "elapsed_seconds": res["elapsed_seconds"],
            "models": {
                k: {
                    "normalized_utility": round(float(v["normalized_utility"]), 4),
                    "auroc": round(float(v["auroc"]), 4),
                    "auprc": round(float(v["auprc"]), 4),
                    "fa_per_24h": round(float(v["false_alarms_per_24h"]), 2),
                    "median_lead_h": round(float(v["median_lead_time_h"]), 2),
                    "ece": round(float(v["ece"]), 4),
                }
                for k, v in res["benchmark_metrics"].items()
            },
        }
        print(json.dumps(compact, indent=2))
        return

    if args.command == "cross-hospital":
        cohort = load_cohort(source=args.source, max_per_hospital=args.max_per_hospital)
        cfg = RecurrentTrainerConfig(max_epochs=args.epochs, seed=args.seed)
        res = run_cross_hospital_benchmark(cohort, seed=args.seed, recurrent_cfg=cfg, save_artifacts=True)
        print(json.dumps(res, indent=2))
        return

    if args.command == "serve":
        uvicorn.run("sepsis_icu.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
