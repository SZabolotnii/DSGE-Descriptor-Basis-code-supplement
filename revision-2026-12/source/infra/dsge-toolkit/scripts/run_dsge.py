#!/usr/bin/env python3
"""CLI driver for `dsge-toolkit`.

Quick start:
    # Synthetic HAR benchmark (offline-friendly)
    python run_dsge.py --synthetic-har

    # Compare bases on synthetic HAR
    python run_dsge.py --synthetic-har --compare-bases

    # PATP α-sweep on synthetic HAR
    python run_dsge.py --synthetic-har --patp-sweep

    # Real UCI HAR (after downloading + extracting)
    python run_dsge.py --uci-har /path/to/UCI_HAR_Dataset --hybrid

    # Custom data
    python run_dsge.py --X-train X_tr.npy --y-train y_tr.npy \\
                       --X-test X_te.npy --y-test y_te.npy \\
                       --basis fractional --n 3 --hybrid trad.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsge_pipeline import patp_alpha_sweep, run_dsge_pipeline  # noqa: E402
from har_loader import load_uci_har, make_synthetic_har  # noqa: E402
from kunchenko_features import DSGEFeatureExtractor  # noqa: E402
from verify_dsge import (  # noqa: E402
    bootstrap_compare,
    patp_boundary_check,
    verification_report,
)


def _load_data(args) -> dict:
    """Pick a data source from CLI args. Returns the standard dict shape."""
    if args.synthetic_har:
        return make_synthetic_har(seed=args.seed, noise_scale=args.synthetic_noise)
    if args.uci_har:
        return load_uci_har(args.uci_har)
    # Custom: load .npy / .npz files
    if not (args.X_train and args.y_train and args.X_test and args.y_test):
        raise SystemExit(
            "ERROR: provide either --synthetic-har, --uci-har <path>, or all of "
            "--X-train --y-train --X-test --y-test."
        )
    out = {
        "X_raw_train": np.load(args.X_train),
        "X_raw_test": np.load(args.X_test),
        "y_train": np.load(args.y_train),
        "y_test": np.load(args.y_test),
        "X_traditional_train": None,
        "X_traditional_test": None,
        "class_names": None,
        "source": "custom",
    }
    if args.hybrid_features:
        # Expect .npz with arr_train and arr_test
        npz = np.load(args.hybrid_features)
        out["X_traditional_train"] = npz["train"]
        out["X_traditional_test"] = npz["test"]
    return out


def _maybe_classifier(name: str):
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000)
    if name == "svm":
        from sklearn.svm import SVC
        return SVC(C=10, gamma="scale")
    if name == "svm-rbf":
        from sklearn.svm import SVC
        return SVC(C=100, gamma=0.01)
    raise ValueError(f"Unknown classifier: {name}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("Data source")
    src.add_argument("--synthetic-har", action="store_true",
                     help="Use offline synthetic HAR benchmark.")
    src.add_argument("--synthetic-noise", type=float, default=0.4,
                     help="Laplace noise scale for synthetic HAR (default 0.4).")
    src.add_argument("--uci-har", type=str, default=None,
                     help="Path to extracted UCI HAR Dataset folder.")
    src.add_argument("--X-train", type=str, default=None)
    src.add_argument("--y-train", type=str, default=None)
    src.add_argument("--X-test", type=str, default=None)
    src.add_argument("--y-test", type=str, default=None)
    src.add_argument("--hybrid-features", type=str, default=None,
                     help="Path to .npz with 'train' and 'test' traditional features.")

    cfg = p.add_argument_group("DSGE configuration")
    cfg.add_argument("--basis", default="fractional",
                     choices=["polynomial", "fractional", "trigonometric",
                              "robust", "log", "patp"])
    cfg.add_argument("--n", type=int, default=3,
                     help="Number of basis functions (default 3).")
    cfg.add_argument("--alpha", type=float, default=None,
                     help="PATP alpha (only used when --basis=patp).")
    cfg.add_argument("--ridge", type=float, default=0.01,
                     help="Tikhonov regularisation (default 0.01).")
    cfg.add_argument("--no-standardize", action="store_true",
                     help="Skip StandardScaler on X.")
    cfg.add_argument("--classifier", default="logistic",
                     choices=["logistic", "svm", "svm-rbf"])
    cfg.add_argument("--seed", type=int, default=42)

    exp = p.add_argument_group("Experiments")
    exp.add_argument("--compare-bases", action="store_true",
                     help="Run all 4 bases (poly/frac/trig/robust) and print summary.")
    exp.add_argument("--patp-sweep", action="store_true",
                     help="Sweep alpha in [0,1] for PATP basis.")
    exp.add_argument("--patp-points", type=int, default=21,
                     help="Number of alpha values in PATP sweep (default 21).")
    exp.add_argument("--bootstrap", action="store_true",
                     help="Compare hybrid vs traditional-only with paired bootstrap.")
    exp.add_argument("--bootstrap-R", type=int, default=1000)
    exp.add_argument("--hybrid", action="store_true",
                     help="Use traditional features (concatenate with DSGE).")

    out = p.add_argument_group("Output")
    out.add_argument("--save-json", type=str, default=None,
                     help="Save numerical results to this JSON file.")

    args = p.parse_args(argv)

    print(f"=== dsge-toolkit CLI ===")
    data = _load_data(args)
    print(f"Source: {data.get('source', 'custom')}")
    print(f"Train: {data['X_raw_train'].shape}, Test: {data['X_raw_test'].shape}")
    print(f"Classes: {len(np.unique(data['y_train']))}")

    # Hybrid handling
    trad_tr = data["X_traditional_train"] if args.hybrid else None
    trad_te = data["X_traditional_test"] if args.hybrid else None
    if args.hybrid and trad_tr is None:
        print("WARNING: --hybrid requested but no traditional features available.")

    classifier = _maybe_classifier(args.classifier)
    results: dict = {}

    # Main pipeline
    print(f"\n--- DSGE pipeline ({args.basis}, n={args.n}) ---")
    res = run_dsge_pipeline(
        data["X_raw_train"], data["y_train"],
        data["X_raw_test"], data["y_test"],
        basis=args.basis, n=args.n, alpha=args.alpha, ridge=args.ridge,
        classifier=classifier,
        standardize=not args.no_standardize,
        traditional_features_train=trad_tr,
        traditional_features_test=trad_te,
        compare_bases=args.compare_bases,
    )
    print(f"Accuracy: {res['main'].accuracy:.4f}, Macro F1: {res['main'].macro_f1:.4f}")
    print(f"Feature dim: {res['main'].feature_dim}")
    print(f"Cond(F) per class: {res['main'].cond_numbers}")
    results["main"] = {
        "config": res["main"].config,
        "accuracy": res["main"].accuracy,
        "macro_f1": res["main"].macro_f1,
    }

    if args.compare_bases:
        print("\n--- Basis comparison ---")
        for row in res["summary_table"]:
            print(f"  {row['basis']:<14} acc={row['accuracy']:.4f} "
                  f"f1={row['macro_f1']:.4f} cond_max={row['max_cond_F']}")
        results["basis_comparison"] = res["summary_table"]

    # PATP sweep
    if args.patp_sweep:
        print(f"\n--- PATP α-sweep ({args.patp_points} points) ---")
        sweep = patp_alpha_sweep(
            data["X_raw_train"], data["y_train"],
            data["X_raw_test"], data["y_test"],
            n=args.n, ridge=args.ridge,
            alphas=np.linspace(0, 1, args.patp_points),
            classifier=_maybe_classifier(args.classifier),
            standardize=not args.no_standardize,
        )
        print(f"Best α: {sweep['best_alpha']:.3f}, "
              f"Macro F1: {sweep['best_macro_f1']:.4f}")
        check = patp_boundary_check(sweep["alphas"], sweep["macro_f1"])
        print(f"  {check['recommendation']}")
        results["patp_sweep"] = sweep
        results["patp_check"] = check

    # Bootstrap
    if args.bootstrap and trad_tr is not None:
        print(f"\n--- Bootstrap test (R={args.bootstrap_R}) ---")
        # Build baseline (trad-only) and hybrid predictions
        from sklearn.preprocessing import StandardScaler

        # Trad-only baseline
        sc = StandardScaler().fit(trad_tr)
        trad_tr_s = sc.transform(trad_tr)
        trad_te_s = sc.transform(trad_te)
        clf_b = _maybe_classifier(args.classifier).fit(trad_tr_s, data["y_train"])
        y_pred_b = clf_b.predict(trad_te_s)

        # Hybrid: rebuild features
        if not args.no_standardize:
            sc2 = StandardScaler().fit(data["X_raw_train"])
            X_tr_s = sc2.transform(data["X_raw_train"])
            X_te_s = sc2.transform(data["X_raw_test"])
        else:
            X_tr_s = data["X_raw_train"]
            X_te_s = data["X_raw_test"]
        ext = DSGEFeatureExtractor(
            basis=args.basis, n=args.n, alpha=args.alpha, ridge=args.ridge
        ).fit(X_tr_s, data["y_train"])
        feat_tr = np.hstack([ext.transform(X_tr_s), trad_tr_s])
        feat_te = np.hstack([ext.transform(X_te_s), trad_te_s])
        clf_h = _maybe_classifier(args.classifier).fit(feat_tr, data["y_train"])
        y_pred_h = clf_h.predict(feat_te)

        bs = bootstrap_compare(data["y_test"], y_pred_b, y_pred_h, R=args.bootstrap_R)
        print(f"Δ macro_f1 = {bs['delta']:+.4f}")
        print(f"p-value = {bs['p_value']:.4f}")
        print(f"95% CI = [{bs['ci_low']:+.4f}, {bs['ci_high']:+.4f}]")
        print(f"Significant? {bs['significant']}")
        results["bootstrap"] = bs

    # Verification report
    print()
    print(verification_report(
        accuracy_baseline=results.get("baseline_accuracy"),
        accuracy_hybrid=res["main"].accuracy if args.hybrid else None,
        bootstrap_result=results.get("bootstrap"),
        basis_comparison=results.get("basis_comparison"),
        patp_check=results.get("patp_check"),
        cond_report={"cond_per_class": res["main"].cond_numbers,
                     "warning": "OK" if max(res["main"].cond_numbers.values()) < 1e6
                     else "High conditioning"},
    ))

    if args.save_json:
        # Convert numpy types to plain Python for JSON
        def _convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, dict):
                return {str(k): _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(v) for v in obj]
            return obj

        with open(args.save_json, "w") as f:
            json.dump(_convert(results), f, indent=2)
        print(f"\nResults saved to {args.save_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
