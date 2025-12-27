from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit

from .cmapss import (
    CmapssPaths,
    add_labels,
    compute_rul_for_test,
    compute_rul_for_train,
    default_feature_columns,
    load_cmapss_split,
    load_rul_file,
    rolling_featurize,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train binary failure prediction model on NASA C-MAPSS")
    p.add_argument(
        "--data-root",
        type=str,
        default=str(Path("data/raw/cmapss/CMAPSSData")),
        help="Folder containing train_FD001.txt/test_FD001.txt/RUL_FD001.txt",
    )
    p.add_argument("--horizon", type=int, default=30, help="Predict failure within N cycles")
    p.add_argument("--window", type=int, default=30, help="Rolling window size (cycles)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-estimators", type=int, default=400)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--test-size", type=float, default=0.2, help="Holdout split by unit")
    p.add_argument(
        "--save-processed",
        action="store_true",
        help="Save engineered feature matrices to data/processed",
    )
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()

    data_root = Path(args.data_root)
    paths = CmapssPaths(root=data_root)

    if not paths.train_path.exists():
        raise FileNotFoundError(
            f"Missing {paths.train_path}. Run scripts/download_cmapss.ps1 first (it should create data/raw/cmapss/CMAPSSData)."
        )

    df_train_raw = load_cmapss_split(paths.train_path)
    rul_train = compute_rul_for_train(df_train_raw)
    df_train = add_labels(df_train_raw, rul_train, horizon_cycles=args.horizon)

    feature_cols = default_feature_columns()
    df_feat = rolling_featurize(df_train, feature_cols=feature_cols, window=args.window)

    feature_name_cols = [c for c in df_feat.columns if c.endswith(f"_w{args.window}")]

    # Save processed feature matrix
    processed_dir = Path("data") / "processed"
    if args.save_processed:
        ensure_dir(processed_dir)
        train_feat_path = processed_dir / f"fd001_train_features_h{args.horizon}_w{args.window}.csv.gz"
        df_feat.to_csv(train_feat_path, index=False, compression="gzip")

        meta = {
            "dataset": "C-MAPSS",
            "subset": "FD001",
            "split": "train",
            "horizon_cycles": int(args.horizon),
            "window": int(args.window),
            "rows": int(df_feat.shape[0]),
            "cols": int(df_feat.shape[1]),
            "positive_rate": float(df_feat["label"].mean()),
            "feature_columns": feature_name_cols,
        }
        meta_path = processed_dir / f"fd001_train_features_h{args.horizon}_w{args.window}_meta.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    X = df_feat[feature_name_cols].to_numpy(dtype=np.float32)
    y = df_feat["label"].to_numpy(dtype=int)
    groups = df_feat["unit"].to_numpy(dtype=int)

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
        max_depth=args.max_depth,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = float(roc_auc_score(y_test, y_proba))

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report["roc_auc"] = roc_auc
    report["horizon_cycles"] = int(args.horizon)
    report["window"] = int(args.window)
    report["n_estimators"] = int(args.n_estimators)
    report["max_depth"] = args.max_depth

    ensure_dir(Path("models"))
    ensure_dir(Path("reports"))

    model_path = Path("models") / f"rf_fd001_h{args.horizon}_w{args.window}.joblib"
    joblib.dump({"model": model, "feature_cols": feature_name_cols, "horizon": args.horizon, "window": args.window}, model_path)

    metrics_path = Path("reports") / f"metrics_fd001_h{args.horizon}_w{args.window}.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Confusion matrix
    plt.figure(figsize=(5, 4))
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues", colorbar=False)
    disp.ax_.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = Path("reports") / f"confusion_fd001_h{args.horizon}_w{args.window}.png"
    plt.savefig(cm_path, dpi=160)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = Path("reports") / f"roc_fd001_h{args.horizon}_w{args.window}.png"
    plt.savefig(roc_path, dpi=160)
    plt.close()

    # PR curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    pr_path = Path("reports") / f"pr_fd001_h{args.horizon}_w{args.window}.png"
    plt.savefig(pr_path, dpi=160)
    plt.close()

    # Quick print
    print("Saved model:", model_path)
    print("Saved metrics:", metrics_path)
    print("Saved figures:", cm_path, roc_path, pr_path)
    print("ROC AUC:", roc_auc)

    # Optional: verify against official test split with provided RUL
    # (Not used for training; useful to mention in report)
    if paths.test_path.exists() and paths.rul_path.exists():
        df_test_raw = load_cmapss_split(paths.test_path)
        rul_last = load_rul_file(paths.rul_path)
        rul_test = compute_rul_for_test(df_test_raw, rul_last=rul_last)
        df_test = add_labels(df_test_raw, rul_test, horizon_cycles=args.horizon)
        df_test_feat = rolling_featurize(df_test, feature_cols=feature_cols, window=args.window)

        if args.save_processed:
            ensure_dir(processed_dir)
            test_feat_path = processed_dir / f"fd001_official_test_features_h{args.horizon}_w{args.window}.csv.gz"
            df_test_feat.to_csv(test_feat_path, index=False, compression="gzip")
            meta_test = {
                "dataset": "C-MAPSS",
                "subset": "FD001",
                "split": "official_test",
                "horizon_cycles": int(args.horizon),
                "window": int(args.window),
                "rows": int(df_test_feat.shape[0]),
                "cols": int(df_test_feat.shape[1]),
                "positive_rate": float(df_test_feat["label"].mean()),
                "feature_columns": feature_name_cols,
            }
            meta_test_path = processed_dir / f"fd001_official_test_features_h{args.horizon}_w{args.window}_meta.json"
            meta_test_path.write_text(json.dumps(meta_test, ensure_ascii=False, indent=2), encoding="utf-8")

        X_official = df_test_feat[feature_name_cols].to_numpy(dtype=np.float32)
        y_official = df_test_feat["label"].to_numpy(dtype=int)
        y_official_proba = model.predict_proba(X_official)[:, 1]
        official_auc = float(roc_auc_score(y_official, y_official_proba))
        official_path = Path("reports") / f"official_test_auc_fd001_h{args.horizon}_w{args.window}.json"
        official_path.write_text(json.dumps({"roc_auc": official_auc}, indent=2), encoding="utf-8")
        print("Official test ROC AUC:", official_auc)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
