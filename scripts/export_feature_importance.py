from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export RandomForest feature importances")
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--top", type=int, default=20, help="Top-N features to show in plot")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    repo = Path(__file__).resolve().parents[1]
    models_dir = repo / "models"
    reports_dir = repo / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"rf_fd001_h{args.horizon}_w{args.window}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}. Run training first.")

    payload = joblib.load(model_path)
    model = payload["model"]
    feature_cols = payload["feature_cols"]

    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError("Model does not expose feature_importances_.")

    df = pd.DataFrame({"feature": feature_cols, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)

    csv_path = reports_dir / f"feature_importance_fd001_h{args.horizon}_w{args.window}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    top_n = max(1, min(int(args.top), len(df)))
    df_top = df.head(top_n).iloc[::-1]  # reverse for horizontal bar

    plt.figure(figsize=(8.5, max(4.0, 0.25 * top_n + 1.5)))
    plt.barh(df_top["feature"], df_top["importance"])
    plt.xlabel("Feature importance (Gini importance)")
    plt.title(f"Top-{top_n} Feature Importances (FD001, N={args.horizon}, W={args.window})")
    plt.tight_layout()

    fig_path = reports_dir / f"feature_importance_fd001_h{args.horizon}_w{args.window}.png"
    plt.savefig(fig_path, dpi=180)
    plt.close()

    print("Saved:", csv_path)
    print("Saved:", fig_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
