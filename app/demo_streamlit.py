from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Streamlit 会把脚本目录（app/）放在 sys.path[0]，可能导致无法 import src。
# 这里显式把仓库根目录加入 sys.path，保证 `streamlit run app/demo_streamlit.py` 可用。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cmapss import (
    CMAPSS_COLUMN_NAMES,
    CmapssPaths,
    add_labels,
    compute_rul_for_test,
    compute_rul_for_train,
    default_feature_columns,
    load_cmapss_split,
    load_rul_file,
    rolling_featurize,
)


def load_model(model_path: Path):
    payload = joblib.load(model_path)
    return payload["model"], payload["feature_cols"], payload["horizon"], payload["window"]


def main() -> None:
    st.title("NASA C-MAPSS 故障预测 Demo")
    st.caption("预测：是否会在未来 N 个 cycle 内故障（label=1）")

    model_path = Path("models/rf_fd001_h30_w30.joblib")
    if not model_path.exists():
        st.error("未找到模型文件 models/rf_fd001_h30_w30.joblib，请先运行训练脚本生成模型。")
        st.stop()

    model, feature_cols, horizon, window = load_model(model_path)
    st.write(f"已加载模型：horizon={horizon}, window={window}")

    mode = st.radio("数据来源", ["使用已下载的 FD001 test 集", "上传 FD001 txt"], horizontal=True)

    if mode == "使用已下载的 FD001 test 集":
        data_root = Path("data/raw/cmapss/CMAPSSData")
        paths = CmapssPaths(root=data_root)
        if not (paths.test_path.exists() and paths.rul_path.exists()):
            st.error("未找到 data/raw/cmapss/CMAPSSData/test_FD001.txt 或 RUL_FD001.txt，请先下载数据。")
            st.stop()

        df_raw = load_cmapss_split(paths.test_path)
        rul_last = load_rul_file(paths.rul_path)
        rul = compute_rul_for_test(df_raw, rul_last=rul_last)
        df = add_labels(df_raw, rul, horizon_cycles=horizon)

    else:
        up = st.file_uploader("上传 FD001 的 txt（空格分隔）", type=["txt"])
        if up is None:
            st.stop()
        df_raw = pd.read_csv(up, sep=r"\s+", header=None)
        df_raw = df_raw.iloc[:, : len(CMAPSS_COLUMN_NAMES)].copy()
        df_raw.columns = CMAPSS_COLUMN_NAMES
        df_raw["unit"] = df_raw["unit"].astype(int)
        df_raw["cycle"] = df_raw["cycle"].astype(int)

        # 上传模式没有官方 RUL 文件：用“训练式 RUL（每台到末尾）”做一个近似标签，仅用于可视化
        rul = compute_rul_for_train(df_raw)
        df = add_labels(df_raw, rul, horizon_cycles=horizon)
        st.warning("上传模式下 label 基于文件末尾近似计算，仅用于演示。")

    feature_cols_base = default_feature_columns()
    df_feat = rolling_featurize(df, feature_cols=feature_cols_base, window=window)

    X = df_feat[feature_cols].to_numpy(dtype=np.float32)
    proba = model.predict_proba(X)[:, 1]

    df_out = df_feat[["unit", "cycle", "rul", "label"]].copy()
    df_out["failure_proba"] = proba

    units = sorted(df_out["unit"].unique().tolist())
    unit_sel = st.selectbox("选择发动机 unit", units, index=0)
    view = df_out[df_out["unit"] == unit_sel].sort_values("cycle")

    st.subheader("故障概率曲线")
    st.line_chart(view.set_index("cycle")["failure_proba"])

    st.subheader("数据预览")
    st.dataframe(view.tail(50), width="stretch")


if __name__ == "__main__":
    main()
