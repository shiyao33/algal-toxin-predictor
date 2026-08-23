"""特征工程模块：滞后特征、滚动统计特征与时序窗口切片"""

import numpy as np
import pandas as pd


def make_lag_features(
    df: pd.DataFrame, feature_cols, target_col: str, window: int
) -> pd.DataFrame:
    """构造滞后 1~window 阶特征 + 目标变量滚动统计特征。

    返回的特征矩阵中，前 window 列为目标变量的滞后特征（供基线模型使用），
    后续列为各输入特征的滞后特征与目标滚动统计。
    """
    out = df.copy()
    # 目标变量滞后特征（线性基线 / 历史均值基线直接取前 window 列）
    target_lag_cols = []
    for lag in range(1, window + 1):
        col = f"{target_col}_lag{lag}"
        out[col] = out[target_col].shift(lag)
        target_lag_cols.append(col)
    for c in feature_cols:
        for lag in range(1, window + 1):
            out[f"{c}_lag{lag}"] = out[c].shift(lag)
    # 目标变量滚动统计特征：shift(1) 仅使用历史值，防止数据泄漏
    out[f"{target_col}_roll_mean"] = out[target_col].rolling(window).mean().shift(1)
    out[f"{target_col}_roll_std"] = out[target_col].rolling(window).std().shift(1)
    # 目标滞后列重排至最前，保证特征矩阵前 window 列为目标滞后特征
    ordered = target_lag_cols + [c for c in out.columns if c not in target_lag_cols]
    return out[ordered].dropna().reset_index(drop=True)


def make_sequences(values: np.ndarray, window: int):
    """将 (n, F+1) 的时序矩阵（最后一列为目标变量）切分为监督学习样本。

    返回 X: (n-window, window, F+1), y: (n-window,)。
    """
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i - window : i])
        y.append(values[i, -1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)
