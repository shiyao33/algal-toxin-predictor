
import pandas as pd
import numpy as np
import pytest
import torch

from core.data import MinMaxScaler
from core.features import make_sequences
from core.forecast import warn_level
from core.models import LSTMModel, TCNModel, MLPModel


def test_minmax_round_trip():
    """归一化后反归一化应能还原原始数据"""
    x = np.array([[1.0, 0.5], [2.0, 0.8], [3.0, 0.2], [4.0, 0.9]])
    sc = MinMaxScaler().fit(x)
    xr = sc.inverse_transform(sc.transform(x))
    assert np.allclose(x, xr, atol=1e-9)


def test_make_sequences_shape():
    """窗口切片形状正确"""
    values = np.random.rand(100, 8)
    X, y = make_sequences(values, window=14)
    assert X.shape == (86, 14, 8)
    assert y.shape == (86,)


def test_warn_level_boundaries():
    """预警四级边界值准确"""
    assert warn_level(0.99)[0] == "Ⅰ 级 · 正常"
    assert warn_level(1.0)[0] == "Ⅱ 级 · 关注"
    assert warn_level(9.99)[0] == "Ⅱ 级 · 关注"
    assert warn_level(10.0)[0] == "Ⅲ 级 · 警戒"
    assert warn_level(99.99)[0] == "Ⅲ 级 · 警戒"
    assert warn_level(100.0)[0] == "Ⅳ 级 · 高风险"


def test_lstm_forward_shape():
    """LSTM 前向输出 (batch, 1)"""
    m = LSTMModel(n_features=8)
    out = m(torch.randn(4, 14, 8))
    assert out.shape == (4, 1)


def test_tcn_forward_shape():
    """TCN 前向输出 (batch, 1)，覆盖你刚实现的模型"""
    m = TCNModel(n_features=8, window=14)
    out = m(torch.randn(4, 14, 8))
    assert out.shape == (4, 1)


def test_mlp_forward_shape():
    """MLP 前向输出 (batch, 1)"""
    m = MLPModel(n_features=8, window=14)
    out = m(torch.randn(4, 14, 8))
    assert out.shape == (4, 1)


def test_outlier_removal():
    """3σ 异常值剔除后均值应回到正常范围"""
    from core.data import preprocess
    # 构造有1 个明显离群值的数据
    df = pd.DataFrame({
        "日期": pd.date_range("2024-01-01", periods=10),
        "x": [1.0, 1.1, 1.2, 1.0, 999.0, 1.1, 1.2, 1.0, 1.1, 1.2],  # 999 是离群
    })
    cleaned = preprocess(df, "日期", ["x"])
    assert cleaned["x"].max() < 10.0  # 999 应被替换
    assert abs(cleaned["x"].mean() - 1.1) < 0.2  # 均值应回到 ~1.1

def test_grid_search_returns_best_params():
    """网格搜索应返回最佳参数组合"""
    from core.tuning import grid_search
    np.random.seed(42)
    X_tr = np.random.randn(50, 14, 8).astype(np.float32)
    y_tr = np.random.randn(50).astype(np.float32)
    X_va = np.random.randn(20, 14, 8).astype(np.float32)
    y_va = np.random.randn(20).astype(np.float32)
    param_grid = {"lr": [1e-2, 1e-3], "hidden": [16, 32]}
    best_params, best_metrics = grid_search(
        "MLP 神经网络", param_grid, X_tr, y_tr, X_va, y_va, max_epochs=20, verbose=False,
    )
    assert best_params is not None
    assert "lr" in best_params and "hidden" in best_params
    assert "RMSE (μg/L)" in best_metrics

