"""超参数自动调优模块：网格搜索"""

import itertools
import numpy as np

from core.models import MODEL_REGISTRY, train_torch_model, predict_torch
from core.evaluate import calc_metrics


def grid_search(
    model_name: str,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_epochs: int = 80,
    default_lr: float = 1e-3,
    default_hidden: int = 64,
    seed: int = 42,
    verbose: bool = True,
):
    """对超参数网格进行穷举搜索，返回最佳参数组合。

    参数    ----
    model_name : MODEL_REGISTRY 中的模型名，如 'LSTM'
    param_grid   : dict, 形如 {"lr": [1e-3, 5e-4], "hidden": [32, 64], "epochs": [40, 80]}
    X_train, y_train, X_val, y_val : 已归一化的训练 /验证数据
    max_epochs   : 未在 param_grid 时的默认训练轮数
    default_lr   : 未在 param_grid 时的默认学习率
    default_hidden: 未在 param_grid 时的默认隐藏单元数

    返回
    ----
    best_params  : dict, 最佳超参数组合
    best_metrics : dict, 验证集评估指标（RMSE/MAE/R²/MAPE）
    """
    default_params = {
        "lr": default_lr,
        "hidden": default_hidden,
        "epochs": max_epochs,
    }
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values)) if keys else [()]

    best_rmse = float("inf")
    best_params = None
    best_metrics = None
    n_features = X_train.shape[2]

    for combo in combos:
        params = dict(default_params)
        for k, v in zip(keys, combo):
            params[k] = v
        window = X_train.shape[1]
        model = MODEL_REGISTRY[model_name](n_features, hidden=params["hidden"], win=window)
        model, _ = train_torch_model(
            model, X_train, y_train,
            epochs=int(params["epochs"]),
            lr=float(params["lr"]),
            seed=seed,
        )
        y_pred = predict_torch(model, X_val)
        metrics = calc_metrics(y_val, y_pred)
        rmse = metrics["RMSE (μg/L)"]

        if verbose:
            param_str = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"  [{param_str}] -> RMSE={rmse:.4f}, R²={metrics['R²']:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params.copy()
            best_metrics = metrics

    return best_params, best_metrics
