"""预测与预警模块：递归多步滚动预测与风险分级"""

import numpy as np
import torch

import core.models as models


def inverse_target_array(scaler, scaled_vals, target_idx: int = -1):
    """将归一化后的目标预测值数组反变换回原始量纲。"""
    span = scaler.data_max_[target_idx] - scaler.data_min_[target_idx]
    return np.asarray(scaled_vals) * span + scaler.data_min_[target_idx]


def warn_level(value: float):
    """参考 WHO 饮用水 MC-LR 限值（1 μg/L），结合水源地管理需求制定更严格的内部分级阈值进行风险分级。

    返回 (等级文本, 颜色代码)。
    """
    if value < 0.1:
        return "Ⅰ 级 · 正常", "#1D9E75"
    if value < 0.2:
        return "Ⅱ 级 · 关注", "#EF9F27"
    if value < 0.4:
        return "Ⅲ 级 · 警戒", "#E24B4A"
    return "Ⅳ 级 · 高风险", "#A32D2D"


def _inverse_target(scaler, scaled_value: float, target_idx: int) -> float:
    """将归一化后的目标值反变换回原始量纲。"""
    span = scaler.data_max_[target_idx] - scaler.data_min_[target_idx]
    return float(scaled_value * span + scaler.data_min_[target_idx])


def recursive_forecast(
    model,
    recent_window_raw: np.ndarray,
    scaler,
    n_steps: int,
    device: str = "cpu",
) -> np.ndarray:
    """以最近 window 天的原始尺度数据为起点，递归滚动预测未来 n_steps 天。

    假设：预测期内各外生特征保持在最近观测值水平（外生特征平稳假设），
    仅目标变量随预测滚动更新，逐日滑窗递推。
    """
    window, n_cols = recent_window_raw.shape
    target_idx = n_cols - 1
    cur_raw = recent_window_raw.copy()
    preds = []

    for _ in range(n_steps):
        cur_scaled = scaler.transform(cur_raw).astype(np.float32)
        x_t = torch.tensor(cur_scaled.reshape(1, window, n_cols), dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            p_scaled = model(x_t.to(device)).item()
        p_raw = _inverse_target(scaler, p_scaled, target_idx)
        preds.append(p_raw)

        # 滚动更新窗口：外生特征沿用最近值，目标列填入本次预测值
        next_row = cur_raw[-1].copy()
        next_row[target_idx] = p_raw
        cur_raw = np.vstack([cur_raw[1:], next_row])

    return np.asarray(preds, dtype=float)


def summarize_forecast(dates, values, threshold: float = 1.0) -> dict:
    """汇总预测期内的预警事件统计。"""
    levels = [warn_level(v) for v in values]
    n_days = len(values)
    n_alert = sum(1 for v in values if v >= threshold)
    n_warning = sum(1 for v in values if v >= 0.4)
    peak_idx = int(np.argmax(values))
    return {
        "预测天数": n_days,
        "峰值浓度 (μg/L)": round(float(np.max(values)), 3),
        "峰值日期": str(dates[peak_idx].date()),
        "峰值等级": levels[peak_idx][0],
        "超过阈值天数": n_alert,
        "高风险天数 (≥0.4μg/L)": n_warning,
    }
