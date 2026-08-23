"""模型评估模块：指标计算与 Plotly 可视化"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 暗色大屏配色
C_CYAN = "#00d4ff"
C_ORANGE = "#ff8a4d"
C_GREEN = "#4ff0a1"
C_GRAY = "#7ec3e1"
C_YELLOW = "#ffc94d"

DARK_BG = "rgba(13,36,69,0.4)"
DARK_PAPER = "rgba(0,0,0,0)"
DARK_GRID = "rgba(0,212,255,0.15)"
DARK_TEXT = "#7ec3e1"

AXIS_KW = dict(
    gridcolor=DARK_GRID, zerolinecolor="rgba(0,212,255,0.25)",
    linecolor="rgba(0,212,255,0.3)", tickfont=dict(color=DARK_TEXT),
)
LAYOUT_KW = dict(
    paper_bgcolor=DARK_PAPER, plot_bgcolor=DARK_BG,
    font=dict(color=DARK_TEXT, family="Microsoft YaHei"),
    xaxis=AXIS_KW, yaxis=AXIS_KW,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font_color=DARK_TEXT),
    margin=dict(l=30, r=15, t=40, b=30),
)


def calc_metrics(y_true, y_pred) -> dict:
    """计算 RMSE / MAE / R² / MAPE 四项回归指标。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    mask = np.abs(y_true) > 1e-6
    mape = (
        float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
        if mask.any()
        else float("nan")
    )
    return {
        "RMSE (μg/L)": round(rmse, 4),
        "MAE (μg/L)": round(mae, 4),
        "R²": round(r2, 4),
        "MAPE (%)": round(mape, 2),
    }


def plot_predictions(dates, y_train, y_train_pred, y_test, y_test_pred, model_name: str):
    """训练集 + 测试集的预测值与真实值时序对比图。"""
    fig = go.Figure()
    dates = np.asarray(dates)
    fig.add_trace(go.Scatter(x=dates, y=y_train, name="训练集真实值",
                             mode="lines", line=dict(color=C_GRAY, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=dates, y=y_train_pred, name="训练集预测值",
                             mode="lines", line=dict(color=C_CYAN, width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=dates, y=y_test, name="测试集真实值",
                             mode="lines", line=dict(color=C_GREEN, width=2)))
    fig.add_trace(go.Scatter(x=dates, y=y_test_pred, name="测试集预测值",
                             mode="lines", line=dict(color=C_ORANGE, width=2.2)))
    fig.update_layout(
        title=f"{model_name} —— 训练/测试集预测对比",
        xaxis_title="日期", yaxis_title="MC-LR 浓度 (μg/L)",
        height=420, **LAYOUT_KW,
    )
    return fig


def plot_loss(history: dict):
    """训练损失下降曲线。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.arange(1, len(history["loss"]) + 1), y=history["loss"],
        mode="lines", line=dict(color=C_CYAN, width=2.5), name="训练损失",
        fill="tozeroy", fillcolor="rgba(0,212,255,0.15)",
    ))
    fig.update_layout(
        title="模型训练损失曲线（MSE）",
        xaxis_title="Epoch", yaxis_title="损失",
        height=320, **LAYOUT_KW,
    )
    return fig


def plot_residuals(y_true, y_pred):
    """残差分布图（测试集）。"""
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("残差时序", "残差直方图"))
    fig.add_trace(
        go.Scatter(x=np.arange(len(resid)), y=resid, mode="markers",
                   marker=dict(size=5, color=C_ORANGE, opacity=0.7), name="残差"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(x=resid, nbinsx=30, marker=dict(color=C_CYAN, opacity=0.85), name="分布"),
        row=1, col=2,
    )
    fig.update_layout(
        title="测试集残差分析", height=320, showlegend=False, **LAYOUT_KW,
    )
    fig.update_xaxes(**AXIS_KW); fig.update_yaxes(**AXIS_KW)
    return fig


def plot_forecast(hist_dates, hist_values, fc_dates, fc_values, threshold: float = 1.0):
    """历史实测 + 未来滚动预测曲线，叠加 WHO 预警阈值线。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_dates, y=hist_values, mode="lines",
                             line=dict(color=C_GREEN, width=1.6), name="历史实测浓度"))
    fig.add_trace(go.Scatter(x=fc_dates, y=fc_values, mode="lines+markers",
                             line=dict(color=C_ORANGE, width=2.5), marker=dict(size=6),
                             name="未来预测浓度"))
    fig.add_hline(y=threshold, line_dash="dash", line_color=C_ORANGE,
                  annotation_text=f"预警阈值 {threshold} μg/L",
                  annotation_position="top right", annotation_font_color=C_ORANGE)
    fig.update_layout(
        title="未来滚动预测与预警",
        xaxis_title="日期", yaxis_title="MC-LR 浓度 (μg/L)",
        height=420, **LAYOUT_KW,
    )
    return fig
