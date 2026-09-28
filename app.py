"""基于深度学习的藻毒素浓度预测系统 V1.0 —— GUI 主程序

运行方式：
    streamlit run app.py
浏览器访问：http://localhost:8501
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime

torch = None
try:
    import torch

    torch.set_num_threads(4)
except Exception:  # pragma: no cover - 仅在无 PyTorch 环境触发
    torch = None

from core.data import (
    FEATURE_COLS,
    TARGET_COL,
    MinMaxScaler,
    generate_demo_data,
    load_csv,
    preprocess,
)
from core.evaluate import (
    calc_metrics,
    plot_forecast,
    plot_loss,
    plot_predictions,
    plot_residuals,
)
from core.features import make_lag_features, make_sequences
from core.forecast import (
    inverse_target_array,
    recursive_forecast,
    summarize_forecast,
    warn_level,
)
from core.models import (
    LinearBaseline,
    PersistenceBaseline,
    MODEL_REGISTRY,
    predict_torch,
    train_torch_model,
)

st.set_page_config(page_title="藻毒素浓度预测系统", page_icon="💧", layout="wide")

# ---------------------------------------------------------------- 暗色大屏主题
st.markdown(
    """
<style>
    .stApp {
        background: radial-gradient(ellipse at top, #0f2b5c 0%, #0a1e3f 50%, #061327 100%);
        color: #e0f4ff;
        font-family: 'Microsoft YaHei', 'PingFang SC', sans-serif;
    }
    header[data-testid="stHeader"] { background: transparent; }

    /* 侧边栏 */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1e3f 0%, #061327 100%);
        border-right: 1px solid rgba(0, 212, 255, 0.25);
    }
    section[data-testid="stSidebar"] * { color: #e0f4ff !important; }
    section[data-testid="stSidebar"] button {
        background: linear-gradient(135deg, #00d4ff, #185FA5) !important;
        color: white !important; border: none !important;
        box-shadow: 0 0 10px rgba(0, 212, 255, 0.4);
    }

    /* 顶部信息条 */
    .topbar { display: flex; justify-content: space-between; align-items: center;
              background: linear-gradient(90deg, rgba(13,36,69,0.85), rgba(13,36,69,0.95));
              border: 1px solid rgba(0, 212, 255, 0.3);
              border-radius: 8px; padding: 8px 18px; margin-bottom: 6px; }
    .topbar .chip { display: inline-block; background: rgba(0,212,255,0.15);
                    color: #00d4ff; padding: 3px 12px; border-radius: 12px;
                    margin: 0 4px; border: 1px solid rgba(0,212,255,0.3);
                    font-size: 12px; letter-spacing: 1px; }
    .topbar .ok { background: rgba(79,240,161,0.15); color: #4ff0a1;
                  border-color: rgba(79,240,161,0.4); }

    /* 主标题大屏（带四角装饰） */
    .hero {
        background: linear-gradient(135deg, rgba(13,36,69,0.75) 0%,
                    rgba(13, 36, 69, 0.45) 100%);
        border: 1px solid rgba(0, 212, 255, 0.4);
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.15), inset 0 0 30px rgba(0, 212, 255, 0.05);
        border-radius: 12px;
        padding: 22px 24px;
        text-align: center;
        margin-bottom: 16px;
        position: relative;
    }
    .hero::before, .hero::after {
        content: ''; position: absolute; width: 22px; height: 22px;
        border: 2px solid #00d4ff;
    }
    .hero::before { top: -2px; left: -2px; border-right: none; border-bottom: none; }
    .hero::after  { bottom: -2px; right: -2px; border-left: none; border-top: none; }
    .hero h1 {
        font-size: 30px; font-weight: 700; margin: 0;
        background: linear-gradient(90deg, #00d4ff, #4ff0a1);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; color: transparent;
        letter-spacing: 3px;
    }
    .hero .sub { color: #7ec3e1; font-size: 12px; margin-top: 8px; letter-spacing: 2px;
                 font-family: 'Consolas', monospace; }
    .hero .status {
        display: inline-block; margin-top: 12px;
        background: rgba(79, 240, 161, 0.15);
        color: #4ff0a1; padding: 4px 16px;
        border-radius: 14px; border: 1px solid rgba(79, 240, 161, 0.4);
        font-size: 12px; letter-spacing: 2px;
    }
    .hero .status::before { content: '●'; margin-right: 8px; color: #4ff0a1;
                            animation: pulse 1.4s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }

    /* 面板标题（霓虹小标） */
    .panel-title {
        color: #00d4ff; font-size: 14px; font-weight: 600; letter-spacing: 1px;
        margin: 0 0 10px 0; display: flex; align-items: center;
    }
    .panel-title::before { content: '■'; margin-right: 6px; color: #00d4ff; font-size: 10px; }

    /* 指标卡 */
    [data-testid="stMetric"], div.stMetric {
        background: linear-gradient(135deg, rgba(13, 36, 69, 0.7) 0%,
                    rgba(13, 36, 69, 0.4) 100%) !important;
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        box-shadow: inset 0 0 20px rgba(0, 212, 255, 0.06);
        border-radius: 10px !important; padding: 16px !important;
        backdrop-filter: blur(6px);
        position: relative;
    }
    [data-testid="stMetric"]::before {
        content: ''; position: absolute;
        top: 0; left: 12px; right: 12px;
        height: 2px; background: linear-gradient(90deg, transparent, #00d4ff, transparent); }
    [data-testid="stMetric"] label, [data-testid="stMetricLabel"] {
        color: #00d4ff !important; font-weight: 600 !important; letter-spacing: 1px;
    }
    [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e0f4ff !important; font-size: 26px !important; font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"], [data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #4ff0a1 !important;
    }

    /* 选项卡 */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(13, 36, 69, 0.5);
        border: 1px solid rgba(0, 212, 255, 0.25);
        border-radius: 10px; padding: 6px; gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent; color: #7ec3e1 !important;
        border-radius: 6px; padding: 8px 18px; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.25),
                    rgba(24, 95, 165, 0.35)) !important;
        color: #00d4ff !important;
        box-shadow: 0 0 12px rgba(0, 212, 255, 0.3);
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }

    /* 标题 */
    h1, h2, h3, [data-testid="stSubheader"] h2, [data-testid="stSubheader"] h3 {
        color: #00d4ff !important; font-weight: 600 !important;
    }

    /* 表格 */
    .stDataFrame, [data-testid="stDataFrame"] {
        background: rgba(13, 36, 69, 0.5) !important;
        border: 1px solid rgba(0, 212, 255, 0.25) !important;
        border-radius: 8px;
    }

    /* 图表容器 */
    [data-testid="stPlot"], div.stPlot {
        background: rgba(13, 36, 69, 0.4) !important;
        border: 1px solid rgba(0, 212, 255, 0.2) !important;
        border-radius: 8px; padding: 6px;
    }

    /* 分割线 & 提示 */
    hr { border-color: rgba(0, 212, 255, 0.2) !important; }
    [data-testid="stCaption"] { color: #7ec3e1 !important; }
    .stAlert { background: rgba(13, 36, 69, 0.6) !important;
               border: 1px solid rgba(0, 212, 255, 0.4) !important;
               color: #e0f4ff !important; }
    .level-card { border-radius: 10px; padding: 12px 16px; color: #fff; margin-bottom: 8px;
                  border: 1px solid rgba(0, 212, 255, 0.5); }

    /* 按钮（主按钮与次按钮） */
    .stButton > button {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.2),
                    rgba(24, 95, 165, 0.3)) !important;
        color: #00d4ff !important; border: 1px solid rgba(0, 212, 255, 0.5) !important;
        border-radius: 8px !important; font-weight: 600 !important;
    }
    .stButton > button:hover { box-shadow: 0 0 12px rgba(0, 212, 255, 0.5); }

    /* Markdown 文本 */
    [data-testid="stMarkdownContainer"] p { color: #c8e3f5; }

    /* ===================== 移动端响应式适配（手机/平板） ===================== */
    @media (max-width: 820px) {
        /* 主内容区边距压缩，扩大可视面积 */
        .block-container, [data-testid="stMainBlockContainer"] {
            padding: 0.6rem 0.8rem 2rem !important;
        }
        /* 横向分栏一律纵向堆叠：图表、控件在手机上单列全宽显示 */
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 10px !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            width: 100% !important;
            flex: 1 1 auto !important;
            min-width: 100% !important;
        }
        /* 指标卡分栏改为 2×2 网格，紧凑省屏 */
        div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
            display: grid !important;
            grid-template-columns: 1fr 1fr !important;
            gap: 8px !important;
        }
        /* 主标题与顶部信息条压缩 */
        .hero { padding: 14px 12px !important; margin-bottom: 10px !important; }
        .hero h1 { font-size: 20px !important; letter-spacing: 1px !important; }
        .hero .sub { font-size: 10px !important; letter-spacing: 1px !important; }
        .hero .status {
            font-size: 11px !important; padding: 3px 12px !important;
            margin-top: 8px !important;
        }
        .topbar { flex-wrap: wrap; gap: 6px; padding: 6px 10px !important; }
        .topbar .chip {
            font-size: 10px !important; padding: 2px 8px !important; margin: 2px !important;
        }
        /* 选项卡紧凑化（5 个标签窄屏下横向滑动切换） */
        .stTabs [data-baseweb="tab"] { padding: 6px 10px !important; font-size: 13px !important; }
        .stTabs [data-baseweb="tab-list"] { gap: 2px !important; padding: 4px !important; }
        /* 指标卡缩小 */
        [data-testid="stMetric"] { padding: 10px !important; }
        [data-testid="stMetricValue"], [data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-size: 19px !important;
        }
        /* 面板标题缩小 */
        .panel-title { font-size: 12px !important; }
        /* 侧边栏抽屉宽度不超过屏幕 86% */
        section[data-testid="stSidebar"] { max-width: 86vw !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- 顶部信息条 + 大屏主标题
_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
_torch_v = torch.__version__ if torch is not None else "N/A"
st.markdown(
    f"""
<div class="topbar">
  <div>
    <span class="chip">系统时间 {_now}</span>
    <span class="chip ok">运行状态 · ONLINE</span>
    <span class="chip">数据源 · 水质时序</span>
  </div>
  <div>
    <span class="chip">SYS-ID · ATP-V1.0</span>
    <span class="chip">PyTorch {_torch_v}</span>
  </div>
</div>
<div class="hero">
  <h1>基于深度学习的藻毒素浓度预测系统</h1>
  <div class="sub">MULTI-VARIATE WATER-QUALITY TIME-SERIES &nbsp;·&nbsp;
     LSTM/GRU DEEP PREDICTION &nbsp;·&nbsp; WHO RISK WARNING</div>
  <div class="status">SYSTEM ONLINE · V1.0 · READY</div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- 数据准备
if "df" not in st.session_state:
    st.session_state["df"] = generate_demo_data()
if "meta" not in st.session_state:
    st.session_state["meta"] = {
        "source": "演示数据",
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
    }
if "trained" not in st.session_state:
    st.session_state["trained"] = None

with st.sidebar:
    st.header("数据与参数设置")
    data_source = st.radio("数据来源", ["演示数据", "上传 CSV 文件"])

    if data_source == "演示数据":
        n_days = st.slider("数据天数（日）", 365, 1460, 1095, step=30)
        seed = st.number_input("随机种子", 0, 9999, 42)
        if st.button("加载演示数据", width='stretch'):
            st.session_state["df"] = generate_demo_data(n_days=int(n_days), seed=int(seed))
            st.session_state["meta"] = {
                "source": f"演示数据（{n_days} 天）",
                "feature_cols": FEATURE_COLS,
                "target_col": TARGET_COL,
            }
            st.session_state["trained"] = None
            st.rerun()
        df = st.session_state["df"]
        meta = st.session_state["meta"]
    else:
        up = st.file_uploader("上传 CSV（需含日期列与水质指标列）", type=["csv"])
        if up is not None:
            try:
                raw = load_csv(up)
                cols = list(raw.columns)
                date_col = st.selectbox(
                    "日期列", cols,
                    index=cols.index("日期") if "日期" in cols else 0,
                )
                target_col = st.selectbox(
                    "预测目标列", cols,
                    index=cols.index(TARGET_COL) if TARGET_COL in cols
                    else len(cols) - 1,
                )
                feature_cols = st.multiselect(
                    "特征列",
                    [c for c in cols if c != date_col and c != target_col],
                    default=[c for c in cols if c != date_col and c != target_col][:6],
                )
                if st.button("加载数据", width='stretch') and feature_cols:
                    cleaned = preprocess(raw, date_col, feature_cols + [target_col])
                    st.session_state["df"] = cleaned
                    st.session_state["meta"] = {
                        "source": up.name,
                        "feature_cols": feature_cols,
                        "target_col": target_col,
                    }
                    st.session_state["trained"] = None
                    st.rerun()
            except Exception as exc:
                st.error(f"文件解析失败：{exc}")
        df = st.session_state.get("df")
        meta = st.session_state.get("meta")

    st.divider()
    st.caption(
        f"当前数据：**{meta['source']}** ｜ 行数 {len(st.session_state['df'])}"
        f" ｜ 特征 {len(meta['feature_cols'])} 个"
    )

feature_cols = meta["feature_cols"]
target_col = meta["target_col"]
df = st.session_state["df"]

tabs = st.tabs(["数据总览", "特征分析", "模型训练", "预测与预警", "报告输出"])

# ---------------------------------------------------------------- 1. 数据总览（大屏布局）
with tabs[0]:
    st.markdown(
        '<div class="panel-title">运行总览 · DASHBOARD OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    target_short = target_col.split("(")[0] if "(" in target_col else target_col
    date_start = df["日期"].min().strftime("%Y-%m")
    date_end = df["日期"].max().strftime("%Y-%m")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("样本数", f"{len(df)}", "天")
    c2.metric("特征变量", f"{len(feature_cols)}", "个")
    c3.metric("目标变量", target_short)
    c4.metric("数据时间范围", date_start, f"~ {date_end}")

    st.markdown(
        '<div class="panel-title" style="margin-top:14px;">数据预览 · DATA PREVIEW</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(df.head(200), width='stretch', height=260)

    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.markdown(
            '<div class="panel-title">目标变量时序图 · MC-LR TIME-SERIES</div>',
            unsafe_allow_html=True,
        )
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=df["日期"], y=df[target_col], mode="lines",
                                   line=dict(color="#00d4ff", width=1.4), name="实测浓度"))
        fig_t.add_trace(go.Scatter(
            x=df["日期"], y=df[target_col].rolling(30).mean(),
            mode="lines",
                                   line=dict(color="#ffc94d", width=2.2), name="30 天滚动均值"))
        fig_t.add_hline(y=1.0, line_dash="dash", line_color="#ff8a4d",
                        annotation_text="WHO 限值 1 μg/L", annotation_font_color="#ff8a4d")
        fig_t.update_layout(
            height=340,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,36,69,0.4)",
            font=dict(color="#7ec3e1"),
            xaxis=dict(gridcolor="rgba(0,212,255,0.15)", zerolinecolor="rgba(0,212,255,0.2)"),
            yaxis=dict(gridcolor="rgba(0,212,255,0.15)", zerolinecolor="rgba(0,212,255,0.2)"),
            legend=dict(font_color="#7ec3e1"),
            margin=dict(l=30, r=15, t=30, b=30), xaxis_title="日期", yaxis_title="浓度 (μg/L)",
        )
        st.plotly_chart(fig_t, width='stretch')
    with col_r:
        st.markdown(
            '<div class="panel-title">变量相关性热力图 · CORRELATION</div>',
            unsafe_allow_html=True,
        )
        corr = df[feature_cols + [target_col]].corr(numeric_only=True)
        fig_h = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="Cividis", aspect="auto"
        )
        fig_h.update_layout(
            height=340,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,36,69,0.4)",
            font=dict(color="#7ec3e1"), margin=dict(l=30, r=15, t=30, b=30),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_h, width='stretch')

# ---------------------------------------------------------------- 2. 特征分析
with tabs[1]:
    st.markdown(
        '<div class="panel-title">特征与目标相关性 · FEATURE CORRELATION</div>',
        unsafe_allow_html=True,
    )
    corr_s = (
        df[feature_cols + [target_col]].corr(numeric_only=True)
        [target_col].drop(target_col).sort_values()
    )
    fig_b = go.Figure(go.Bar(x=corr_s.values, y=corr_s.index, orientation="h",
                             marker=dict(
                                 color=np.where(corr_s.values >= 0, "#00d4ff", "#ff8a4d"),
                                         line=dict(color="rgba(0,0,0,0)", width=0))))
    fig_b.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(13,36,69,0.4)",
                        font=dict(color="#7ec3e1"),
                        xaxis=dict(
                            gridcolor="rgba(0,212,255,0.15)",
                            zerolinecolor="rgba(0,212,255,0.25)",
                                   tickfont=dict(color="#7ec3e1")),
                        yaxis=dict(tickfont=dict(color="#7ec3e1")),
                        margin=dict(l=30, r=15, t=30, b=30),
                        xaxis_title=f"与 {target_col} 的相关系数")
    st.plotly_chart(fig_b, width='stretch')

    sel_feats = st.multiselect("查看特征时序图", feature_cols, default=feature_cols[:3])
    if sel_feats:
        fig_f = go.Figure()
        neon = [
            "#00d4ff", "#ffc94d", "#4ff0a1", "#ff8a4d",
            "#7ec3e1", "#a78bfa", "#fb7185", "#facc15", "#34d399",
        ]
        for i, c in enumerate(sel_feats):
            fig_f.add_trace(go.Scatter(x=df["日期"], y=df[c], mode="lines", name=c,
                                       line=dict(width=1.6, color=neon[i % len(neon)])))
        fig_f.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(13,36,69,0.4)",
                            font=dict(color="#7ec3e1"),
                            xaxis=dict(
                                gridcolor="rgba(0,212,255,0.15)",
                                tickfont=dict(color="#7ec3e1"),
                            ),
                            yaxis=dict(
                                gridcolor="rgba(0,212,255,0.15)",
                                tickfont=dict(color="#7ec3e1"),
                            ),
                            legend=dict(font_color="#7ec3e1"),
                            margin=dict(l=30, r=15, t=30, b=30), xaxis_title="日期")
        st.plotly_chart(fig_f, width='stretch')

# ---------------------------------------------------------------- 3. 模型训练
with tabs[2]:
    st.markdown('<div class="panel-title">模型训练配置 · MODEL CONFIG</div>', unsafe_allow_html=True)
    cc = st.columns(4)
    window = cc[0].slider("滑动窗口（天）", 7, 30, 14, key="win")
    test_ratio = cc[1].slider("测试集比例", 0.1, 0.4, 0.2, 0.05, key="tr")
    model_choice = cc[2].selectbox(
        "预测模型",
        ["LSTM", "GRU", "MLP 神经网络", "线性回归（基线）", "历史均值（基线）"],
        key="mc",
    )
    is_dl = model_choice in ("LSTM", "GRU", "MLP 神经网络")
    if is_dl:
        epochs = cc[3].slider("训练轮数 Epochs", 20, 200, 80, 10, key="ep")
        cc2 = st.columns(4)
        lr = cc2[0].selectbox("学习率", [1e-3, 5e-4, 1e-4], index=0, key="lr")
        hidden = cc2[1].slider("隐藏层单元数", 32, 128, 64, 16, key="hd")
        batch = cc2[2].selectbox("批大小", [32, 64, 128], index=1, key="bs")

    if st.button("开始训练", type="primary", width='stretch'):
        with st.spinner("模型训练中，请稍候……"):
            try:
                feat = feature_cols + [target_col]
                values = df[feat].to_numpy(dtype=float)

                # 归一化：仅用训练段数据拟合（防数据泄漏），目标列一并归一化
                n_samples = len(values) - window
                train_samples = int(n_samples * (1 - test_ratio))
                scaler = MinMaxScaler().fit(values[: train_samples + window])
                V = scaler.transform(values)
                X_seq, y_seq = make_sequences(V, window)
                X_train = X_seq[:train_samples].astype(np.float32)
                X_test = X_seq[train_samples:].astype(np.float32)
                y_train = y_seq[:train_samples]
                y_test = y_seq[train_samples:]
                dates_plot = df["日期"].iloc[window:].reset_index(drop=True)
                dates_train = dates_plot.iloc[:train_samples]
                dates_test = dates_plot.iloc[train_samples:]

                result = {"name": model_choice, "config": {
                    "窗口": window, "测试比例": test_ratio, "训练样本": train_samples,
                    "测试样本": n_samples - train_samples}}

                if is_dl:
                    if torch is None:
                        st.error("当前环境缺少 PyTorch，无法训练深度学习模型。")
                        st.stop()
                    model_cls = MODEL_REGISTRY[model_choice]
                    model = model_cls(len(feat), hidden=64, win=window)
                    model, history = train_torch_model(model, X_train, y_train,
                                                       epochs=int(epochs), lr=float(lr),
                                                       batch_size=int(batch))
                    yp_train = inverse_target_array(scaler, predict_torch(model, X_train), -1)
                    yp_test = inverse_target_array(scaler, predict_torch(model, X_test), -1)
                    result["model"] = model
                    result["fig_loss"] = plot_loss(history)
                else:
                    feat_df = make_lag_features(df, feature_cols, target_col, window)
                    X_f = feat_df.drop(
                        columns=[c for c in feat_df.columns if c in ("日期", target_col)]
                    ).to_numpy(dtype=float)
                    y_f = feat_df[target_col].to_numpy(dtype=float)
                    n_f = len(X_f)
                    split_f = int(n_f * (1 - test_ratio))
                    X_tr, X_te = X_f[:split_f], X_f[split_f:]
                    y_tr, y_te = y_f[:split_f], y_f[split_f:]
                    if model_choice == "线性回归（基线）":
                        bl = LinearBaseline().fit(X_tr, y_tr)
                        yp_train, yp_test = bl.predict(X_tr), bl.predict(X_te)
                    else:
                        bl = PersistenceBaseline(window)
                        yp_train, yp_test = bl.predict(X_tr), bl.predict(X_te)
                    result["model"] = bl
                    result["fig_loss"] = None
                    dates_train = dates_plot.iloc[:split_f]
                    dates_test = dates_plot.iloc[split_f:]
                    y_train, y_test = y_tr, y_te
                    # 训练集预测仅取最近 200 个点，避免曲线过密
                    y_train, yp_train = y_train[-200:], yp_train[-200:]
                    dates_train = dates_train.iloc[-200:]

                if is_dl:
                    y_train_raw = inverse_target_array(scaler, np.asarray(y_train), -1)
                    y_test_raw = inverse_target_array(scaler, np.asarray(y_test), -1)
                else:
                    y_train_raw = np.asarray(y_train)
                    y_test_raw = np.asarray(y_test)
                result["metrics_train"] = calc_metrics(y_train_raw, yp_train)
                result["metrics_test"] = calc_metrics(y_test_raw, yp_test)
                result["fig_pred"] = plot_predictions(pd.concat([dates_train, dates_test]),
                                                      np.concatenate(
                                                          [y_train_raw, y_test_raw]
                                                      ),
                                                      np.concatenate([yp_train, yp_test]),
                                                      y_test_raw,
                                                      np.array(yp_test),
                                                      model_choice,
                                                  )
                result["fig_resid"] = plot_residuals(y_test_raw, yp_test)
                result["scaler"] = scaler
                result["window"] = window
                st.session_state["trained"] = result
                st.rerun()
            except Exception as exc:
                st.error(f"训练失败：{exc}")

    trained = st.session_state["trained"]
    if trained is not None:
        st.divider()
        st.markdown(
            f'<div class="panel-title">训练结果 · RESULTS —— {trained["name"]}</div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("测试 RMSE", f"{trained['metrics_test']['RMSE (μg/L)']}", "μg/L")
        m2.metric("测试 MAE", f"{trained['metrics_test']['MAE (μg/L)']}", "μg/L")
        m3.metric("测试 R²", f"{trained['metrics_test']['R²']}")
        m4.metric("测试 MAPE", f"{trained['metrics_test']['MAPE (%)']}", "%")
        if trained.get("fig_loss"):
            cl, cr = st.columns([2, 3])
            with cl:
                st.plotly_chart(trained["fig_loss"], width='stretch')
            with cr:
                st.plotly_chart(trained["fig_pred"], width='stretch')
        else:
            st.plotly_chart(trained["fig_pred"], width='stretch')
        st.plotly_chart(trained["fig_resid"], width='stretch')

# ---------------------------------------------------------------- 4. 预测与预警
with tabs[3]:
    trained = st.session_state["trained"]
    if trained is None:
        st.info("请先在「模型训练」页完成模型训练，再进行滚动预测。")
    elif "model" not in trained or not isinstance(
        trained["model"], torch.nn.Module if torch else ()
    ):
        st.info("滚动多步预测支持深度学习模型（LSTM / GRU / MLP），请选择其一重新训练。")
    else:
        fc_days = st.slider("预测未来天数", 1, 30, 14, key="fc")
        threshold = st.slider("预警阈值（μg/L）", 0.5, 5.0, 1.0, 0.1, key="thr")
        if st.button("执行滚动预测", type="primary", width='stretch'):
            with st.spinner("递归滚动预测中……"):
                model = trained["model"]
                scaler = trained["scaler"]
                win = trained["window"]
                feat = feature_cols + [target_col]
                values = df[feat].to_numpy(dtype=float)
                last_raw = values[-win:]
                preds = recursive_forecast(model, last_raw, scaler, int(fc_days))
                fc_dates = pd.date_range(
                    start=df["日期"].iloc[-1] + pd.Timedelta(days=1),
                    periods=int(fc_days), freq="D",
                )
                st.session_state["forecast"] = {
                    "preds": preds, "fc_dates": fc_dates, "threshold": threshold,
                    "fig": plot_forecast(
                        df["日期"].iloc[-120:],
                        df[target_col].iloc[-120:],
                        fc_dates, preds, threshold,
                    ),
                    "summary": summarize_forecast(fc_dates, preds, threshold),
                }

        fc = st.session_state.get("forecast")
        if fc:
            st.plotly_chart(fc["fig"], width='stretch')
            s = fc["summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("预测峰值浓度", f"{s['峰值浓度 (μg/L)']} μg/L")
            c2.metric("峰值日期", s["峰值日期"])
            c3.metric("超过阈值天数", f"{s['超过阈值天数']} 天")
            c4.metric("高风险天数", f"{s['高风险天数 (≥0.4μg/L)']} 天")
            st.markdown(
                '<div class="panel-title">逐日预测与预警等级 · DAILY FORECAST</div>',
                unsafe_allow_html=True,
            )
            rows = []
            for d, v in zip(fc["fc_dates"], fc["preds"]):
                lv, color = warn_level(v)
                rows.append(
                    {"日期": str(d.date()), "预测浓度 (μg/L)": round(float(v), 3), "预警等级": lv}
                )
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            peak_lv, peak_color = warn_level(s["峰值浓度 (μg/L)"])
            st.markdown(
                f'<div class="level-card" style="background:{peak_color};">'
                f'预测期内最高风险等级：<b>{peak_lv}</b>　峰值 {s["峰值浓度 (μg/L)"]} μg/L'
                f"（{s['峰值日期']}）</div>",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------- 5. 报告输出
with tabs[4]:
    trained = st.session_state["trained"]
    if trained is None:
        st.info("完成模型训练后，可在此生成评估报告。")
    else:
        lines = ["# 藻毒素浓度预测系统 —— 评估报告", ""]
        lines.append(f"- 数据来源：{meta['source']}")
        lines.append(f"- 目标变量：{target_col}　特征变量：{', '.join(feature_cols)}")
        lines.append(f"- 模型：{trained['name']}　配置：{trained['config']}")
        lines.append("")
        lines.append("## 测试集评估指标")
        lines.append(f"- RMSE：{trained['metrics_test']['RMSE (μg/L)']} μg/L")
        lines.append(f"- MAE：{trained['metrics_test']['MAE (μg/L)']} μg/L")
        lines.append(f"- R²：{trained['metrics_test']['R²']}")
        lines.append(f"- MAPE：{trained['metrics_test']['MAPE (%)']} %")
        fc = st.session_state.get("forecast")
        if fc:
            s = fc["summary"]
            lines.append("")
            lines.append("## 未来预测与预警")
            lines.append(f"- 预测峰值：{s['峰值浓度 (μg/L)']} μg/L（{s['峰值日期']}）")
            lines.append(f"- 超过阈值（{fc['threshold']} μg/L）天数：{s['超过阈值天数']}")
            lines.append(f"- 高风险天数：{s['高风险天数 (≥0.4μg/L)']}")
        report = "\n".join(lines)
        st.markdown(report)
        st.download_button(
            "下载评估报告（Markdown）",
            report, file_name="评估报告.md", mime="text/markdown",
        )
