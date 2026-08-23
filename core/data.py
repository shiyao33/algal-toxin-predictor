"""数据管理模块：演示数据生成、CSV 加载、数据预处理"""

import numpy as np
import pandas as pd

# 默认特征列与目标列（演示数据）
FEATURE_COLS = [
    "水温(℃)",
    "pH",
    "溶解氧(mg/L)",
    "总氮(mg/L)",
    "总磷(mg/L)",
    "叶绿素a(μg/L)",
    "浊度(NTU)",
]
TARGET_COL = "MC-LR(μg/L)"


class MinMaxScaler:
    """极简最小-最大归一化器（numpy 实现，兼容无 sklearn 环境）。

    仅提供 fit / transform / inverse_transform 三个接口，
    归一化参数由 fit 阶段确定（通常仅用训练集拟合，防止数据泄漏）。
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)
        span = self.data_max_ - self.data_min_
        span[span == 0] = 1.0
        self.scale_ = span
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.data_min_) / self.scale_

    def inverse_transform(self, X):
        return np.asarray(X, dtype=float) * self.scale_ + self.data_min_


def generate_demo_data(n_days: int = 1095, seed: int = 42) -> pd.DataFrame:
    """按季节规律 + 水华暴发事件 + 随机噪声构造水质时序演示数据。

    数据机理：
    - 水温、pH、溶解氧等按年周期（365 天）正弦规律波动；
    - 叶绿素 a 在春夏呈上升趋势，并叠加随机水华暴发事件；
    - 目标变量 MC-LR 由叶绿素 a 与温度共同驱动，符合
      "高温 + 富营养 → 藻类增殖 → 毒素释放"的生态学机理。
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")
    t = np.arange(n_days)
    season = 2.0 * np.pi * t / 365.0

    # 水温：10~30℃ 年周期波动
    temp = 20.0 + 8.0 * np.sin(season - 1.5) + rng.normal(0.0, 0.8, n_days)
    # pH：7.2~8.8，与水温弱相关
    ph = 7.9 + 0.35 * np.sin(season - 1.5) + rng.normal(0.0, 0.15, n_days)
    # 溶解氧：与水温负相关
    do = 9.5 - 0.12 * (temp - 20.0) + rng.normal(0.0, 0.4, n_days)
    # 总氮 / 总磷：富营养化水平，带季节波动
    tn = 1.6 + 0.5 * np.sin(season) + rng.normal(0.0, 0.15, n_days)
    tp = 0.18 + 0.08 * np.sin(season + 0.5) + rng.normal(0.0, 0.03, n_days)
    # 叶绿素 a：春夏上升，叠加随机水华暴发
    chla = 25.0 + 20.0 * np.sin(season - 1.0) + rng.normal(0.0, 4.0, n_days)
    # 浊度
    turb = 20.0 + 12.0 * np.sin(season - 1.5) + rng.normal(0.0, 4.0, n_days)

    # 随机水华暴发事件：3~5 段，叶绿素 a 与 MC-LR 同步抬升
    for _ in range(int(rng.integers(3, 6))):
        start = int(rng.integers(30, n_days - 60))
        length = int(rng.integers(15, 45))
        idx = np.arange(start, min(start + length, n_days))
        if len(idx) < 2:
            continue
        peak = rng.uniform(1.5, 3.0)
        envelope = np.sin(np.pi * np.arange(len(idx)) / (len(idx) - 1))
        chla[idx] += 28.0 * peak * envelope
        do[idx] -= 1.5 * peak * envelope

    chla = np.clip(chla, 2.0, 160.0)

    # MC-LR：由叶绿素 a 与温度因子驱动（信号主导，便于模型学习）
    temp_factor = np.clip(temp / 25.0, 0.8, 1.3)
    mc = 0.18 + 0.012 * chla * temp_factor + rng.normal(0.0, 0.05, n_days)
    mc = np.clip(mc, 0.03, 30.0)

    df = pd.DataFrame(
        {
            "日期": dates,
            "水温(℃)": np.round(temp, 2),
            "pH": np.round(ph, 2),
            "溶解氧(mg/L)": np.round(do, 2),
            "总氮(mg/L)": np.round(tn, 2),
            "总磷(mg/L)": np.round(tp, 2),
            "叶绿素a(μg/L)": np.round(chla, 2),
            "浊度(NTU)": np.round(turb, 2),
            "MC-LR(μg/L)": np.round(mc, 3),
        }
    )
    return df


def load_csv(file_bytes, encoding: str = "utf-8") -> pd.DataFrame:
    """解析用户上传的 CSV 数据文件。"""
    df = pd.read_csv(file_bytes, encoding=encoding)
    return df


def preprocess(df: pd.DataFrame, date_col: str, numeric_cols) -> pd.DataFrame:
    """数据预处理：日期解析、排序去重、缺失值插补、3σ 异常值剔除。"""
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).sort_values(date_col)
        df = df.drop_duplicates(subset=[date_col], keep="last")
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            # 缺失值线性插补（pandas 3.0 兼容写法）
            df[c] = (
                df[c].interpolate(method="linear")
                .bfill().ffill()
            )
            # 稳健离群值检测：中位数 ± 3×MAD（克服经典 3σ 对单点极端值不敏感的缺陷）
            median = df[c].median()
            mad = (df[c] - median).abs().median()
            if mad > 0:
                lo = median - 3 * 1.4826 * mad
                hi = median + 3 * 1.4826 * mad
                outlier_mask = (df[c] < lo) | (df[c] > hi)
                if outlier_mask.any():
                    df.loc[outlier_mask, c] = median
    return df.reset_index(drop=True)

