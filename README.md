# 基于深度学习的藻毒素浓度预测系统 V1.1（在线版）

利用水温、pH、溶解氧、氮磷营养盐、叶绿素 a、浊度等常规水质指标时序数据，
基于 **PyTorch 深度学习模型（LSTM / GRU / MLP）** 对藻毒素（MC-LR）浓度进行
多步预测与风险预警，为饮用水安全保障提供决策支持。

**V1.1 更新**：新增移动端响应式适配与云端部署支持——手机、平板、电脑浏览器
访问同一网址即可使用，界面自动适配屏幕尺寸；手机端可将系统"添加到主屏幕"
像 App 一样使用。

## 快速开始（本地运行）

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

## 在线访问（云端部署后）

本系统支持部署到 **Streamlit Community Cloud**（免费），部署后获得
`https://xxx.streamlit.app` 在线地址：

- 手机端：浏览器打开网址 → 点击"开始使用"即可，无需安装任何 App；
- 添加到主屏幕：
  - iPhone（Safari）：分享 → 添加到主屏幕
  - Android（Chrome）：菜单 → 添加到主屏幕 / 安装应用
- 电脑端：浏览器直接访问，大屏模式自动展开多列布局。

详细部署步骤见 `docs/在线部署指南.md`。

## 功能模块

| 模块 | 说明 |
|---|---|
| 数据管理 | 内置演示数据生成（季节规律 + 水华事件模拟）或上传 CSV |
| 数据预处理 | 缺失值插补、时间序列划分、防泄漏归一化 |
| 特征工程 | 滞后特征 / 滚动统计特征 / 时序窗口切片 |
| 模型训练 | LSTM、GRU、MLP（PyTorch）+ 线性回归 / 历史均值基线 |
| 模型评估 | RMSE、MAE、R²、MAPE + 预测对比、损失曲线、残差分析 |
| 预测与预警 | 递归多步滚动预测 + WHO 基准四级风险预警 |

## 目录结构

```
algal-toxin-predictor/
├── app.py                # Streamlit GUI 主程序（含移动端响应式样式）
├── requirements.txt
├── .streamlit/
│   └── config.toml       # 服务端与主题配置（云端部署用）
├── docs/
│   ├── 系统设计说明书.md  # 功能架构设计（软著设计说明书素材）
│   ├── 在线部署指南.md    # 云端部署操作步骤
│   └── 手机使用说明.md    # 面向导师 / 学生 / 非专业人员的使用指引
├── core/
│   ├── data.py           # 数据生成 / 加载 / 预处理
│   ├── features.py       # 特征工程
│   ├── models.py         # PyTorch 模型与基线
│   ├── evaluate.py       # 指标与可视化
│   ├── forecast.py       # 滚动预测与风险预警
│   └── tuning.py         # 超参数搜索
└── tools/
    ├── make_manual_pdf.py  # 用户手册 PDF 生成
    ├── make_source_pdf.py  # 源程序文档 PDF 生成
    └── make_qrcode.py      # 访问二维码生成（部署后用）
```

## 环境说明

- 深度学习模型基于 PyTorch（CPU 即可运行，支持 GPU 加速）；
- 归一化参数仅由训练集拟合，避免数据泄漏；
- 预警分级参考 WHO 微囊藻毒素-LR（MC-LR）饮用水指南值 1 μg/L；
- 云端部署推荐 Streamlit Community Cloud（免费、自动休眠唤醒），
  也可用 Docker 部署到任意服务器。
