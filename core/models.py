"""模型训练模块：PyTorch 深度学习模型（LSTM / GRU / MLP）与 numpy 基线模型"""

import numpy as np
import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM 时序预测网络：LSTM 层 → Dropout → 全连接输出"""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :]))


class GRUModel(nn.Module):
    """GRU 时序预测网络：GRU 层 → Dropout → 全连接输出"""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(self.drop(out[:, -1, :]))


class MLPModel(nn.Module):
    """多层感知机基线网络：展平 → 全连接 → ReLU → Dropout → 全连接 → 输出"""

    def __init__(self, n_features: int, window: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features * window, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x)


class TCNModel(nn.Module):
    """时序卷积网络：因果卷积 + 残差连接"""
    def __init__(self, n_features: int, window: int, hidden: int = 64):
        super().__init__()
        # 1. 因果卷积块（kernel=3, padding=kernel-1 保证输出长度不变）
        self.conv1 = nn.Conv1d(n_features, hidden, kernel_size=3, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2)
        # 2. 降维投影（残差连接需要维度一致）
        self.residual = nn.Conv1d(n_features, hidden, kernel_size=1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (batch, window, features)
        x = x.transpose(1, 2)          # -> (batch, features, window)
        h = torch.relu(self.conv1(x))
        h = h[:, :, :-2]  # 因果裁剪：16 → 14
        h = torch.relu(self.conv2(h))
        h = h[:, :, :-2]  # 因果裁剪：16 → 14
        h = h + self.residual(x)  # 14 == 14 ✓

        return self.head(h.mean(dim=2))


MODEL_REGISTRY = {
    "LSTM": lambda nf, hidden, win=14: LSTMModel(n_features=nf, hidden=hidden),
    "GRU": lambda nf, hidden, win=14: GRUModel(n_features=nf, hidden=hidden),
    "TCN 时序卷积": lambda nf, hidden, win=14: TCNModel(n_features=nf, window=win, hidden=hidden),
    "MLP 神经网络": lambda nf, hidden, win=14: MLPModel(n_features=nf, window=win, hidden=hidden),
}


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 80,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
):
    """小批量梯度下降训练（Adam 优化器 + MSE 损失），返回训练损失历史。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X_t = torch.from_numpy(X_train).float().to(device)
    y_t = torch.from_numpy(y_train).float().to(device).reshape(-1, 1)
    n = X_t.shape[0]
    history = {"loss": []}

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        epoch_loss, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            pred = model(X_t[idx])
            loss = loss_fn(pred, y_t[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            nb += 1
        history["loss"].append(epoch_loss / max(nb, 1))

    model.eval()
    return model, history


@torch.no_grad()
def predict_torch(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    """批量预测并返回 numpy 一维数组。"""
    model.eval()
    model.to(device)
    X_t = torch.from_numpy(X).float().to(device)
    preds = []
    for i in range(0, X_t.shape[0], 4096):
        out = model(X_t[i : i + 4096]).detach().cpu()
        preds.append(np.asarray(out).ravel())
    return np.concatenate(preds)


class LinearBaseline:
    """numpy 最小二乘线性回归基线模型（带截距）。"""

    def fit(self, X: np.ndarray, y: np.ndarray):
        A = np.column_stack([np.ones(len(X)), X])
        self.coef_ = np.linalg.lstsq(A, y, rcond=None)[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones(len(X)), X])
        return A @ self.coef_


class PersistenceBaseline:
    """历史均值基线：以最近 window 天目标均值作为预测值。

    约定输入特征矩阵的前 window 列为目标变量的 lag1..lagW 特征。
    """

    def __init__(self, window: int):
        self.window = window

    def fit(self, X: np.ndarray, y: np.ndarray):
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, : self.window].mean(axis=1)
