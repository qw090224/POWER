"""评估指标工具集"""

import numpy as np
from typing import Dict


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE"""
    mask = np.abs(y_true) > 1e-10
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def symmetric_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """sMAPE"""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denominator > 1e-10
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100)


def theil_u(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Theil's U 统计量"""
    numerator = np.sqrt(np.mean((y_pred - y_true) ** 2))
    denominator = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2))
    return float(numerator / (denominator + 1e-10))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.5) -> float:
    """分位数损失 (用于不确定性量化)"""
    error = y_true - y_pred
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def comprehensive_report(y_true: np.ndarray, y_pred: np.ndarray,
                         prefix: str = "") -> Dict[str, float]:
    """综合评估报告"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    return {
        f"{prefix}mse": mean_squared_error(y_true, y_pred),
        f"{prefix}rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        f"{prefix}mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}mape": mean_absolute_percentage_error(y_true, y_pred),
        f"{prefix}smape": symmetric_mape(y_true, y_pred),
        f"{prefix}r2": r2_score(y_true, y_pred),
        f"{prefix}theil_u": theil_u(y_true, y_pred),
    }
