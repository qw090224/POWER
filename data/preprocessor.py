"""
数据预处理 — 清洗、标准化、滑动窗口分割

对应专利步骤1中的"从电力数据中提取"之前的数据准备阶段
"""

import numpy as np
from typing import List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class DataPreprocessor:
    """电力数据预处理器"""

    def __init__(self, scaler_type: str = "standard"):
        scalers = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler
        }
        self.scaler_cls = scalers.get(scaler_type, StandardScaler)
        self.scaler = None

    def clean_timeseries(
        self,
        data: np.ndarray,
        max_nan_ratio: float = 0.1,
        interpolation_method: str = "linear"
    ) -> np.ndarray:
        """清洗时间序列数据：去NaN、去异常值、插值"""
        data = data.copy().astype(float)

        # 检测并插值NaN
        nan_mask = np.isnan(data)
        if nan_mask.sum() / len(data) > max_nan_ratio:
            raise ValueError(f"NaN ratio {nan_mask.sum()/len(data):.2%} exceeds threshold")

        if nan_mask.any():
            valid_idx = np.where(~nan_mask)[0]
            if interpolation_method == "linear":
                data[nan_mask] = np.interp(
                    np.where(nan_mask)[0], valid_idx, data[valid_idx]
                )

        # IQR去异常值
        q1, q3 = np.percentile(data[~np.isnan(data)], [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
        outliers = (data < lower) | (data > upper)
        if outliers.any():
            valid = data[~outliers]
            if len(valid) > 0:
                data[outliers] = np.interp(
                    np.where(outliers)[0],
                    np.where(~outliers)[0],
                    valid
                )

        return data

    def normalize(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """标准化数据"""
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if fit:
            self.scaler = self.scaler_cls()
            X_norm = self.scaler.fit_transform(X)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            X_norm = self.scaler.transform(X)
        return X_norm.flatten() if X_norm.shape[1] == 1 else X_norm

    def sliding_window(
        self,
        data: np.ndarray,
        window_size: int,
        stride: int = 1
    ) -> np.ndarray:
        """滑动窗口分割"""
        n_windows = (len(data) - window_size) // stride + 1
        windows = np.zeros((n_windows, window_size))
        for i in range(n_windows):
            start = i * stride
            windows[i] = data[start:start + window_size]
        return windows

    def construct_training_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        window_size: int = 60,
        stride: int = 10,
        test_ratio: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """构建训练/测试数据集（带滑动窗口）"""
        # 滑动窗口
        X_windows = self.sliding_window(X, window_size, stride)
        y_aligned = y[window_size-1::stride]
        min_len = min(len(X_windows), len(y_aligned))
        X_windows, y_aligned = X_windows[:min_len], y_aligned[:min_len]

        # 分割
        split_idx = int(min_len * (1 - test_ratio))
        X_train, X_test = X_windows[:split_idx], X_windows[split_idx:]
        y_train, y_test = y_aligned[:split_idx], y_aligned[split_idx:]

        return X_train, X_test, y_train, y_test
