"""
机器学习模型库 — 为功能性算子提供多种学习算法选择

对应专利步骤3中的'运用人工智能算法学习得到目标数据向量与
关键控制生产要素数据之间的映射函数'

支持:
- 神经网络 (MLP)
- 梯度提升 (XGBoost / LightGBM)
- 随机森林
- 高斯过程 (不确定性量化)
- 线性模型 + 正则化 (作为基线)
"""

import numpy as np
from typing import Dict, Optional, Tuple, Any
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """模型基类"""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseModel':
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        pass

    def get_params(self) -> Dict[str, Any]:
        return {}


# ==============================================================================
# 神经网络模型
# ==============================================================================
class NeuralNetworkModel(BaseModel):
    """多层感知机 — 学习非线性映射函数"""

    def __init__(self, hidden_layers=(128, 64, 32), learning_rate=0.001,
                 epochs=200, batch_size=32, dropout=0.2):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self._model = None
        self._feature_importance = None

    def _build_model(self, input_dim: int, output_dim: int):
        """构建TensorFlow/PyTorch模型"""
        try:
            from sklearn.neural_network import MLPRegressor
            self._model = MLPRegressor(
                hidden_layer_sizes=self.hidden_layers,
                activation='relu',
                solver='adam',
                alpha=0.0001,
                batch_size=self.batch_size,
                learning_rate_init=self.learning_rate,
                max_iter=self.epochs,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42
            )
            self._backend = "sklearn"
        except Exception:
            raise RuntimeError("Failed to initialize MLP model")

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NeuralNetworkModel':
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if self._model is None:
            self._build_model(X.shape[1], y.shape[1])

        self._model.fit(X, y.ravel() if y.shape[1] == 1 else y)
        self._feature_importance = None

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(np.asarray(X, dtype=float))

    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        return self._feature_importance

    def get_params(self) -> Dict[str, Any]:
        return {
            'backend': self._backend,
            'hidden_layers': self.hidden_layers,
            'learning_rate': self.learning_rate,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
        }


# ==============================================================================
# 梯度提升模型 (XGBoost / LightGBM)
# ==============================================================================
class GradientBoostingModel(BaseModel):
    """梯度提升树 — 适合表格数据的映射函数学习"""

    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.05,
                 subsample=0.8, backend='xgboost'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.backend_name = backend
        self._model = None
        self._feature_importance = {}

    def _init_model(self, output_dim: int):
        if self.backend_name == 'xgboost':
            try:
                import xgboost as xgb
                objective = 'reg:squarederror'
                self._model = xgb.XGBRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=self.subsample,
                    objective=objective,
                    random_state=42,
                    verbosity=0
                )
                self._backend = "xgboost"
            except ImportError:
                self._init_fallback()

        elif self.backend_name == 'lightgbm':
            try:
                import lightgbm as lgb
                self._model = lgb.LGBMRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=self.subsample,
                    random_state=42,
                    verbose=-1
                )
                self._backend = "lightgbm"
            except ImportError:
                self._init_fallback()
        else:
            self._init_fallback()

    def _init_fallback(self):
        from sklearn.ensemble import GradientBoostingRegressor
        self._model = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            random_state=42
        )
        self._backend = "sklearn"

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GradientBoostingModel':
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if self._model is None:
            self._init_model(1 if y.ndim == 1 else y.shape[1])

        self._model.fit(X, y)
        self._feature_importance = dict(enumerate(
            self._model.feature_importances_
        ))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(np.asarray(X, dtype=float))

    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        return self._feature_importance


# ==============================================================================
# 随机森林模型
# ==============================================================================
class RandomForestModel(BaseModel):
    """随机森林"""

    def __init__(self, n_estimators=200, max_depth=10):
        from sklearn.ensemble import RandomForestRegressor
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        self._feature_importance = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestModel':
        self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self._feature_importance = dict(enumerate(
            self._model.feature_importances_
        ))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(np.asarray(X, dtype=float))

    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        return self._feature_importance


# ==============================================================================
# 高斯过程模型 (不确定性量化)
# ==============================================================================
class GaussianProcessModel(BaseModel):
    """高斯过程 — 提供预测不确定性估计"""

    def __init__(self, kernel_type='rbf', alpha=1e-5):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel

        if kernel_type == 'matern':
            kernel = Matern(length_scale=1.0) + WhiteKernel(noise_level=alpha)
        else:
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=alpha)

        self._model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            normalize_y=True,
            random_state=42
        )
        self._feature_importance = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GaussianProcessModel':
        self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(np.asarray(X, dtype=float))

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """返回预测值和标准差"""
        mean, std = self._model.predict(np.asarray(X, dtype=float),
                                         return_std=True)
        return mean, std

    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        # GP 通过核函数长度尺度反映特征重要性
        if hasattr(self._model.kernel_, 'k1'):
            length_scale = self._model.kernel_.k1.length_scale
            if np.ndim(length_scale) > 0:
                return {i: 1.0 / ls for i, ls in enumerate(length_scale)}
        return None


# ==============================================================================
# 线性基线模型
# ==============================================================================
class LinearBaselineModel(BaseModel):
    """线性回归 + L1/L2正则化 — 作为基线对比"""

    def __init__(self, alpha=1.0, l1_ratio=0.5):
        from sklearn.linear_model import ElasticNet
        self._model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio,
                                 random_state=42, max_iter=5000)
        self._feature_importance = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearBaselineModel':
        self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self._feature_importance = dict(enumerate(
            np.abs(self._model.coef_)
        ))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(np.asarray(X, dtype=float))

    def get_feature_importance(self) -> Optional[Dict[int, float]]:
        return self._feature_importance


# ==============================================================================
# 模型工厂
# ==============================================================================
MODEL_REGISTRY = {
    'neural_network': NeuralNetworkModel,
    'gradient_boosting': GradientBoostingModel,
    'random_forest': RandomForestModel,
    'gaussian_process': GaussianProcessModel,
    'linear_baseline': LinearBaselineModel,
}


def create_model(model_type: str, **kwargs) -> BaseModel:
    """模型工厂函数"""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type}. "
                         f"Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_type](**kwargs)
