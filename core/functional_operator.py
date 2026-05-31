"""
功能性算子学习引擎 — 对应专利步骤3:
"运用人工智能算法学习得到目标数据向量与关键控制生产要素数据之间的映射函数，
构建以映射函数为内核的功能性算子"

这是整个系统的AI核心 — 学习从电力功能需求目标 → 最优控制决策的映射
"""

import numpy as np
import uuid
import time
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from digital_power_system.core.data_models import (
    PowerFunctionType,
    ProductionFactorVector,
    TargetDataVector,
    ControlProductionFactor,
    FunctionalOperator,
    FeatureProductionFactor
)
from digital_power_system.models.ml_models import create_model, BaseModel


class FunctionalOperatorLearner:
    """功能性算子学习器 — 专利步骤3核心

    功能:
    1. 学习映射函数 f: TargetVector → ControlFactors
    2. 验证算子精度
    3. 支持多种AI算法（NN、GBDT、RF、GP）
    4. 提供特征重要性分析

    对应专利描述: "运用人工智能算法学习得到目标数据向量与
    关键控制生产要素数据之间的映射函数"
    """

    def __init__(self, model_type: str = 'gradient_boosting',
                 model_kwargs: Optional[Dict] = None):
        """
        Args:
            model_type: AI算法类型
                - 'neural_network': 神经网络 (深度非线性映射)
                - 'gradient_boosting': 梯度提升树 (表格数据最佳)
                - 'random_forest': 随机森林 (鲁棒性好)
                - 'gaussian_process': 高斯过程 (含不确定性量化)
                - 'linear_baseline': 线性基线
            model_kwargs: 模型参数字典
        """
        self.model_type = model_type
        self.model_kwargs = model_kwargs or {}
        self._model: Optional[BaseModel] = None
        self._training_history: Dict[str, Any] = {}
        self._feature_labels: List[str] = []

    def learn_mapping(
        self,
        X: np.ndarray,                        # 生产要素向量矩阵 (n x d)
        y: np.ndarray,                        # 目标/控制结果矩阵 (n x m)
        function_type: PowerFunctionType,
        feature_labels: Optional[List[str]] = None,
        validation_split: float = 0.2,
        normalize: bool = True
    ) -> FunctionalOperator:
        """学习目标→控制的映射函数（专利步骤3核心算法）

        Args:
            X: 训练特征矩阵 (n_samples x n_features) — 生产要素向量
            y: 训练标签矩阵 (n_samples x n_outputs) — 目标控制结果
            function_type: 电力功能类型
            feature_labels: 特征维度标签
            validation_split: 验证集比例
            normalize: 是否标准化

        Returns:
            FunctionalOperator: 学习到的功能性算子
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if feature_labels:
            self._feature_labels = feature_labels

        # 数据分割
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )

        # 标准化
        if normalize:
            from sklearn.preprocessing import StandardScaler
            self._x_scaler = StandardScaler()
            X_train = self._x_scaler.fit_transform(X_train)
            X_val = self._x_scaler.transform(X_val)

        # 创建模型
        self._model = create_model(self.model_type, **self.model_kwargs)

        # 训练
        t_start = time.time()
        self._model.fit(X_train, y_train)
        train_time = time.time() - t_start

        # 预测与评估
        y_pred_train = self._model.predict(X_train)
        y_pred_val = self._model.predict(X_val)

        # 计算训练指标
        training_metrics = self._compute_metrics(y_train, y_pred_train, "train")
        val_metrics = self._compute_metrics(y_val, y_pred_val, "val")

        # 特征重要性
        importance_raw = self._model.get_feature_importance()
        feature_importance = {}
        if importance_raw and feature_labels:
            for idx, imp in importance_raw.items():
                if idx < len(feature_labels):
                    feature_importance[feature_labels[idx]] = float(imp)

        # 生成算子ID
        operator_id = f"OP_{function_type.value}_{uuid.uuid4().hex[:8]}"

        # 构建映射函数闭包
        def mapping_func(target_values: np.ndarray) -> np.ndarray:
            """从目标向量映射到控制结果"""
            if normalize:
                target_values = self._x_scaler.transform(
                    target_values.reshape(1, -1)
                ).flatten()
            result = self._model.predict(target_values.reshape(1, -1))
            return result.flatten()

        # 构建FunctionalOperator
        operator = FunctionalOperator(
            function_type=function_type,
            operator_id=operator_id,
            mapping_function=mapping_func,
            feature_importance=feature_importance,
            model_type=self.model_type,
            training_metrics={**training_metrics, **val_metrics,
                              'train_time_s': train_time},
            version="1.0.0"
        )

        self._training_history = {
            'operator_id': operator_id,
            'train_size': len(X_train),
            'val_size': len(X_val),
            'n_features': X.shape[1],
            'n_outputs': y.shape[1] if y.ndim > 1 else 1,
            'train_time_s': train_time,
            **training_metrics,
            **val_metrics
        }

        return operator

    def learn_mapping_with_key_factors(
        self,
        production_factors: ProductionFactorVector,
        target: TargetDataVector,
        control_data: np.ndarray,
        key_factor_names: List[str],
        function_type: PowerFunctionType,
        **kwargs
    ) -> FunctionalOperator:
        """使用关键因子的映射学习

        对应专利: 先确定关键控制生产要素，再学习目标→关键因子的映射

        Args:
            production_factors: 完整生产要素向量
            target: 目标数据向量
            control_data: 历史控制结果数据
            key_factor_names: 选定的关键因子名称列表
            function_type: 功能类型
            **kwargs: 传递给 learn_mapping 的额外参数

        Returns:
            FunctionalOperator
        """
        # 提取关键因子的索引
        all_labels = production_factors.dimension_labels
        key_indices = []
        for kf_name in key_factor_names:
            for i, label in enumerate(all_labels):
                if kf_name in label or label in kf_name:
                    key_indices.append(i)
                    break

        if not key_indices:
            # Fallback: 使用全部特征
            X = production_factors.values.reshape(1, -1)
            if control_data is not None and control_data.ndim > 1:
                X = X.repeat(control_data.shape[0], axis=0)
        else:
            key_indices = list(set(key_indices))  # 去重
            feature_values = production_factors.values[key_indices]
            X = feature_values.reshape(1, -1)
            if control_data is not None and control_data.ndim > 1:
                X = X.repeat(control_data.shape[0], axis=0)

        key_labels = [all_labels[i] for i in key_indices] if key_indices else all_labels

        return self.learn_mapping(
            X=X,
            y=control_data if control_data.ndim > 1 else control_data.reshape(-1, 1),
            function_type=function_type,
            feature_labels=key_labels,
            **kwargs
        )

    def validate_operator(
        self,
        operator: FunctionalOperator,
        X_test: np.ndarray,
        y_test: np.ndarray,
        verbose: bool = True
    ) -> Dict[str, float]:
        """验证功能性算子的精度与泛化能力"""
        y_pred = self._model.predict(np.asarray(X_test, dtype=float))

        metrics = self._compute_metrics(y_test, y_pred, "test")

        if verbose:
            print(f"\n{'='*60}")
            print(f"  Functional Operator Validation Report")
            print(f"  Operator: {operator.operator_id}")
            print(f"  Function: {operator.function_type.value}")
            print(f"  Model: {operator.model_type}")
            print(f"{'='*60}")
            for name, val in metrics.items():
                print(f"  {name:25s}: {val:12.6f}")
            print(f"{'='*60}")

        return metrics

    def get_optimal_model(
        self, X: np.ndarray, y: np.ndarray,
        function_type: PowerFunctionType,
        candidate_models: Optional[List[str]] = None
    ) -> Tuple[FunctionalOperator, Dict[str, Dict[str, float]]]:
        """多模型对比，选择最优算子

        对应专利中的"运用人工智能算法" — 支持多种算法选优
        """
        candidates = candidate_models or ['gradient_boosting', 'random_forest',
                                           'neural_network', 'linear_baseline']
        results = {}
        best_operator = None
        best_score = float('inf')

        for model_name in candidates:
            try:
                learner = FunctionalOperatorLearner(
                    model_type=model_name,
                    model_kwargs=self.model_kwargs
                )
                operator = learner.learn_mapping(
                    X, y, function_type,
                    feature_labels=self._feature_labels,
                    validation_split=0.2
                )
                # 使用验证集 MSE 作为选择标准
                val_mse = operator.training_metrics.get('val_mse', float('inf'))
                results[model_name] = operator.training_metrics

                if val_mse < best_score:
                    best_score = val_mse
                    best_operator = operator

            except Exception as e:
                results[model_name] = {'error': str(e)}

        return best_operator, results

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, prefix: str
    ) -> Dict[str, float]:
        """计算回归评估指标"""
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()

        metrics = {}
        metrics[f"{prefix}_mse"] = mean_squared_error(y_true, y_pred)
        metrics[f"{prefix}_rmse"] = np.sqrt(metrics[f"{prefix}_mse"])
        metrics[f"{prefix}_mae"] = mean_absolute_error(y_true, y_pred)

        # R²
        if len(y_true) > 1 and np.std(y_true) > 1e-10:
            metrics[f"{prefix}_r2"] = r2_score(y_true, y_pred)

        # MAPE
        mask = np.abs(y_true) > 1e-10
        if mask.sum() > 0:
            metrics[f"{prefix}_mape"] = float(
                np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            )

        return metrics

    def get_training_history(self) -> Dict[str, Any]:
        """获取当前训练历史"""
        return self._training_history
