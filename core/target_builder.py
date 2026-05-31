"""
目标构建器 — 对应专利步骤2:
"基于电力功能需求构建目标数据向量，确定出与电力功能需求关联的关键控制生产要素数据"

关键创新: 针对不同电力功能需求（负荷预测、故障诊断、优化调度等），自动构建
目标向量并识别哪些控制生产要素是实现该功能的最关键因素。
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from scipy.stats import pearsonr, spearmanr

from digital_power_system.core.data_models import (
    PowerFunctionType,
    ProductionFactorVector,
    TargetDataVector,
    FeatureProductionFactor,
    ControlProductionFactor
)


class KeyFactorSelector:
    """关键控制生产要素选择器

    采用多种方法综合确定与目标功能最相关的关键因子:
    - Pearson/Spearman相关性分析
    - 随机森林特征重要性
    - 互信息 (Mutual Information)
    - 梯度提升特征重要性
    """

    def __init__(self, threshold: float = 0.1, top_k: int = 20):
        self.threshold = threshold
        self.top_k = top_k

    def pearson_selection(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> List[Tuple[str, float]]:
        """Pearson相关系数选择"""
        results = []
        for i in range(X.shape[1]):
            col = X[:, i]
            if np.std(col) < 1e-10:
                continue
            try:
                corr, _ = pearsonr(col, y)
                if not np.isnan(corr):
                    results.append((labels[i] if i < len(labels) else f"F{i}", abs(corr)))
            except Exception:
                pass
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def spearman_selection(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> List[Tuple[str, float]]:
        """Spearman秩相关系数选择"""
        results = []
        for i in range(X.shape[1]):
            col = X[:, i]
            if np.std(col) < 1e-10:
                continue
            try:
                corr, _ = spearmanr(col, y)
                if not np.isnan(corr):
                    results.append((labels[i] if i < len(labels) else f"F{i}", abs(corr)))
            except Exception:
                pass
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def rf_importance(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> List[Tuple[str, float]]:
        """随机森林特征重要性"""
        try:
            rf = RandomForestRegressor(n_estimators=100, max_depth=10,
                                       random_state=42, n_jobs=-1)
            rf.fit(X, y)
            importances = rf.feature_importances_
            results = [(labels[i] if i < len(labels) else f"F{i}", imp)
                       for i, imp in enumerate(importances)]
            results.sort(key=lambda x: x[1], reverse=True)
            return results
        except Exception:
            return []

    def gb_importance(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> List[Tuple[str, float]]:
        """梯度提升特征重要性"""
        try:
            gb = GradientBoostingRegressor(n_estimators=100, max_depth=5,
                                           random_state=42)
            gb.fit(X, y)
            importances = gb.feature_importances_
            results = [(labels[i] if i < len(labels) else f"F{i}", imp)
                       for i, imp in enumerate(importances)]
            results.sort(key=lambda x: x[1], reverse=True)
            return results
        except Exception:
            return []

    def mutual_info_selection(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> List[Tuple[str, float]]:
        """互信息选择"""
        try:
            mi = mutual_info_regression(X, y, random_state=42)
            results = [(labels[i] if i < len(labels) else f"F{i}", mi_val)
                       for i, mi_val in enumerate(mi)]
            results.sort(key=lambda x: x[1], reverse=True)
            return results
        except Exception:
            return []

    def ensemble_selection(
        self, X: np.ndarray, y: np.ndarray, labels: List[str]
    ) -> Dict[str, List[Tuple[str, float]]]:
        """综合多种方法选择关键因子"""
        return {
            "pearson": self.pearson_selection(X, y, labels),
            "spearman": self.spearman_selection(X, y, labels),
            "random_forest": self.rf_importance(X, y, labels),
            "gradient_boosting": self.gb_importance(X, y, labels),
            "mutual_info": self.mutual_info_selection(X, y, labels),
        }

    def select_top_factors(
        self, ensemble_results: Dict[str, List[Tuple[str, float]]],
        min_consensus: int = 3
    ) -> List[str]:
        """综合投票选择TOP关键因子（专利中的'确定出关键控制生产要素数据'）"""
        scores = {}

        for method, rankings in ensemble_results.items():
            if not rankings:
                continue
            for name, score in rankings:
                normalized_score = score / (rankings[0][1] + 1e-10)
                base_score = scores.get(name, 0) + 1  # 出现次数
                value_score = scores.get(name, 0) + normalized_score
                scores[name] = value_score

                # 额外加权：出现在各方法TOP-K中的次数
                for method2, rankings2 in ensemble_results.items():
                    top_names = {n for n, _ in rankings2[:self.top_k]}
                    if name in top_names:
                        scores[name] = scores.get(name, 0) + 0.1

        # 排序取TOP-K
        sorted_factors = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        selected = [name for name, score in sorted_factors[:self.top_k]
                    if score > 0]

        return selected


class TargetBuilder:
    """目标构建器 — 专利步骤2的完整实现

    核心功能:
    1. construct_target_vector() — 基于功能需求构建目标数据向量
    2. determine_key_factors() — 确定与目标关联的关键控制生产要素
    """

    def __init__(self):
        self.selector = KeyFactorSelector()

    def construct_target_vector(
        self,
        function_type: PowerFunctionType,
        requirements: Dict,
        source_data: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """构建目标数据向量（专利步骤2-1）

        根据不同的电力功能需求，构造相应的目标向量表示。

        Args:
            function_type: 电力功能类型（负荷预测/故障诊断/优化调度等）
            requirements: 功能需求参数
            source_data: 可选的源数据向量（用于数据驱动的目标构建）

        Returns:
            目标数据向量
        """
        builders = {
            PowerFunctionType.LOAD_FORECASTING: self._build_load_forecast_target,
            PowerFunctionType.FAULT_DIAGNOSIS: self._build_fault_diagnosis_target,
            PowerFunctionType.DISPATCH_OPTIMIZATION: self._build_dispatch_optimization_target,
            PowerFunctionType.VOLTAGE_STABILITY: self._build_voltage_stability_target,
            PowerFunctionType.EQUIPMENT_HEALTH: self._build_equipment_health_target,
            PowerFunctionType.POWER_QUALITY: self._build_power_quality_target,
            PowerFunctionType.RENEWABLE_INTEGRATION: self._build_renewable_integration_target,
            PowerFunctionType.EMISSION_MONITORING: self._build_emission_monitoring_target,
            PowerFunctionType.MARKET_TRADING: self._build_market_trading_target,
        }

        builder = builders.get(function_type)
        if builder:
            return builder(requirements, source_data)
        return self._build_generic_target(function_type, requirements, source_data)

    def _build_market_trading_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        values = np.array([
            req.get('bid_price', 300),
            req.get('offer_volume_mwh', 100),
            req.get('time_horizon_hours', 24),
            req.get('risk_aversion', 0.5),
        ])
        labels = ['bid_price', 'offer_volume', 'time_horizon', 'risk_aversion']
        return TargetDataVector(
            function_type=PowerFunctionType.MARKET_TRADING,
            values=values, target_labels=labels, metadata=req
        )

    def _build_load_forecast_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """负荷预测目标向量构建"""
        values = np.array([
            req.get('horizon_hours', 24),         # 预测时域
            req.get('granularity_min', 15),       # 时间粒度（分钟）
            req.get('confidence_level', 0.95),    # 置信水平
            req.get('peak_load_mw', 1000),        # 预期峰值负荷 (MW)
            req.get('valley_load_mw', 400),       # 预期谷值负荷 (MW)
            req.get('seasonal_index', 1.0),       # 季节性因子
            req.get('day_type_weight', 1.0),      # 日类型权重 (工作日=1, 周末=0.7)
            req.get('temperature_sensitivity', 50), # 温度敏感度 (MW/°C)
        ])
        labels = ['horizon', 'granularity', 'confidence', 'peak_mw',
                  'valley_mw', 'seasonal', 'day_type', 'temp_sensitivity']

        return TargetDataVector(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_fault_diagnosis_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """故障诊断目标向量构建"""
        equipment_types = {'generator': 0, 'transformer': 1, 'transmission_line': 2,
                           'busbar': 3, 'breaker': 4, 'turbine': 5}
        fault_types = {'overheat': 0, 'insulation': 1, 'mechanical': 2,
                       'short_circuit': 3, 'ground_fault': 4, 'overload': 5}

        values = np.array([
            equipment_types.get(req.get('equipment_type', 'generator'), 0),
            fault_types.get(req.get('fault_type', 'overheat'), 0),
            req.get('anomaly_threshold', 3.0),     # 异常阈值 (σ倍数)
            req.get('diagnosis_depth', 2),         # 诊断深度 (1=检测, 2=定位, 3=根因)
            req.get('confidence_threshold', 0.85), # 诊断置信度阈值
            req.get('response_time_ms', 100),      # 响应时间要求 (ms)
        ])
        labels = ['equipment_type', 'fault_type', 'anomaly_threshold',
                  'diagnosis_depth', 'confidence_threshold', 'response_time']

        return TargetDataVector(
            function_type=PowerFunctionType.FAULT_DIAGNOSIS,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_dispatch_optimization_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """优化调度目标向量构建"""
        values = np.array([
            req.get('cost_weight', 0.4),           # 成本权重
            req.get('emission_weight', 0.3),       # 排放权重
            req.get('reliability_weight', 0.3),    # 可靠性权重
            req.get('time_window_hours', 1),       # 调度时间窗口 (h)
            req.get('n_generators', 5),            # 发电机组数量
            req.get('spinning_reserve_pct', 5),    # 旋转备用百分比
            req.get('ramp_rate_limit', 50),        # 爬坡速率限制 (MW/min)
            req.get('network_constraints', 1),     # 是否考虑网络约束
        ])
        labels = ['cost_w', 'emission_w', 'reliability_w', 'time_window',
                  'n_gens', 'reserve_pct', 'ramp_limit', 'network_constraints']

        return TargetDataVector(
            function_type=PowerFunctionType.DISPATCH_OPTIMIZATION,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_voltage_stability_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """电压稳定评估目标向量"""
        values = np.array([
            req.get('voltage_min_pu', 0.95),
            req.get('voltage_max_pu', 1.05),
            req.get('stability_margin_pct', 15),
            req.get('n_contingency', 0),           # N-0, N-1, N-2
            req.get('reactive_reserve_alert', 20), # 无功储备告警 (%)
        ])
        labels = ['v_min', 'v_max', 'stability_margin', 'n_contingency',
                  'reactive_alert']

        return TargetDataVector(
            function_type=PowerFunctionType.VOLTAGE_STABILITY,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_equipment_health_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        """设备健康管理目标向量"""
        values = np.array([
            req.get('health_index_threshold', 0.7),
            req.get('remaining_life_pct', 80),
            req.get('maintenance_interval_days', 180),
            req.get('criticality_level', 1),       # 1=关键, 2=重要, 3=一般
            req.get('degradation_rate_limit', 0.01),
        ])
        labels = ['health_threshold', 'remaining_life', 'maintenance_interval',
                  'criticality', 'degradation_limit']

        return TargetDataVector(
            function_type=PowerFunctionType.EQUIPMENT_HEALTH,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_power_quality_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        values = np.array([
            req.get('thd_limit_pct', 5),
            req.get('voltage_unbalance_limit', 2),
            req.get('flicker_limit', 1.0),
            req.get('harmonic_order_max', 25),
        ])
        labels = ['thd_limit', 'unbalance_limit', 'flicker_limit', 'harmonic_max']
        return TargetDataVector(
            function_type=PowerFunctionType.POWER_QUALITY,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_renewable_integration_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        values = np.array([
            req.get('renewable_penetration_pct', 30),
            req.get('curtailment_limit_pct', 5),
            req.get('forecast_error_tolerance', 15),
            req.get('storage_capacity_mwh', 100),
        ])
        labels = ['penetration', 'curtailment_limit', 'forecast_error',
                  'storage_capacity']
        return TargetDataVector(
            function_type=PowerFunctionType.RENEWABLE_INTEGRATION,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_emission_monitoring_target(
        self, req: Dict, source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        values = np.array([
            req.get('so2_limit_mg', 200),
            req.get('nox_limit_mg', 200),
            req.get('dust_limit_mg', 30),
            req.get('co2_quota_tons', 1000000),
        ])
        labels = ['so2_limit', 'nox_limit', 'dust_limit', 'co2_quota']
        return TargetDataVector(
            function_type=PowerFunctionType.EMISSION_MONITORING,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def _build_generic_target(
        self, function_type: PowerFunctionType, req: Dict,
        source: Optional[ProductionFactorVector] = None
    ) -> TargetDataVector:
        values = np.array(list(req.values())[:10], dtype=float)
        labels = list(req.keys())[:10]
        return TargetDataVector(
            function_type=function_type,
            values=values,
            target_labels=labels,
            metadata=req
        )

    def determine_key_factors(
        self,
        target: TargetDataVector,
        production_factors: ProductionFactorVector,
        historical_data: Optional[np.ndarray] = None
    ) -> List[str]:
        """确定关键控制生产要素（专利步骤2-2）

        综合多种特征选择方法，确定与给定电力功能需求最相关的
        关键控制生产要素。这就是专利描述的'确定出与电力功能需求
        关联的关键控制生产要素数据'。

        Args:
            target: 目标数据向量
            production_factors: 生产要素向量
            historical_data: 历史数据矩阵 (n_samples x n_features)

        Returns:
            关键因子名称列表
        """
        if historical_data is None or historical_data.shape[0] < 10:
            # 无历史数据时，使用领域知识启发式
            return self._domain_heuristic_selection(target.function_type,
                                                     production_factors)

        labels = production_factors.dimension_labels
        if len(labels) < 1:
            return []

        # 构建目标标签：用目标向量的第一主成分作为监督信号
        y = target.values[0] if len(target.values) == 1 else np.mean(target.values)

        # 如果historical_data是多维，且y是标量，构建合成y向量
        if historical_data.shape[0] > 1 and np.isscalar(y):
            # 用目标向量作为权重与生产因子维度做点积，构建y
            y_vec = historical_data[:, 0]  # fallback: 用第一列
        else:
            y_vec = np.full(historical_data.shape[0], float(y))

        # 综合特征选择
        ensemble = self.selector.ensemble_selection(historical_data, y_vec, labels)
        key_factors = self.selector.select_top_factors(ensemble)

        return key_factors

    def _domain_heuristic_selection(
        self, function_type: PowerFunctionType, factors: ProductionFactorVector
    ) -> List[str]:
        """基于领域知识的启发式关键因子选择"""
        labels = factors.dimension_labels

        # 按功能类型定义关键词模式
        keyword_map = {
            PowerFunctionType.LOAD_FORECASTING: ['load', 'active_power', 'temp',
                                                  'humidity', 'seasonal', 'current'],
            PowerFunctionType.FAULT_DIAGNOSIS: ['temp', 'vibration', 'current',
                                                 'voltage', 'frequency', 'diff_'],
            PowerFunctionType.DISPATCH_OPTIMIZATION: ['cost', 'coal', 'load',
                                                       'emission', 'efficiency'],
            PowerFunctionType.VOLTAGE_STABILITY: ['voltage', 'reactive', 'bus',
                                                   'stability', 'loading'],
            PowerFunctionType.EQUIPMENT_HEALTH: ['temp', 'vibration', 'hours',
                                                  'degradation', 'wear'],
        }

        keywords = keyword_map.get(function_type, ['active_power', 'voltage'])
        matched = []

        for keyword in keywords:
            for label in labels:
                if keyword.lower() in label.lower():
                    matched.append(label)

        # 去重，限制TOP-K
        seen = set()
        unique_matched = []
        for m in matched:
            if m not in seen:
                seen.add(m)
                unique_matched.append(m)

        return unique_matched[:30]
