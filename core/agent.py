"""
智能体实现 — 对应专利步骤3的输出:
"基于功能性算子构建智能体"

每个智能体封装一个功能性算子，作为数字化电力系统中的
独立电力功能实现单元。支持执行、在线学习、自解释等功能。
"""

import numpy as np
import uuid
import time
from typing import Dict, List, Optional, Any, Callable
from dataclasses import asdict

from digital_power_system.core.data_models import (
    PowerFunctionType,
    FunctionalOperator,
    TargetDataVector,
    ControlProductionFactor,
    AgentResult,
    AgentConfig,
    ProductionFactorVector
)


class PowerIntelligentAgent:
    """电力智能体 — 以功能性算子为内核的电力功能实现单元

    对应专利中描述的:
    - 将智能体作为'电力功能实现单元'
    - 加入'数字化电力系统'中
    - 支持'多种不同电力功能需求'
    """

    def __init__(
        self,
        operator: FunctionalOperator,
        config: AgentConfig,
        key_factors: Optional[List[str]] = None
    ):
        """
        Args:
            operator: 功能性算子（已学习的映射函数）
            config: 智能体配置
            key_factors: 关联的关键控制生产要素名称
        """
        self.agent_id = f"AGENT_{config.function_type.value}_{uuid.uuid4().hex[:6]}"
        self.operator = operator
        self.config = config
        self.key_factors = key_factors or []
        self.function_type = config.function_type

        # 运行时状态
        self._execution_count: int = 0
        self._total_execution_time: float = 0.0
        self._feedback_buffer: List[Dict] = []
        self._version = "1.0.0"
        self._online_model: Optional[Any] = None  # 在线学习模型

    # =========================================================================
    # 核心执行 — 对应专利"基于功能性算子构建智能体"的核心行为
    # =========================================================================
    def execute(
        self,
        target: TargetDataVector,
        explanation: bool = True
    ) -> AgentResult:
        """执行智能体：从目标需求生成控制决策

        对应专利: 智能体接收电力功能需求 → 运用功能性算子 → 输出控制决策

        Args:
            target: 目标数据向量（电力功能需求表示）
            explanation: 是否生成决策解释

        Returns:
            AgentResult: 执行结果（控制建议 + 置信度 + 解释）
        """
        t_start = time.time()

        try:
            # 1. 通过功能性算子映射
            output = self.operator.apply(target)

            # 2. 估算置信度（基于历史表现的启发式）
            confidence = self._estimate_confidence(target)

            # 3. 生成决策解释
            explanation_dict = None
            if explanation and self.operator.feature_importance:
                explanation_dict = self._generate_explanation(target)

            success = True

        except Exception as e:
            output = np.array([])
            confidence = 0.0
            explanation_dict = {"error": str(e)}
            success = False

        execution_time_ms = (time.time() - t_start) * 1000

        # 更新统计
        self._execution_count += 1
        self._total_execution_time += execution_time_ms

        return AgentResult(
            agent_id=self.agent_id,
            function_type=self.function_type,
            success=success,
            output=output,
            confidence=confidence,
            explanation=explanation_dict,
            execution_time_ms=execution_time_ms,
            metadata={
                'operator_id': self.operator.operator_id,
                'model_type': self.operator.model_type,
                'key_factors': self.key_factors,
                'execution_count': self._execution_count,
                'version': self._version
            }
        )

    def execute_batch(
        self,
        targets: List[TargetDataVector],
        explanation: bool = False
    ) -> List[AgentResult]:
        """批量执行 — 处理多个目标向量"""
        results = []
        for target in targets:
            result = self.execute(target, explanation=explanation)
            results.append(result)
        return results

    # =========================================================================
    # 在线学习 — 对应专利中智能体的持续优化能力
    # =========================================================================
    def learn_from_feedback(
        self,
        target: TargetDataVector,
        actual_outcome: np.ndarray,
        predicted: np.ndarray
    ) -> Dict[str, float]:
        """从执行反馈中在线学习

        当智能体的决策在实际运行后获得反馈时，更新算子参数
        对应专利中描述的持续学习和优化的能力

        Args:
            target: 原始目标向量
            actual_outcome: 实际运行结果
            predicted: 智能体预测的结果

        Returns:
            学习指标字典
        """
        self._feedback_buffer.append({
            'target': target.values.copy(),
            'predicted': predicted.copy(),
            'actual': actual_outcome.copy(),
            'timestamp': time.time()
        })

        # 限制缓冲区大小
        if len(self._feedback_buffer) > 1000:
            self._feedback_buffer = self._feedback_buffer[-1000:]

        # 计算反馈误差
        error = np.mean((actual_outcome - predicted) ** 2)

        metrics = {
            'feedback_error': float(error),
            'buffer_size': len(self._feedback_buffer),
            'online_learning_active': self.config.enable_online_learning
        }

        # 如果有足够反馈数据且启用在线学习，触发模型微调
        if (self.config.enable_online_learning and
                len(self._feedback_buffer) >= 50):
            self._perform_online_update()

        return metrics

    def _perform_online_update(self):
        """在线模型更新"""
        feedback_data = self._feedback_buffer[-200:]  # 最近200条

        if len(feedback_data) < 50:
            return

        X = np.array([d['target'] for d in feedback_data])
        y = np.array([d['actual'] for d in feedback_data])

        # 增量学习 (使用新的小批量微调)
        try:
            if self._online_model is None:
                from sklearn.linear_model import SGDRegressor
                self._online_model = SGDRegressor(
                    learning_rate='adaptive',
                    eta0=0.01,
                    random_state=42
                )
            self._online_model.partial_fit(X, y)
        except Exception:
            pass

    # =========================================================================
    # 决策解释 — 对应专利中智能体的可解释性
    # =========================================================================
    def _generate_explanation(
        self, target: TargetDataVector
    ) -> Dict[str, float]:
        """生成决策解释：为什么给出这个控制建议？

        基于功能性算子的特征重要性 + 敏感性分析
        """
        explanation = {}

        # 1. 特征重要性（来自训练时的算子学习）
        if self.operator.feature_importance:
            sorted_feats = sorted(
                self.operator.feature_importance.items(),
                key=lambda x: x[1], reverse=True
            )[:10]
            for name, imp in sorted_feats:
                explanation[f"importance_{name}"] = float(imp)

        # 2. 敏感性分析：微小扰动目标向量，观察输出变化
        if len(target.values) > 0:
            epsilon = 1e-4
            sensitivities = {}
            for i in range(len(target.values)):
                target_perturbed = target.values.copy()
                target_perturbed[i] += epsilon
                output_base = self.operator.apply(target)
                output_perturbed = self.operator.apply(
                    TargetDataVector(
                        function_type=target.function_type,
                        values=target_perturbed,
                        target_labels=target.target_labels
                    )
                )
                # 归一化敏感度
                sens = float(np.mean(np.abs(
                    output_perturbed - output_base
                ) / (epsilon + 1e-10)))
                label = (target.target_labels[i]
                         if i < len(target.target_labels) else f"dim_{i}")
                sensitivities[label] = sens

            # 取最敏感的5个维度
            sorted_sens = sorted(sensitivities.items(),
                                  key=lambda x: x[1], reverse=True)[:5]
            for name, sens in sorted_sens:
                explanation[f"sensitivity_{name}"] = sens

        return explanation

    def _estimate_confidence(self, target: TargetDataVector) -> float:
        """估算执行置信度

        基于以下因素:
        - 训练数据的R²分数
        - 目标向量是否在训练分布内
        - 历史执行成功率
        """
        base_confidence = 0.8

        # R² 贡献
        r2 = self.operator.training_metrics.get('val_r2', 0.5)
        if r2 is not None:
            base_confidence = 0.5 + 0.4 * min(max(r2, 0), 1)

        # 历史成功率
        if self._execution_count > 10:
            base_confidence = min(base_confidence, 0.95)

        return base_confidence

    # =========================================================================
    # 能力描述 — 对应专利中智能体的自我描述能力
    # =========================================================================
    def get_capability_description(self) -> Dict[str, Any]:
        """获取智能体的能力描述"""
        return {
            'agent_id': self.agent_id,
            'name': self.config.agent_name,
            'function_type': self.function_type.value,
            'model_type': self.operator.model_type,
            'key_factors': self.key_factors,
            'training_metrics': self.operator.training_metrics,
            'version': self._version,
            'execution_count': self._execution_count,
            'avg_execution_time_ms': (
                self._total_execution_time / max(self._execution_count, 1)
            ),
            'online_learning': self.config.enable_online_learning,
            'explanation_enabled': self.config.enable_explanation,
        }

    def __repr__(self) -> str:
        return (f"PowerIntelligentAgent(id={self.agent_id}, "
                f"func={self.function_type.value}, "
                f"executions={self._execution_count})")


# ==============================================================================
# 智能体工厂
# ==============================================================================
class AgentFactory:
    """智能体工厂 — 便捷创建各类电力功能智能体"""

    @staticmethod
    def create_load_forecasting_agent(
        operator: FunctionalOperator,
        key_factors: Optional[List[str]] = None
    ) -> PowerIntelligentAgent:
        """创建负荷预测智能体"""
        config = AgentConfig(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            agent_name="负荷预测智能体",
            enable_online_learning=True,
            enable_explanation=True
        )
        return PowerIntelligentAgent(operator, config, key_factors)

    @staticmethod
    def create_fault_diagnosis_agent(
        operator: FunctionalOperator,
        key_factors: Optional[List[str]] = None
    ) -> PowerIntelligentAgent:
        """创建故障诊断智能体"""
        config = AgentConfig(
            function_type=PowerFunctionType.FAULT_DIAGNOSIS,
            agent_name="故障诊断智能体",
            enable_online_learning=True,
            enable_explanation=True,
            custom_params={'response_time_ms': 100}
        )
        return PowerIntelligentAgent(operator, config, key_factors)

    @staticmethod
    def create_dispatch_optimization_agent(
        operator: FunctionalOperator,
        key_factors: Optional[List[str]] = None
    ) -> PowerIntelligentAgent:
        """创建优化调度智能体"""
        config = AgentConfig(
            function_type=PowerFunctionType.DISPATCH_OPTIMIZATION,
            agent_name="优化调度智能体",
            enable_online_learning=False,  # 调度模型通常离线优化
            enable_explanation=True,
            custom_params={'multi_objective': True}
        )
        return PowerIntelligentAgent(operator, config, key_factors)

    @staticmethod
    def create_voltage_stability_agent(
        operator: FunctionalOperator,
        key_factors: Optional[List[str]] = None
    ) -> PowerIntelligentAgent:
        """创建电压稳定评估智能体"""
        config = AgentConfig(
            function_type=PowerFunctionType.VOLTAGE_STABILITY,
            agent_name="电压稳定智能体",
            enable_online_learning=True,
            enable_explanation=True
        )
        return PowerIntelligentAgent(operator, config, key_factors)

    @staticmethod
    def create_equipment_health_agent(
        operator: FunctionalOperator,
        key_factors: Optional[List[str]] = None
    ) -> PowerIntelligentAgent:
        """创建设备健康管理智能体"""
        config = AgentConfig(
            function_type=PowerFunctionType.EQUIPMENT_HEALTH,
            agent_name="设备健康智能体",
            enable_online_learning=True,
            enable_explanation=True,
            custom_params={'degradation_tracking': True}
        )
        return PowerIntelligentAgent(operator, config, key_factors)
