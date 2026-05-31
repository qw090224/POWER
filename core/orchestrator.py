"""
系统编排器 — 对应专利步骤4:
"将多种不同电力功能需求各自对应的智能体添加到数字化电力系统中，
作为电力功能实现单元"

实现多功能智能体系统的注册、调度、协同编排和结果融合
"""

import numpy as np
import uuid
import time
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import defaultdict

from digital_power_system.core.data_models import (
    PowerFunctionType,
    TargetDataVector,
    AgentResult,
    ProductionFactorVector
)
from digital_power_system.core.agent import PowerIntelligentAgent


class AgentRegistry:
    """智能体注册中心 — 管理所有已注册的电力功能智能体"""

    def __init__(self):
        self._agents: Dict[str, PowerIntelligentAgent] = {}
        self._by_function: Dict[PowerFunctionType, List[str]] = defaultdict(list)
        self._capability_index: Dict[str, Set[str]] = defaultdict(set)

    def register(self, agent: PowerIntelligentAgent) -> str:
        """注册智能体到数字化电力系统"""
        agent_id = agent.agent_id
        self._agents[agent_id] = agent
        self._by_function[agent.function_type].append(agent_id)

        # 构建能力索引
        self._index_capabilities(agent)

        return agent_id

    def unregister(self, agent_id: str) -> bool:
        """注销智能体"""
        if agent_id not in self._agents:
            return False

        agent = self._agents[agent_id]
        func_type = agent.function_type
        if agent_id in self._by_function[func_type]:
            self._by_function[func_type].remove(agent_id)
        del self._agents[agent_id]

        return True

    def get_agent(self, agent_id: str) -> Optional[PowerIntelligentAgent]:
        return self._agents.get(agent_id)

    def get_by_function(
        self, function_type: PowerFunctionType
    ) -> List[PowerIntelligentAgent]:
        """获取指定功能类型的所有智能体"""
        agent_ids = self._by_function.get(function_type, [])
        return [self._agents[aid] for aid in agent_ids if aid in self._agents]

    def find_by_capability(self, capability: str) -> List[PowerIntelligentAgent]:
        """按能力标签查找智能体"""
        matched_ids = self._capability_index.get(capability, set())
        return [self._agents[aid] for aid in matched_ids if aid in self._agents]

    def _index_capabilities(self, agent: PowerIntelligentAgent):
        """索引智能体能力"""
        # 功能类型作为首要能力标签
        self._capability_index[agent.function_type.value].add(agent.agent_id)

        # 关键因子作为次级能力标签
        for factor in agent.key_factors:
            self._capability_index[factor].add(agent.agent_id)

        # 模型类型作为技术能力标签
        self._capability_index[f"model:{agent.operator.model_type}"].add(agent.agent_id)

    def list_all(self) -> List[Dict[str, Any]]:
        """列出所有已注册智能体"""
        return [agent.get_capability_description()
                for agent in self._agents.values()]

    @property
    def agent_count(self) -> int:
        return len(self._agents)

    @property
    def function_coverage(self) -> Set[PowerFunctionType]:
        """已覆盖的功能类型"""
        return set(self._by_function.keys())


class ResultAggregator:
    """结果聚合器 — 融合多个智能体的决策输出"""

    @staticmethod
    def weighted_average(
        results: List[AgentResult],
        weights: Optional[List[float]] = None
    ) -> np.ndarray:
        """加权平均融合"""
        if not results:
            return np.array([])

        outputs = []
        for i, r in enumerate(results):
            if r.success and len(r.output) > 0:
                w = weights[i] if weights else r.confidence
                outputs.append((r.output, w))

        if not outputs:
            return np.array([])

        weighted_sum = sum(o * w for o, w in outputs)
        total_weight = sum(w for _, w in outputs)

        return weighted_sum / (total_weight + 1e-10)

    @staticmethod
    def pareto_front(
        results: List[AgentResult],
        objective_directions: List[str] = ['min', 'min']
    ) -> Dict[str, Any]:
        """多目标Pareto前沿分析 — 用于多智能体调度冲突消解"""
        outputs = []
        valid_results = [r for r in results if r.success and len(r.output) > 1]

        if len(valid_results) < 2:
            return {'pareto_optimal': [r.agent_id for r in valid_results],
                    'conflict_resolved': False}

        # 提取多个目标维度的输出
        points = np.array([r.output for r in valid_results])

        # Pareto 支配判断
        n = len(points)
        is_pareto = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j:
                    if all(points[j] <= points[i]) and any(points[j] < points[i]):
                        is_pareto[i] = False
                        break

        pareto_agents = [valid_results[i].agent_id for i in range(n) if is_pareto[i]]
        return {
            'pareto_optimal': pareto_agents,
            'n_pareto': len(pareto_agents),
            'conflict_resolved': len(pareto_agents) < n,
            'all_outputs': points.tolist()
        }

    @staticmethod
    def ensemble_vote(results: List[AgentResult]) -> Tuple[np.ndarray, float]:
        """投票融合（适用于分类/故障诊断场景）"""
        outputs = [r.output for r in results if r.success and len(r.output) > 0]
        if not outputs:
            return np.array([]), 0.0

        stacked = np.array(outputs)
        # 取中位数（对异常值鲁棒）
        ensemble_output = np.median(stacked, axis=0)
        # 一致性评分
        std = np.std(stacked, axis=0)
        consistency = 1.0 / (1.0 + np.mean(std))

        return ensemble_output, float(consistency)


class DigitalPowerSystem:
    """数字化电力系统 — 专利步骤4的系统集成实现

    对应专利: '将多种不同电力功能需求各自对应的智能体添加到
    数字化电力系统中，作为电力功能实现单元'

    系统以智能体为基本单元，支持:
    - 单智能体调度 (dispatch)
    - 多智能体协同编排 (orchestrate)
    - 系统状态监控
    - 功能扩展 (热插拔智能体)
    """

    def __init__(self, name: str = "DigitalPowerSystem"):
        self.name = name
        self.system_id = f"DPS_{uuid.uuid4().hex[:8]}"
        self.registry = AgentRegistry()
        self.aggregator = ResultAggregator()

        # 系统日志
        self._execution_log: List[Dict[str, Any]] = []
        self._created_at = time.time()

    # =========================================================================
    # 智能体管理 — 对应专利"将智能体添加到系统中"
    # =========================================================================
    def register_agent(self, agent: PowerIntelligentAgent) -> str:
        """向数字化电力系统注册智能体（专利中的'添加'操作）"""
        agent_id = self.registry.register(agent)
        self._log_event('agent_registered', {
            'agent_id': agent_id,
            'function_type': agent.function_type.value,
            'model_type': agent.operator.model_type
        })
        return agent_id

    def unregister_agent(self, agent_id: str) -> bool:
        """从系统中移除智能体"""
        success = self.registry.unregister(agent_id)
        if success:
            self._log_event('agent_unregistered', {'agent_id': agent_id})
        return success

    def register_agents(self, agents: List[PowerIntelligentAgent]) -> List[str]:
        """批量注册智能体"""
        return [self.register_agent(agent) for agent in agents]

    # =========================================================================
    # 单智能体调度 — 对应专利中的单功能执行
    # =========================================================================
    def dispatch(
        self,
        target: TargetDataVector,
        function_type: Optional[PowerFunctionType] = None,
        agent_id: Optional[str] = None
    ) -> Optional[AgentResult]:
        """调度单个智能体执行电力功能

        Args:
            target: 目标数据向量
            function_type: 按功能类型自动选择智能体
            agent_id: 或指定具体智能体ID

        Returns:
            AgentResult 或 None
        """
        agent = None

        if agent_id:
            agent = self.registry.get_agent(agent_id)
        elif function_type:
            candidates = self.registry.get_by_function(function_type)
            if candidates:
                # 选择执行次数最少的智能体（负载均衡）
                agent = min(candidates, key=lambda a: a._execution_count)

        if agent is None:
            return None

        result = agent.execute(target)
        self._log_event('agent_dispatched', {
            'agent_id': agent.agent_id,
            'function_type': target.function_type.value,
            'success': result.success,
            'confidence': result.confidence,
            'execution_time_ms': result.execution_time_ms
        })

        return result

    # =========================================================================
    # 多智能体协同 — 对应专利中的复杂功能协同执行
    # =========================================================================
    def orchestrate(
        self,
        complex_request: Dict[str, TargetDataVector],
        coordination_strategy: str = 'parallel'
    ) -> Dict[str, Any]:
        """多智能体协同编排 — 处理复杂电力功能需求

        对应专利描述的多种智能体协同工作的场景:
        - 'parallel': 并行独立执行
        - 'sequential': 串行依赖执行
        - 'voting': 投票融合执行

        Args:
            complex_request: {功能名: 目标向量} 的复合请求
            coordination_strategy: 协同策略

        Returns:
            包含所有智能体结果的复合响应
        """
        results = {}
        all_agent_results: List[AgentResult] = []

        if coordination_strategy == 'parallel':
            # 并行：所有智能体独立执行各自功能
            for name, target in complex_request.items():
                result = self.dispatch(target, function_type=target.function_type)
                if result:
                    results[name] = result
                    all_agent_results.append(result)

            # 检测冲突并聚合
            if len(all_agent_results) > 1:
                pareto = self.aggregator.pareto_front(all_agent_results)
                results['_pareto_analysis'] = pareto

        elif coordination_strategy == 'sequential':
            # 串行：前一智能体输出作为后一智能体输入
            prev_result = None
            for name, target in complex_request.items():
                if prev_result is not None:
                    # 将前一智能体的输出融入当前目标向量
                    adjusted_values = target.values.copy()
                    if len(prev_result.output) > 0:
                        # 调整目标（例如：负荷预测结果影响调度目标）
                        adjusted_values = adjusted_values * (1 + 0.1 * prev_result.output)
                    target = TargetDataVector(
                        function_type=target.function_type,
                        values=adjusted_values,
                        target_labels=target.target_labels,
                        metadata={'previous_result': prev_result.agent_id}
                    )

                result = self.dispatch(target, function_type=target.function_type)
                if result:
                    results[name] = result
                    all_agent_results.append(result)
                prev_result = result

        elif coordination_strategy == 'voting':
            # 投票：同一功能多个智能体共同决策
            # 找出重复的功能类型
            func_agents = defaultdict(list)
            for name, target in complex_request.items():
                func_agents[target.function_type].append((name, target))

            for func_type, items in func_agents.items():
                if len(items) == 1:
                    name, target = items[0]
                    result = self.dispatch(target, function_type=func_type)
                    if result:
                        results[name] = result
                else:
                    # 多个智能体投票
                    local_results = []
                    for name, target in items:
                        agents = self.registry.get_by_function(func_type)
                        for agent in agents:
                            r = agent.execute(target)
                            local_results.append(r)

                    # 投票融合
                    if local_results:
                        ensemble_output, consistency = self.aggregator.ensemble_vote(
                            local_results
                        )
                        results[f'{func_type.value}_ensemble'] = {
                            'output': ensemble_output,
                            'consistency': float(consistency),
                            'n_participants': len(local_results),
                            'individual_results': local_results
                        }

        self._log_event('orchestration_completed', {
            'strategy': coordination_strategy,
            'n_functions': len(complex_request),
            'n_results': len(results),
            'agents_involved': [r.agent_id for r in all_agent_results]
        })

        return results

    # =========================================================================
    # 系统监控
    # =========================================================================
    def get_system_status(self) -> Dict[str, Any]:
        """获取数字化电力系统全景状态"""
        agent_list = self.registry.list_all()
        func_coverage = self.registry.function_coverage

        return {
            'system_id': self.system_id,
            'name': self.name,
            'total_agents': self.registry.agent_count,
            'function_coverage': [fc.value for fc in func_coverage],
            'uptime_hours': (time.time() - self._created_at) / 3600,
            'total_executions': sum(a._execution_count for a in
                                     self.registry._agents.values()),
            'agents': agent_list,
            'execution_log_tail': self._execution_log[-20:]  # 最近20条
        }

    def print_status(self):
        """打印系统状态摘要"""
        status = self.get_system_status()
        print(f"\n{'='*60}")
        print(f"  {status['name']} — 系统状态")
        print(f"  System ID: {status['system_id']}")
        print(f"  Uptime: {status['uptime_hours']:.1f}h")
        print(f"{'='*60}")
        print(f"  已注册智能体: {status['total_agents']}")
        print(f"  功能覆盖: {', '.join(status['function_coverage'])}")
        print(f"  累计执行次数: {status['total_executions']}")
        print(f"{'='*60}")
        if status['agents']:
            print(f"\n  智能体列表:")
            for a in status['agents']:
                print(f"    [{a['function_type']}] {a['agent_id']}")
                print(f"      模型: {a['model_type']}, "
                      f"执行: {a['execution_count']}次, "
                      f"平均耗时: {a['avg_execution_time_ms']:.1f}ms")
        print(f"{'='*60}\n")

    def _log_event(self, event_type: str, data: Dict[str, Any]):
        """记录系统事件"""
        self._execution_log.append({
            'timestamp': time.time(),
            'event': event_type,
            **data
        })
        # 限制日志长度
        if len(self._execution_log) > 10000:
            self._execution_log = self._execution_log[-5000:]
