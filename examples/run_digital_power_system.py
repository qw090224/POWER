#!/usr/bin/env python3
"""
CN119691945B 专利完整演示 — 基于多功能智能体的数字化电力系统构建

运行: python examples/run_digital_power_system.py

演示流程完整对应专利四个步骤:
Step 1: 从电力数据中提取生产要素向量 (特征提取)
Step 2: 基于功能需求构建目标向量 + 确定关键控制因子
Step 3: 学习映射函数构建功能性算子 → 封装为智能体
Step 4: 将多个智能体集成到数字化电力系统中协同工作
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import time
from typing import Dict

from digital_power_system.data.generator import PowerSystemDataGenerator
from digital_power_system.data.preprocessor import DataPreprocessor
from digital_power_system.core.feature_extractor import FeatureExtractor
from digital_power_system.core.target_builder import TargetBuilder
from digital_power_system.core.functional_operator import FunctionalOperatorLearner
from digital_power_system.core.agent import (
    PowerIntelligentAgent, AgentFactory
)
from digital_power_system.core.orchestrator import DigitalPowerSystem
from digital_power_system.core.data_models import (
    PowerFunctionType, AgentConfig, TargetDataVector
)
from digital_power_system.utils.metrics import comprehensive_report
from digital_power_system.utils.visualization import (
    plot_power_curve, plot_feature_importance, plot_agent_results
)


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_section(title: str):
    print(f"\n{'#'*70}")
    print(f"#  {title}")
    print(f"{'#'*70}")


def main():
    print_section("CN119691945B — 基于多功能智能体的数字化电力系统构建")
    print("  Inventor: 陈伟 | Applicant: 华电环球（北京）贸易发展有限公司")
    print(f"  Patent No: CN119691945B (Granted 2025-07-04)")

    # =========================================================================
    # Step 0: 数据准备 — 生成多机组电力系统运行数据
    # =========================================================================
    print_section("Step 0: 数据准备 — 生成电力系统运行数据（200+参数）")

    generator = PowerSystemDataGenerator(seed=42)
    plants, grid, env = generator.generate_multi_unit_dashboard(
        n_units=5, n_samples=2000
    )

    print(f"  生成 {len(plants)} 台机组数据:")
    for p in plants:
        print(f"    {p.unit_id}: {p.unit_type}, {p.capacity_mw}MW, "
              f"{len(p.active_power)} samples")
    print(f"  电网数据: {len(grid.line_loading)} samples, "
          f"area={grid.area_id}")

    # 可视化第一台机组
    plot_power_curve(plants[0],
                     save_path=os.path.join(OUTPUT_DIR, 'power_curve.png'))

    # =========================================================================
    # Step 1: 特征提取 — 从电力数据提取生产要素向量（专利步骤1）
    # =========================================================================
    print_section("Step 1: 特征提取 — 生产要素数据向量化（专利步骤1）")

    extractor = FeatureExtractor()

    # 提取电厂特征
    plant_features_list = []
    for plant in plants:
        pf = extractor.extract_power_plant_features(plant)
        plant_features_list.append(pf)
        print(f"  {plant.unit_id}: 提取 {pf.vector.dimension} 维特征")

    # 提取电网特征
    grid_features = extractor.extract_grid_features(grid)
    print(f"  电网侧: 提取 {grid_features.vector.dimension} 维特征")

    # 提取环境特征
    env_features = extractor.extract_environmental_features(env)
    print(f"  环境: 提取 {env_features.vector.dimension} 维特征")

    # 构建统一生产要素向量（核心创新：数据向量化）
    combined_pf = extractor.build_production_factor_vector(
        plant_features_list[0], grid_features, env_features
    )
    print(f"\n  统一生产要素向量维度: {combined_pf.dimension}")
    print(f"  前10个特征: {combined_pf.dimension_labels[:10]}")

    # 提取控制生产要素
    control_factors = extractor.extract_control_factors(plants[0], grid)
    print(f"  控制生产要素: {control_factors.control_names}")

    # =========================================================================
    # Step 2: 目标构建 — 构建目标向量 + 确定关键控制因子（专利步骤2）
    # =========================================================================
    print_section("Step 2: 目标构建与关键因子选择（专利步骤2）")

    builder = TargetBuilder()

    # 为负荷预测功能构建目标向量
    load_target = builder.construct_target_vector(
        PowerFunctionType.LOAD_FORECASTING,
        requirements={
            'horizon_hours': 24,
            'granularity_min': 15,
            'confidence_level': 0.95,
            'peak_load_mw': 1200,
            'valley_load_mw': 500,
        }
    )
    print(f"  负荷预测目标向量: {load_target.target_labels}")
    print(f"  目标值: {load_target.values}")

    # 为优化调度功能构建目标向量
    dispatch_target = builder.construct_target_vector(
        PowerFunctionType.DISPATCH_OPTIMIZATION,
        requirements={
            'cost_weight': 0.4,
            'emission_weight': 0.3,
            'reliability_weight': 0.3,
            'time_window_hours': 1,
            'n_generators': 5,
        }
    )
    print(f"  优化调度目标向量: {dispatch_target.target_labels}")

    # 为故障诊断功能构建目标向量
    fault_target = builder.construct_target_vector(
        PowerFunctionType.FAULT_DIAGNOSIS,
        requirements={
            'equipment_type': 'generator',
            'fault_type': 'overheat',
            'anomaly_threshold': 3.0,
            'diagnosis_depth': 3,
        }
    )
    print(f"  故障诊断目标向量: {fault_target.target_labels}")

    # 确定关键控制生产要素
    historical_data = np.random.randn(500, combined_pf.dimension)
    key_factors = builder.determine_key_factors(
        load_target, combined_pf, historical_data
    )
    print(f"\n  负荷预测关键控制因子 (领域知识法): {key_factors[:8]}...")

    # =========================================================================
    # Step 3: 学习功能性算子 → 构建智能体（专利步骤3）
    # =========================================================================
    print_section("Step 3: AI学习映射函数 → 构建智能体（专利步骤3）")

    # 构造训练数据 (模拟)
    n_train = 1000
    np.random.seed(42)
    X_train = np.random.randn(n_train, combined_pf.dimension)
    y_train_load = (0.5 * np.sin(2 * np.pi * np.arange(n_train) / 24)
                     + 0.3 * X_train[:, 0]
                     + 0.1 * np.random.randn(n_train))
    y_train_dispatch = (X_train[:, :5].sum(axis=1) * 0.2
                         + 0.05 * np.random.randn(n_train))
    y_train_fault = (np.abs(X_train[:, 10:15]).sum(axis=1) * 0.3
                      + 0.02 * np.random.randn(n_train))

    # ---- 构建负荷预测智能体 ----
    print("\n  [1/3] 训练负荷预测功能性算子...")
    load_learner = FunctionalOperatorLearner(
        model_type='gradient_boosting',
        model_kwargs={'n_estimators': 100, 'max_depth': 5}
    )
    load_operator = load_learner.learn_mapping(
        X_train, y_train_load,
        function_type=PowerFunctionType.LOAD_FORECASTING,
        feature_labels=combined_pf.dimension_labels
    )

    load_agent = AgentFactory.create_load_forecasting_agent(
        load_operator, key_factors=key_factors[:15]
    )
    print(f"    Agent: {load_agent.agent_id}")
    print(f"    Train R2: {load_operator.training_metrics.get('train_r2', 'N/A'):.4f}")
    print(f"    Val R2:   {load_operator.training_metrics.get('val_r2', 'N/A'):.4f}")

    # ---- 构建优化调度智能体 ----
    print("\n  [2/3] 训练优化调度功能性算子...")
    dispatch_learner = FunctionalOperatorLearner(
        model_type='gradient_boosting',
        model_kwargs={'n_estimators': 100, 'max_depth': 5}
    )
    dispatch_operator = dispatch_learner.learn_mapping(
        X_train, y_train_dispatch,
        function_type=PowerFunctionType.DISPATCH_OPTIMIZATION,
        feature_labels=combined_pf.dimension_labels
    )

    dispatch_agent = AgentFactory.create_dispatch_optimization_agent(
        dispatch_operator, key_factors=key_factors[:15]
    )
    print(f"    Agent: {dispatch_agent.agent_id}")
    print(f"    Train R2: {dispatch_operator.training_metrics.get('train_r2', 'N/A'):.4f}")

    # ---- 构建故障诊断智能体 ----
    print("\n  [3/3] 训练故障诊断功能性算子...")
    fault_learner = FunctionalOperatorLearner(
        model_type='random_forest',
        model_kwargs={'n_estimators': 100, 'max_depth': 8}
    )
    fault_operator = fault_learner.learn_mapping(
        X_train, y_train_fault,
        function_type=PowerFunctionType.FAULT_DIAGNOSIS,
        feature_labels=combined_pf.dimension_labels
    )

    fault_agent = AgentFactory.create_fault_diagnosis_agent(
        fault_operator, key_factors=key_factors[:15]
    )
    print(f"    Agent: {fault_agent.agent_id}")
    print(f"    Train R2: {fault_operator.training_metrics.get('train_r2', 'N/A'):.4f}")

    # 特征重要性可视化
    if load_operator.feature_importance:
        plot_feature_importance(
            load_operator.feature_importance,
            top_n=15,
            title="Load Forecasting — Key Production Factors",
            save_path=os.path.join(OUTPUT_DIR, 'key_factors.png')
        )

    # =========================================================================
    # Step 4: 系统集成 — 多智能体协同（专利步骤4）
    # =========================================================================
    print_section("Step 4: 数字化电力系统集成与协同（专利步骤4）")

    # 创建数字化电力系统
    dps = DigitalPowerSystem(name="华电数字化电力系统")

    # 注册所有智能体
    dps.register_agents([load_agent, dispatch_agent, fault_agent])
    print(f"  已注册 {dps.registry.agent_count} 个智能体")
    print(f"  功能覆盖: {[f.value for f in dps.registry.function_coverage]}")

    # ---- 4.1 单智能体调度 ----
    print("\n  --- 单智能体调度示例 ---")

    # 负荷预测
    load_result = dps.dispatch(load_target, function_type=PowerFunctionType.LOAD_FORECASTING)
    if load_result:
        print(f"  [负荷预测] {load_result}")
        print(f"    输出维度: {len(load_result.output)}")
        print(f"    置信度: {load_result.confidence:.2%}")

    # 优化调度
    dispatch_result = dps.dispatch(dispatch_target,
                                    function_type=PowerFunctionType.DISPATCH_OPTIMIZATION)
    if dispatch_result:
        print(f"  [优化调度] 置信度: {dispatch_result.confidence:.2%}, "
              f"耗时: {dispatch_result.execution_time_ms:.1f}ms")

    # 故障诊断
    fault_result = dps.dispatch(fault_target,
                                 function_type=PowerFunctionType.FAULT_DIAGNOSIS)
    if fault_result:
        print(f"  [故障诊断] 置信度: {fault_result.confidence:.2%}")

    # ---- 4.2 多智能体协同编排 ----
    print("\n  --- 多智能体协同编排示例 ---")

    complex_request = {
        'load_forecast': load_target,
        'dispatch_optimization': dispatch_target,
        'fault_check': fault_target,
    }
    orchestration_result = dps.orchestrate(
        complex_request, coordination_strategy='parallel'
    )

    for func_name, result in orchestration_result.items():
        if hasattr(result, 'agent_id'):
            print(f"    [{func_name}] agent={result.agent_id[-8:]}, "
                  f"confidence={result.confidence:.2%}")

    # ---- 4.3 在线反馈学习 ----
    print("\n  --- 在线反馈学习 ---")
    actual_outcome = y_train_load[-1]  # 模拟实际运行结果
    feedback = load_agent.learn_from_feedback(
        load_target,
        actual_outcome=np.array([actual_outcome]),
        predicted=load_result.output if load_result else np.array([0])
    )
    print(f"    反馈误差: {feedback['feedback_error']:.6f}")
    print(f"    缓冲区大小: {feedback['buffer_size']}")

    # =========================================================================
    # Summary
    # =========================================================================
    print_section("系统全景状态")
    dps.print_status()

    # 智能体结果可视化
    all_results = [r for r in [load_result, dispatch_result, fault_result] if r]
    if all_results:
        plot_agent_results(all_results,
                           save_path=os.path.join(OUTPUT_DIR, 'agent_results.png'))

    print("\n" + "="*70)
    print("  CN119691945B 专利 Python 实现演示完成")
    print(f"  输出文件: {OUTPUT_DIR}")
    print("="*70)
    print("\n  系统架构总结:")
    print("    1. 生产要素向量化: 200+参数 → 统一数字特征向量")
    print("    2. 目标向量构建: 电力功能需求 → 可计算的目标表示")
    print("    3. 功能性算子学习: AI算法 → 目标到控制的映射函数")
    print("    4. 多功能智能体: 功能性算子 → 独立的电力功能实现单元")
    print("    5. 数字化电力系统: 多智能体协同 → 完整的数字电力平台")
    print("\n  专利核心创新: '生产要素数据向量化'理论体系")
    print("    — 将煤耗、光照、风速等200余项复杂参数转化为")
    print("      可计算的数字特征，构建AI驱动的智能调度中枢")


if __name__ == '__main__':
    main()
