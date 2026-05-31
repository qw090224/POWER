#!/usr/bin/env python3
"""Comprehensive test suite for CN119691945B implementation"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import unittest
import numpy as np
import tempfile
import shutil
import warnings
warnings.filterwarnings('ignore')


class TestDataGenerator(unittest.TestCase):
    """Test power system data generation"""

    def setUp(self):
        from digital_power_system.data.generator import PowerSystemDataGenerator
        self.gen = PowerSystemDataGenerator(seed=123)

    def test_thermal_plant_data(self):
        plant = self.gen.generate_power_plant_data(
            "UNIT_001", n_samples=500, unit_type="thermal", capacity_mw=600
        )
        self.assertEqual(plant.unit_id, "UNIT_001")
        self.assertEqual(len(plant.active_power), 500)
        self.assertIsNotNone(plant.main_steam_temp)
        self.assertIsNotNone(plant.coal_consumption)
        self.assertIsNotNone(plant.so2_emission)

    def test_solar_plant_data(self):
        plant = self.gen.generate_power_plant_data(
            "UNIT_SOLAR", n_samples=500, unit_type="solar", capacity_mw=100
        )
        self.assertIsNotNone(plant.solar_irradiance)

    def test_wind_plant_data(self):
        plant = self.gen.generate_power_plant_data(
            "UNIT_WIND", n_samples=500, unit_type="wind", capacity_mw=200
        )
        self.assertIsNotNone(plant.wind_speed)

    def test_grid_data(self):
        grid = self.gen.generate_grid_data(n_samples=500, n_buses=3)
        self.assertEqual(len(grid.line_active_flow), 500)
        self.assertIsNotNone(grid.system_frequency)

    def test_environmental_data(self):
        env = self.gen.generate_environmental_data(n_samples=500, season="summer")
        self.assertGreater(np.mean(env.ambient_temp), 20)

    def test_multi_unit_dashboard(self):
        plants, grid, env = self.gen.generate_multi_unit_dashboard(n_units=5, n_samples=300)
        self.assertEqual(len(plants), 5)
        self.assertIsNotNone(grid)
        self.assertIsNotNone(env)

    def test_anomalies(self):
        plant_normal = self.gen.generate_power_plant_data("U1", n_samples=500, add_anomalies=False)
        plant_anom = self.gen.generate_power_plant_data("U2", n_samples=500, add_anomalies=True, anomaly_ratio=0.05)
        self.assertNotEqual(np.std(plant_normal.active_power),
                           np.std(plant_anom.active_power))


class TestDataPreprocessor(unittest.TestCase):
    """Test data preprocessing"""

    def setUp(self):
        from digital_power_system.data.preprocessor import DataPreprocessor
        self.pp = DataPreprocessor(scaler_type="standard")

    def test_clean_timeseries(self):
        data = np.array([1.0, 2.0, np.nan, 4.0, 100.0])  # 100 is outlier
        cleaned = self.pp.clean_timeseries(data, max_nan_ratio=0.3)
        self.assertEqual(len(cleaned), 5)
        self.assertFalse(np.isnan(cleaned).any())

    def test_normalize(self):
        X = np.random.randn(100, 3)
        X_norm = self.pp.normalize(X, fit=True)
        self.assertAlmostEqual(np.mean(X_norm, axis=0)[0], 0, places=5)
        self.assertAlmostEqual(np.std(X_norm, axis=0)[0], 1, places=5)

    def test_sliding_window(self):
        data = np.arange(100)
        windows = self.pp.sliding_window(data, window_size=10, stride=5)
        self.assertEqual(windows.shape[0], 19)
        self.assertEqual(windows.shape[1], 10)


class TestFeatureExtractor(unittest.TestCase):
    """Test Step 1: Feature extraction"""

    def setUp(self):
        from digital_power_system.data.generator import PowerSystemDataGenerator
        from digital_power_system.core.feature_extractor import FeatureExtractor

        self.gen = PowerSystemDataGenerator(seed=42)
        self.extractor = FeatureExtractor()
        self.plant = self.gen.generate_power_plant_data(
            "UNIT_001", n_samples=500, unit_type="thermal", capacity_mw=600
        )
        self.grid = self.gen.generate_grid_data(n_samples=500)
        self.env = self.gen.generate_environmental_data(n_samples=500)

    def test_extract_statistical_features(self):
        arr = np.random.randn(100)
        feats = self.extractor.extract_statistical_features(arr, prefix="test")
        self.assertIn("test_mean", feats)
        self.assertIn("test_std", feats)
        self.assertIn("test_min", feats)

    def test_extract_power_plant_features(self):
        pf = self.extractor.extract_power_plant_features(self.plant)
        self.assertGreater(pf.vector.dimension, 10)
        self.assertGreater(len(pf.feature_names), 10)

    def test_extract_grid_features(self):
        gf = self.extractor.extract_grid_features(self.grid)
        self.assertGreater(gf.vector.dimension, 5)

    def test_extract_environmental_features(self):
        ef = self.extractor.extract_environmental_features(self.env)
        self.assertGreater(ef.vector.dimension, 5)

    def test_extract_control_factors(self):
        cf = self.extractor.extract_control_factors(self.plant, self.grid)
        self.assertIn("gen_setpoint_pu", cf.control_names)
        self.assertIsNotNone(cf.bounds.get("gen_setpoint_pu"))

    def test_build_production_factor_vector(self):
        pf = self.extractor.extract_power_plant_features(self.plant)
        gf = self.extractor.extract_grid_features(self.grid)
        ef = self.extractor.extract_environmental_features(self.env)
        combined = self.extractor.build_production_factor_vector(pf, gf, ef)
        self.assertEqual(combined.dimension,
                         pf.vector.dimension + gf.vector.dimension + ef.vector.dimension)


class TestTargetBuilder(unittest.TestCase):
    """Test Step 2: Target vector construction and key factor selection"""

    def setUp(self):
        from digital_power_system.core.target_builder import TargetBuilder, KeyFactorSelector
        self.builder = TargetBuilder()
        self.selector = KeyFactorSelector(top_k=10)

    def test_construct_load_forecast_target(self):
        from digital_power_system.core.data_models import PowerFunctionType
        target = self.builder.construct_target_vector(
            PowerFunctionType.LOAD_FORECASTING,
            {'horizon_hours': 48, 'granularity_min': 5}
        )
        self.assertEqual(target.function_type, PowerFunctionType.LOAD_FORECASTING)
        self.assertIn('horizon', target.target_labels)

    def test_construct_fault_diagnosis_target(self):
        from digital_power_system.core.data_models import PowerFunctionType
        target = self.builder.construct_target_vector(
            PowerFunctionType.FAULT_DIAGNOSIS,
            {'equipment_type': 'transformer', 'anomaly_threshold': 2.5}
        )
        self.assertEqual(target.function_type, PowerFunctionType.FAULT_DIAGNOSIS)

    def test_construct_dispatch_target(self):
        from digital_power_system.core.data_models import PowerFunctionType
        target = self.builder.construct_target_vector(
            PowerFunctionType.DISPATCH_OPTIMIZATION,
            {'cost_weight': 0.5, 'n_generators': 3}
        )
        self.assertAlmostEqual(target.values[0], 0.5)

    def test_all_function_types(self):
        from digital_power_system.core.data_models import PowerFunctionType
        for func_type in PowerFunctionType:
            if func_type == PowerFunctionType.RELAY_PROTECTION:
                continue  # not yet implemented
            target = self.builder.construct_target_vector(func_type, {})
            self.assertEqual(target.function_type, func_type)

    def test_key_factor_selection(self):
        np.random.seed(42)
        X = np.random.randn(200, 30)
        y = X[:, 0] * 0.8 + X[:, 1] * 0.5 + np.random.randn(200) * 0.1
        labels = [f"F{i}" for i in range(30)]

        ensemble = self.selector.ensemble_selection(X, y, labels)
        selected = self.selector.select_top_factors(ensemble, min_consensus=2)

        self.assertGreater(len(selected), 0)
        # F0 and F1 should be in top factors
        self.assertTrue(any('F0' in s for s in selected[:5]) or
                       any('F1' in s for s in selected[:5]))

    def test_pearson_selection(self):
        X = np.random.randn(200, 10)
        y = X[:, 0] * 0.9 + np.random.randn(200) * 0.1
        labels = [f"F{i}" for i in range(10)]
        results = self.selector.pearson_selection(X, y, labels)
        self.assertGreater(results[0][1], 0.5)


class TestFunctionalOperator(unittest.TestCase):
    """Test Step 3: Functional operator learning"""

    def setUp(self):
        from digital_power_system.core.data_models import PowerFunctionType
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        self.function_type = PowerFunctionType.LOAD_FORECASTING

        np.random.seed(42)
        self.X = np.random.randn(500, 20)
        self.y = self.X[:, 0] * 0.7 + self.X[:, 1] * 0.3 + np.random.randn(500) * 0.1
        self.labels = [f"feature_{i}" for i in range(20)]

    def test_learn_gradient_boosting(self):
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        learner = FunctionalOperatorLearner(model_type='gradient_boosting')
        operator = learner.learn_mapping(
            self.X, self.y, self.function_type, self.labels
        )
        self.assertEqual(operator.function_type, self.function_type)
        self.assertEqual(operator.model_type, 'gradient_boosting')
        self.assertIn('train_r2', operator.training_metrics)
        self.assertGreater(operator.training_metrics.get('val_r2', -1), 0.5)

    def test_learn_random_forest(self):
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        learner = FunctionalOperatorLearner(model_type='random_forest')
        operator = learner.learn_mapping(
            self.X, self.y, self.function_type, self.labels
        )
        self.assertEqual(operator.model_type, 'random_forest')
        self.assertGreater(operator.training_metrics.get('val_r2', -1), 0.5)

    def test_learn_neural_network(self):
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        learner = FunctionalOperatorLearner(model_type='neural_network')
        operator = learner.learn_mapping(
            self.X, self.y, self.function_type, self.labels
        )
        self.assertIn('train_r2', operator.training_metrics)

    def test_operator_apply(self):
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        learner = FunctionalOperatorLearner(model_type='gradient_boosting')
        operator = learner.learn_mapping(self.X, self.y, self.function_type, self.labels)

        from digital_power_system.core.data_models import TargetDataVector
        target = TargetDataVector(
            function_type=self.function_type,
            values=self.X[0],
            target_labels=self.labels,
        )
        output = operator.apply(target)
        self.assertEqual(len(output), 1)

    def test_get_optimal_model(self):
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        learner = FunctionalOperatorLearner()
        best_op, results = learner.get_optimal_model(
            self.X, self.y, self.function_type,
            candidate_models=['gradient_boosting', 'random_forest']
        )
        self.assertIsNotNone(best_op)
        self.assertEqual(len(results), 2)


class TestAgent(unittest.TestCase):
    """Test Step 3 output: Intelligent agent"""

    def setUp(self):
        from digital_power_system.core.data_models import (
            PowerFunctionType, AgentConfig
        )
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        from digital_power_system.core.agent import PowerIntelligentAgent

        np.random.seed(42)
        X = np.random.randn(500, 20)
        y = X[:, 0] * 0.7 + np.random.randn(500) * 0.1

        learner = FunctionalOperatorLearner(model_type='gradient_boosting')
        self.operator = learner.learn_mapping(
            X, y, PowerFunctionType.LOAD_FORECASTING,
            feature_labels=[f"f{i}" for i in range(20)]
        )

        config = AgentConfig(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            agent_name="Test Agent"
        )
        self.agent = PowerIntelligentAgent(self.operator, config)

    def test_agent_execute(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        target = TargetDataVector(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            values=np.random.randn(20),
            target_labels=[f"f{i}" for i in range(20)]
        )
        result = self.agent.execute(target)
        self.assertTrue(result.success)
        self.assertEqual(result.function_type, PowerFunctionType.LOAD_FORECASTING)
        self.assertGreaterEqual(result.confidence, 0)
        self.assertLessEqual(result.confidence, 1)

    def test_agent_execute_batch(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        targets = [
            TargetDataVector(
                function_type=PowerFunctionType.LOAD_FORECASTING,
                values=np.random.randn(20),
                target_labels=[f"f{i}" for i in range(20)]
            ) for _ in range(5)
        ]
        results = self.agent.execute_batch(targets)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r.success for r in results))

    def test_agent_learn_from_feedback(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        target = TargetDataVector(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            values=np.random.randn(20)
        )
        metrics = self.agent.learn_from_feedback(
            target,
            actual_outcome=np.array([0.5]),
            predicted=np.array([0.55])
        )
        self.assertIn('feedback_error', metrics)
        self.assertEqual(metrics['buffer_size'], 1)

    def test_capability_description(self):
        desc = self.agent.get_capability_description()
        self.assertEqual(desc['function_type'], 'load_forecasting')
        self.assertIn('training_metrics', desc)

    def test_agent_factory(self):
        from digital_power_system.core.agent import AgentFactory
        load_agent = AgentFactory.create_load_forecasting_agent(self.operator)
        self.assertEqual(load_agent.function_type.value, 'load_forecasting')

        fault_agent = AgentFactory.create_fault_diagnosis_agent(self.operator)
        self.assertEqual(fault_agent.function_type.value, 'fault_diagnosis')

        dispatch_agent = AgentFactory.create_dispatch_optimization_agent(self.operator)
        self.assertEqual(dispatch_agent.function_type.value, 'dispatch_optimization')


class TestOrchestrator(unittest.TestCase):
    """Test Step 4: System orchestration"""

    def setUp(self):
        from digital_power_system.core.data_models import (
            PowerFunctionType, AgentConfig
        )
        from digital_power_system.core.functional_operator import FunctionalOperatorLearner
        from digital_power_system.core.agent import AgentFactory
        from digital_power_system.core.orchestrator import DigitalPowerSystem

        np.random.seed(42)
        X = np.random.randn(500, 20)
        y_load = X[:, 0] * 0.7 + np.random.randn(500) * 0.1
        y_dispatch = X[:, 1:6].sum(axis=1) * 0.2 + np.random.randn(500) * 0.1
        y_fault = X[:, 10:15].sum(axis=1) * 0.3 + np.random.randn(500) * 0.1

        labels = [f"f{i}" for i in range(20)]

        load_learner = FunctionalOperatorLearner(model_type='gradient_boosting')
        self.load_op = load_learner.learn_mapping(
            X, y_load, PowerFunctionType.LOAD_FORECASTING, feature_labels=labels
        )

        dispatch_learner = FunctionalOperatorLearner(model_type='random_forest')
        self.dispatch_op = dispatch_learner.learn_mapping(
            X, y_dispatch, PowerFunctionType.DISPATCH_OPTIMIZATION, feature_labels=labels
        )

        fault_learner = FunctionalOperatorLearner(model_type='gradient_boosting')
        self.fault_op = fault_learner.learn_mapping(
            X, y_fault, PowerFunctionType.FAULT_DIAGNOSIS, feature_labels=labels
        )

        self.load_agent = AgentFactory.create_load_forecasting_agent(self.load_op)
        self.dispatch_agent = AgentFactory.create_dispatch_optimization_agent(self.dispatch_op)
        self.fault_agent = AgentFactory.create_fault_diagnosis_agent(self.fault_op)

        self.dps = DigitalPowerSystem(name="Test System")

    def test_register_agent(self):
        agent_id = self.dps.register_agent(self.load_agent)
        self.assertEqual(self.dps.registry.agent_count, 1)
        self.assertIsNotNone(self.dps.registry.get_agent(agent_id))

    def test_register_multiple_agents(self):
        ids = self.dps.register_agents([
            self.load_agent, self.dispatch_agent, self.fault_agent
        ])
        self.assertEqual(len(ids), 3)
        self.assertEqual(self.dps.registry.agent_count, 3)

    def test_unregister_agent(self):
        agent_id = self.dps.register_agent(self.load_agent)
        success = self.dps.unregister_agent(agent_id)
        self.assertTrue(success)
        self.assertEqual(self.dps.registry.agent_count, 0)

    def test_dispatch(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        self.dps.register_agent(self.load_agent)

        target = TargetDataVector(
            function_type=PowerFunctionType.LOAD_FORECASTING,
            values=np.random.randn(20)
        )
        result = self.dps.dispatch(target, function_type=PowerFunctionType.LOAD_FORECASTING)
        self.assertIsNotNone(result)
        self.assertTrue(result.success)

    def test_orchestrate_parallel(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        self.dps.register_agents([
            self.load_agent, self.dispatch_agent, self.fault_agent
        ])

        complex_request = {
            'load': TargetDataVector(
                function_type=PowerFunctionType.LOAD_FORECASTING,
                values=np.random.randn(20)
            ),
            'dispatch': TargetDataVector(
                function_type=PowerFunctionType.DISPATCH_OPTIMIZATION,
                values=np.random.randn(20)
            ),
        }

        result = self.dps.orchestrate(complex_request, coordination_strategy='parallel')
        self.assertIn('load', result)
        self.assertIn('dispatch', result)

    def test_orchestrate_sequential(self):
        from digital_power_system.core.data_models import TargetDataVector, PowerFunctionType
        self.dps.register_agents([self.load_agent, self.dispatch_agent])

        complex_request = {
            'load': TargetDataVector(
                function_type=PowerFunctionType.LOAD_FORECASTING,
                values=np.random.randn(20)
            ),
            'dispatch': TargetDataVector(
                function_type=PowerFunctionType.DISPATCH_OPTIMIZATION,
                values=np.random.randn(20)
            ),
        }

        result = self.dps.orchestrate(complex_request, coordination_strategy='sequential')
        self.assertIn('load', result)
        self.assertIn('dispatch', result)

    def test_system_status(self):
        self.dps.register_agents([self.load_agent, self.fault_agent])
        status = self.dps.get_system_status()
        self.assertEqual(status['total_agents'], 2)
        self.assertIn('load_forecasting', status['function_coverage'])

    def test_get_by_function(self):
        self.dps.register_agents([
            self.load_agent, self.dispatch_agent, self.fault_agent
        ])
        from digital_power_system.core.data_models import PowerFunctionType
        agents = self.dps.registry.get_by_function(PowerFunctionType.LOAD_FORECASTING)
        self.assertEqual(len(agents), 1)


class TestMetrics(unittest.TestCase):
    """Test utility metrics"""

    def test_comprehensive_report(self):
        from digital_power_system.utils.metrics import comprehensive_report
        y_true = np.array([1, 2, 3, 4, 5], dtype=float)
        y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1], dtype=float)

        report = comprehensive_report(y_true, y_pred)
        self.assertIn('rmse', report)
        self.assertIn('mape', report)
        self.assertIn('r2', report)
        self.assertGreater(report['r2'], 0.9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
