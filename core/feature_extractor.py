"""
特征提取引擎 — 对应专利步骤1:
"从电厂侧的电力数据中提取特征生产要素数据，从电网侧的电力数据中提取控制生产要素数据"

将SCADA/PMU/EMS原始数据转化为生产要素向量，实现"生产要素数据向量化"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats, signal, fft
from scipy.fft import fftfreq

from digital_power_system.core.data_models import (
    PowerPlantData, GridData, EnvironmentalData,
    ProductionFactorVector, FeatureProductionFactor, ControlProductionFactor
)


class FeatureExtractor:
    """生产要素提取器 — 专利步骤1的实现

    采用多维度特征提取方法:
    - 统计特征: 均值、方差、偏度、峰度、百分位数
    - 频域特征: FFT频谱、功率谱密度、小波分解
    - 领域特征: 效率比、损耗因子、利用率、稳定性指标
    """

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            'n_fft_components': 10,
            'n_wavelet_levels': 3,
            'include_frequency_domain': True,
            'include_nonlinear_features': True,
            'include_temporal_features': True,
        }

    # =========================================================================
    # 统计特征提取
    # =========================================================================
    @staticmethod
    def extract_statistical_features(arr: np.ndarray, prefix: str = "") -> Dict[str, float]:
        """提取时间序列统计特征"""
        arr = np.asarray(arr, dtype=float)
        arr_clean = arr[~np.isnan(arr) & ~np.isinf(arr)]
        if len(arr_clean) == 0:
            return {}

        features = {}
        prefix = f"{prefix}_" if prefix else ""

        features[f"{prefix}mean"] = float(np.mean(arr_clean))
        features[f"{prefix}std"] = float(np.std(arr_clean))
        features[f"{prefix}min"] = float(np.min(arr_clean))
        features[f"{prefix}max"] = float(np.max(arr_clean))
        features[f"{prefix}range"] = features[f"{prefix}max"] - features[f"{prefix}min"]
        features[f"{prefix}median"] = float(np.median(arr_clean))

        # 偏度和峰度
        if len(arr_clean) > 3:
            features[f"{prefix}skewness"] = float(stats.skew(arr_clean))
            features[f"{prefix}kurtosis"] = float(stats.kurtosis(arr_clean))

        # 百分位数
        for p in [5, 10, 25, 50, 75, 90, 95]:
            features[f"{prefix}p{p}"] = float(np.percentile(arr_clean, p))

        # 变异系数
        mean = features[f"{prefix}mean"]
        if abs(mean) > 1e-10:
            features[f"{prefix}cv"] = features[f"{prefix}std"] / abs(mean)

        return features

    @staticmethod
    def extract_temporal_features(arr: np.ndarray, prefix: str = "",
                                   sampling_rate: float = 1.0) -> Dict[str, float]:
        """提取时序动态特征"""
        arr = np.asarray(arr, dtype=float)
        features = {}
        prefix = f"{prefix}_" if prefix else ""

        if len(arr) < 2:
            return features

        # 一阶差分统计
        diff = np.diff(arr)
        features[f"{prefix}diff_mean"] = float(np.mean(diff))
        features[f"{prefix}diff_std"] = float(np.std(diff))
        features[f"{prefix}diff_abs_max"] = float(np.max(np.abs(diff)))

        # 变化率
        if len(arr) > 10:
            features[f"{prefix}trend_slope"] = float(
                np.polyfit(np.arange(len(arr)), arr, 1)[0]
            )

        # 零交叉率
        zero_crossings = np.sum(np.diff(np.signbit(arr - np.mean(arr))))
        features[f"{prefix}zero_crossing_rate"] = float(
            zero_crossings / (len(arr) - 1)
        )

        # Hurst指数 (简化R/S法)
        if len(arr) > 50:
            try:
                lags = range(2, min(20, len(arr) // 2))
                rs_values = []
                for lag in lags:
                    segments = len(arr) // lag
                    if segments < 2:
                        break
                    rs = []
                    for j in range(segments):
                        chunk = arr[j*lag:(j+1)*lag]
                        if len(chunk) < 2:
                            continue
                        mean = np.mean(chunk)
                        deviations = np.cumsum(chunk - mean)
                        r = np.max(deviations) - np.min(deviations)
                        s = np.std(chunk)
                        if s > 1e-10:
                            rs.append(r / s)
                    if rs:
                        rs_values.append(np.mean(rs))
                if len(rs_values) >= 2:
                    hurst = np.polyfit(np.log(list(lags)[:len(rs_values)]),
                                       np.log(rs_values), 1)[0]
                    features[f"{prefix}hurst_exponent"] = float(hurst)
            except Exception:
                pass

        return features

    # =========================================================================
    # 频域特征提取
    # =========================================================================
    def extract_frequency_features(self, arr: np.ndarray, prefix: str = "",
                                    sampling_rate: float = 1.0) -> Dict[str, float]:
        """提取频域特征（FFT/功率谱）"""
        arr = np.asarray(arr, dtype=float)
        features = {}
        prefix = f"{prefix}_" if prefix else ""

        if len(arr) < 4:
            return features

        n = len(arr)
        freq = fftfreq(n, d=1.0 / sampling_rate)[:n//2]

        # FFT
        spectrum = np.abs(fft.fft(arr))[:n//2]

        # 频谱统计
        if spectrum.sum() > 0:
            features[f"{prefix}spectral_centroid"] = float(
                np.sum(freq * spectrum) / np.sum(spectrum)
            )
            features[f"{prefix}spectral_energy"] = float(np.sum(spectrum**2))
            features[f"{prefix}dc_component"] = float(spectrum[0])

            # 峰值频率
            peak_idx = np.argmax(spectrum[1:]) + 1 if len(spectrum) > 1 else 0
            features[f"{prefix}peak_frequency"] = float(freq[peak_idx])

            # 频带能量分布
            if len(freq) > 4:
                low_band = spectrum[freq < np.percentile(freq, 33)]
                mid_band = spectrum[(freq >= np.percentile(freq, 33)) &
                                     (freq < np.percentile(freq, 67))]
                high_band = spectrum[freq >= np.percentile(freq, 67)]
                features[f"{prefix}low_freq_energy_ratio"] = float(
                    np.sum(low_band) / (np.sum(spectrum) + 1e-10))
                features[f"{prefix}mid_freq_energy_ratio"] = float(
                    np.sum(mid_band) / (np.sum(spectrum) + 1e-10))
                features[f"{prefix}high_freq_energy_ratio"] = float(
                    np.sum(high_band) / (np.sum(spectrum) + 1e-10))

        return features

    # =========================================================================
    # 领域特征提取
    # =========================================================================
    def extract_domain_features(self, plant: PowerPlantData) -> Dict[str, float]:
        """提取电力领域特定特征"""
        features = {}

        # 机组效率
        if plant.coal_consumption is not None:
            features["heat_rate"] = float(np.mean(plant.coal_consumption))
            # 热耗率趋势（0=稳定, 正=恶化）
            features["heat_rate_trend"] = float(np.polyfit(
                np.arange(len(plant.coal_consumption)), plant.coal_consumption, 1)[0]
            ) if len(plant.coal_consumption) > 10 else 0.0

        if plant.active_power is not None and plant.capacity_mw > 0:
            # 负荷率
            features["load_factor"] = float(
                np.mean(plant.active_power) / plant.capacity_mw
            )
            features["load_factor_std"] = float(
                np.std(plant.active_power) / plant.capacity_mw
            )

        # 功率因数统计
        if plant.power_factor is not None:
            pf = plant.power_factor[~np.isnan(plant.power_factor)]
            if len(pf) > 0:
                features["avg_power_factor"] = float(np.mean(pf))
                features["lagging_pf_ratio"] = float(np.mean(pf < 0.95))

        # 频率偏差
        if plant.frequency is not None:
            freq_dev = np.abs(plant.frequency - 50.0)
            features["freq_deviation_mean"] = float(np.mean(freq_dev))
            features["freq_deviation_max"] = float(np.max(freq_dev))

        return features

    def extract_grid_domain_features(self, grid: GridData) -> Dict[str, float]:
        """提取电网领域特定特征"""
        features = {}

        # 线路负载率
        if grid.line_loading is not None:
            features["avg_line_loading"] = float(np.mean(grid.line_loading))
            features["overload_ratio"] = float(np.mean(grid.line_loading > 90))
            features["critical_loading_ratio"] = float(np.mean(grid.line_loading > 100))

        # 旋转备用充裕度
        if grid.spinning_reserve is not None and grid.total_load is not None:
            reserve_ratio = grid.spinning_reserve / (grid.total_load + 1e-10)
            features["avg_reserve_ratio"] = float(np.mean(reserve_ratio))
            features["min_reserve_ratio"] = float(np.min(reserve_ratio))

        # 系统频率质量
        if grid.system_frequency is not None:
            features["freq_in_band_ratio"] = float(np.mean(
                np.abs(grid.system_frequency - 50.0) < 0.05
            ))

        # 电压稳定性指标 (L-index简化)
        if grid.bus_voltage_magnitude is not None:
            v_min = np.min(grid.bus_voltage_magnitude)
            v_max = np.max(grid.bus_voltage_magnitude)
            features["voltage_stability_index"] = float((v_max - v_min) / (v_max + 1e-10))

        return features

    # =========================================================================
    # 专利步骤1主流程
    # =========================================================================
    def extract_power_plant_features(self, plant: PowerPlantData) -> FeatureProductionFactor:
        """从电厂侧电力数据中提取特征生产要素（专利步骤1-1）"""
        all_features = {}
        all_labels = []

        # 遍历所有数值时间序列字段
        for field_name in ['active_power', 'reactive_power', 'voltage', 'current',
                            'frequency', 'power_factor']:
            arr = getattr(plant, field_name)
            if arr is None:
                continue

            # 统计特征
            stat_feats = self.extract_statistical_features(arr, prefix=field_name)
            all_features.update(stat_feats)
            all_labels.extend(stat_feats.keys())

            # 时序特征
            temporal_feats = self.extract_temporal_features(arr, prefix=field_name)
            all_features.update(temporal_feats)
            all_labels.extend(temporal_feats.keys())

            # 频域特征
            if self.config['include_frequency_domain']:
                freq_feats = self.extract_frequency_features(arr, prefix=field_name)
                all_features.update(freq_feats)
                all_labels.extend(freq_feats.keys())

        # 热力参数
        for field_name in ['main_steam_temp', 'main_steam_pressure', 'reheat_steam_temp',
                            'feedwater_temp', 'exhaust_temp', 'coal_consumption',
                            'so2_emission', 'nox_emission', 'dust_emission']:
            arr = getattr(plant, field_name)
            if arr is not None:
                stat_feats = self.extract_statistical_features(arr, prefix=field_name)
                all_features.update(stat_feats)
                all_labels.extend(stat_feats.keys())

        # 领域特征
        domain_feats = self.extract_domain_features(plant)
        all_features.update(domain_feats)
        all_labels.extend(domain_feats.keys())

        # 构建向量
        values = np.array([all_features[k] for k in all_labels])

        vector = ProductionFactorVector(
            values=values,
            dimension_labels=all_labels,
            source=f"power_plant:{plant.unit_id}",
            timestamp=None
        )

        return FeatureProductionFactor(
            vector=vector,
            feature_names=all_labels
        )

    def extract_grid_features(self, grid: GridData) -> FeatureProductionFactor:
        """从电网侧电力数据中提取特征（专利步骤1中的电网侧特征）"""
        all_features = {}
        all_labels = []

        for field_name in ['bus_voltage_magnitude', 'bus_voltage_angle',
                            'line_active_flow', 'line_reactive_flow', 'line_loading',
                            'system_frequency', 'spinning_reserve', 'total_load']:
            arr = getattr(grid, field_name)
            if arr is None:
                continue

            stat_feats = self.extract_statistical_features(arr, prefix=f"grid_{field_name}")
            all_features.update(stat_feats)
            all_labels.extend(stat_feats.keys())

        # 电网领域特征
        domain_feats = self.extract_grid_domain_features(grid)
        all_features.update(domain_feats)
        all_labels.extend(domain_feats.keys())

        values = np.array([all_features[k] for k in all_labels])

        vector = ProductionFactorVector(
            values=values,
            dimension_labels=all_labels,
            source=f"grid:{grid.area_id}",
            timestamp=None
        )

        return FeatureProductionFactor(vector=vector, feature_names=all_labels)

    def extract_environmental_features(self, env: EnvironmentalData) -> FeatureProductionFactor:
        """从环境数据中提取特征"""
        all_features = {}
        all_labels = []

        for field_name in ['ambient_temp', 'humidity', 'atmospheric_pressure',
                            'solar_irradiance', 'wind_speed', 'wind_direction', 'cloud_cover']:
            arr = getattr(env, field_name)
            if arr is None:
                continue

            stat_feats = self.extract_statistical_features(arr, prefix=f"env_{field_name}")
            all_features.update(stat_feats)
            all_labels.extend(stat_feats.keys())

        values = np.array([all_features[k] for k in all_labels])

        vector = ProductionFactorVector(
            values=values,
            dimension_labels=all_labels,
            source="environmental",
            timestamp=None
        )

        return FeatureProductionFactor(vector=vector, feature_names=all_labels)

    def extract_control_factors(
        self,
        plant: PowerPlantData,
        grid: GridData
    ) -> ControlProductionFactor:
        """提取控制生产要素（可直接调节的参数）

        对应专利：识别AGC设定、AVR目标、阀门开度等可控参数
        """
        control_features = {}
        control_names = []
        bounds = {}

        # 电厂可控参数 (可调设定值)
        if plant.active_power is not None:
            control_features["gen_setpoint_pu"] = float(
                np.mean(plant.active_power) / (plant.capacity_mw + 1e-10)
            )
            control_names.append("gen_setpoint_pu")
            bounds["gen_setpoint_pu"] = (0.3, 1.05)

        if plant.power_factor is not None:
            control_features["power_factor_setpoint"] = float(np.mean(plant.power_factor))
            control_names.append("power_factor_setpoint")
            bounds["power_factor_setpoint"] = (0.85, 1.0)

        # 电网可控参数
        if grid.bus_voltage_magnitude is not None:
            control_features["voltage_setpoint_pu"] = float(np.mean(grid.bus_voltage_magnitude))
            control_names.append("voltage_setpoint_pu")
            bounds["voltage_setpoint_pu"] = (0.95, 1.05)

        if grid.spinning_reserve is not None and grid.total_load is not None:
            control_features["reserve_margin_pu"] = float(
                np.mean(grid.spinning_reserve) / (np.mean(grid.total_load) + 1e-10)
            )
            control_names.append("reserve_margin_pu")
            bounds["reserve_margin_pu"] = (0.03, 0.15)

        values = np.array([control_features[k] for k in control_names])

        vector = ProductionFactorVector(
            values=values,
            dimension_labels=control_names,
            source="control_factors",
            timestamp=None
        )

        return ControlProductionFactor(
            vector=vector,
            control_names=control_names,
            bounds=bounds
        )

    def build_production_factor_vector(
        self,
        plant_features: FeatureProductionFactor,
        grid_features: FeatureProductionFactor,
        env_features: Optional[FeatureProductionFactor] = None
    ) -> ProductionFactorVector:
        """构建统一的生产要素向量（专利步骤1的输出）

        将电厂侧特征、电网侧特征、环境特征拼接为统一的
        "生产要素数据向量" — 这是专利的核心创新概念
        """
        combined = plant_features.vector
        combined = combined + grid_features.vector
        if env_features is not None:
            combined = combined + env_features.vector

        combined.source = "unified_production_factor"
        return combined
