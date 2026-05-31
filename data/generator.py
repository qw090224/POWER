"""
合成电力系统数据生成器 — 模拟SCADA/PMU/EMS系统产生200+参数

生成逼真的电力系统运行数据用于训练和测试:
- 火电厂: 煤耗、蒸汽参数、排放数据
- 风电/光伏: 辐照度、风速
- 电网: 潮流、电压、频率
- 环境: 温度、湿度、气压
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

from digital_power_system.core.data_models import (
    PowerPlantData, GridData, EnvironmentalData
)


class PowerSystemDataGenerator:
    """电力系统数据生成器 — 生成逼真的训练/测试数据"""

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)

    def generate_power_plant_data(
        self,
        unit_id: str,
        n_samples: int = 1000,
        unit_type: str = "thermal",
        capacity_mw: float = 600.0,
        add_anomalies: bool = False,
        anomaly_ratio: float = 0.02
    ) -> PowerPlantData:
        """生成电厂侧电力数据（对应专利步骤1）"""
        t = np.arange(n_samples)
        dt = 1.0 / 60  # 1分钟采样

        # ---- 基础负荷曲线：日周期 + 随机波动 ----
        base_load_pu = (
            0.6 + 0.2 * np.sin(2 * np.pi * t / (24 * 60))   # 日周期
            + 0.1 * np.sin(2 * np.pi * t / (7 * 24 * 60))   # 周周期
        )

        # 随机波动（AR(1)过程）
        noise = np.zeros(n_samples)
        for i in range(1, n_samples):
            noise[i] = 0.7 * noise[i-1] + self.rng.normal(0, 0.02)

        load_pu = np.clip(base_load_pu + noise, 0.3, 1.05)

        # ---- 电气参数 ----
        active_power = capacity_mw * load_pu  # 有功功率 (MW)
        reactive_power = active_power * 0.3 + self.rng.normal(0, 5, n_samples)  # 无功
        voltage = 20.0 + self.rng.normal(0, 0.1, n_samples)  # kV
        current = (active_power / (np.sqrt(3) * voltage * 0.85) +
                   self.rng.normal(0, 0.05, n_samples))  # kA
        frequency = 50.0 + self.rng.normal(0, 0.02, n_samples)  # Hz
        power_factor = active_power / np.sqrt(active_power**2 + reactive_power**2)

        # ---- 热力参数（火电） ----
        main_steam_temp = None
        main_steam_pressure = None
        reheat_steam_temp = None
        feedwater_temp = None
        exhaust_temp = None
        coal_consumption = None
        calorific_value = None
        so2_emission = None
        nox_emission = None
        dust_emission = None
        solar_irradiance = None
        wind_speed = None

        if unit_type == "thermal":
            # 蒸汽参数随负荷变化
            main_steam_temp = 540.0 + 10 * load_pu + self.rng.normal(0, 2, n_samples)
            main_steam_pressure = 16.7 + 3 * load_pu + self.rng.normal(0, 0.2, n_samples)
            reheat_steam_temp = 540.0 + 8 * load_pu + self.rng.normal(0, 2, n_samples)
            feedwater_temp = 250.0 + 30 * load_pu + self.rng.normal(0, 1, n_samples)
            exhaust_temp = 120.0 + 15 * (1 - load_pu) + self.rng.normal(0, 2, n_samples)

            # 煤耗率曲线（二次型）
            coal_consumption = (300.0 - 40 * load_pu + 30 * load_pu**2
                                + self.rng.normal(0, 2, n_samples))  # g/kWh
            calorific_value = 21000.0 + self.rng.normal(0, 200, n_samples)  # kJ/kg

            # 排放参数
            so2_emission = (180.0 - 80 * load_pu + self.rng.normal(0, 5, n_samples))
            nox_emission = (150.0 - 50 * load_pu + self.rng.normal(0, 3, n_samples))
            dust_emission = (20.0 - 5 * load_pu + self.rng.normal(0, 1, n_samples))
            so2_emission = np.clip(so2_emission, 20, 400)
            nox_emission = np.clip(nox_emission, 30, 300)
            dust_emission = np.clip(dust_emission, 5, 30)

        elif unit_type == "solar":
            # 光伏: 辐照度日周期
            hour_of_day = (t % (24 * 60)) / 60.0
            solar_irradiance = np.maximum(0, 800 * np.sin(np.pi * (hour_of_day - 6) / 10))
            solar_irradiance += self.rng.normal(0, 20, n_samples)
            solar_irradiance = np.clip(solar_irradiance, 0, 1000)
            active_power = capacity_mw * solar_irradiance / 1000.0

        elif unit_type == "wind":
            # 风电: 威布尔分布风速 → 功率曲线
            wind_speed = (7.0 * self.rng.weibull(2.0, n_samples)
                          + 3 * np.sin(2 * np.pi * t / (12 * 60)))
            wind_speed = np.clip(wind_speed, 0, 25)
            # 功率曲线（分段线性近似）
            cut_in, rated, cut_out = 3.0, 12.0, 25.0
            pu = np.where(wind_speed < cut_in, 0,
                  np.where(wind_speed < rated,
                           (wind_speed - cut_in) / (rated - cut_in),
                   np.where(wind_speed < cut_out, 1.0, 0)))
            active_power = capacity_mw * pu + self.rng.normal(0, 1, n_samples)

        # ---- 注入异常 ----
        if add_anomalies:
            n_anomalies = int(n_samples * anomaly_ratio)
            anomaly_indices = self.rng.choice(n_samples, n_anomalies, replace=False)
            for idx in anomaly_indices:
                # 随机选择异常类型
                anomaly_type = self.rng.choice(['spike', 'drift', 'dropout', 'oscillation'])
                window = 10
                if anomaly_type == 'spike':
                    active_power[idx] *= self.rng.uniform(1.3, 2.0)
                    frequency[idx] += self.rng.uniform(0.3, 1.0)
                elif anomaly_type == 'drift':
                    active_power[idx:idx+window] *= np.linspace(1, 1.5, window)
                elif anomaly_type == 'dropout':
                    active_power[idx:idx+window] = 0
                elif anomaly_type == 'oscillation':
                    active_power[idx:idx+window] *= 1 + 0.3 * np.sin(np.linspace(0, 10*np.pi, window))

        return PowerPlantData(
            unit_id=unit_id,
            timestamp=t,
            active_power=active_power,
            reactive_power=reactive_power,
            voltage=voltage,
            current=current,
            frequency=frequency,
            power_factor=power_factor,
            main_steam_temp=main_steam_temp,
            main_steam_pressure=main_steam_pressure,
            reheat_steam_temp=reheat_steam_temp,
            feedwater_temp=feedwater_temp,
            exhaust_temp=exhaust_temp,
            coal_consumption=coal_consumption,
            calorific_value=calorific_value,
            so2_emission=so2_emission,
            nox_emission=nox_emission,
            dust_emission=dust_emission,
            solar_irradiance=solar_irradiance,
            wind_speed=wind_speed,
            capacity_mw=capacity_mw,
            unit_type=unit_type
        )

    def generate_grid_data(
        self,
        n_samples: int = 1000,
        n_buses: int = 5,
        area_id: str = "AREA_001"
    ) -> GridData:
        """生成电网侧电力数据（对应专利步骤1中的电网侧数据）"""
        t = np.arange(n_samples)

        # 母线电压 (pu)
        base_voltage = 1.0 + 0.02 * np.sin(2 * np.pi * t / (12 * 60))
        bus_voltage_magnitude = base_voltage + self.rng.normal(0, 0.005, n_samples)
        bus_voltage_angle = 0.02 * np.sin(2 * np.pi * t / (24 * 60))

        # 线路潮流
        line_active_flow = 300 + 150 * np.sin(2 * np.pi * t / (24 * 60))
        line_active_flow += self.rng.normal(0, 10, n_samples)
        line_reactive_flow = line_active_flow * 0.25 + self.rng.normal(0, 5, n_samples)
        line_loading = 100 * line_active_flow / 500  # 负载率%

        # 系统参数
        system_frequency = 50.0 + self.rng.normal(0, 0.01, n_samples)
        spinning_reserve = 50 + 20 * np.sin(2 * np.pi * t / (24 * 60))
        agc_signal = self.rng.normal(0, 5, n_samples)

        # 区域负荷
        total_load = 800 + 200 * np.sin(2 * np.pi * t / (24 * 60))
        total_load += self.rng.normal(0, 10, n_samples)
        total_generation = total_load + spinning_reserve + self.rng.normal(0, 5, n_samples)

        return GridData(
            timestamp=t,
            bus_voltage_magnitude=bus_voltage_magnitude,
            bus_voltage_angle=bus_voltage_angle,
            line_active_flow=line_active_flow,
            line_reactive_flow=line_reactive_flow,
            line_loading=line_loading,
            system_frequency=system_frequency,
            spinning_reserve=spinning_reserve,
            agc_signal=agc_signal,
            area_id=area_id,
            total_load=total_load,
            total_generation=total_generation
        )

    def generate_environmental_data(
        self,
        n_samples: int = 1000,
        season: str = "summer"
    ) -> EnvironmentalData:
        """生成环境要素数据"""
        t = np.arange(n_samples)
        hour_of_day = (t % (24 * 60)) / 60.0

        # 季节性温度基准
        temp_base = {"spring": 15, "summer": 30, "autumn": 18, "winter": 0}[season]
        ambient_temp = (temp_base + 5 * np.sin(2 * np.pi * (hour_of_day - 8) / 24)
                        + self.rng.normal(0, 1, n_samples))

        humidity = np.clip(60 - 15 * np.sin(2 * np.pi * (hour_of_day - 10) / 24)
                           + self.rng.normal(0, 3, n_samples), 20, 95)

        atmospheric_pressure = 1013.0 + self.rng.normal(0, 2, n_samples)

        solar_irradiance = np.maximum(0, 800 * np.sin(np.pi * (hour_of_day - 6) / 10)
                                      + self.rng.normal(0, 30, n_samples))
        solar_irradiance = np.clip(solar_irradiance, 0, 1000)

        wind_speed_field = 5.0 * self.rng.weibull(2.0, n_samples)
        wind_direction = 180 + 90 * np.sin(2 * np.pi * t / (6 * 60))
        cloud_cover = np.clip(0.5 + 0.3 * np.sin(2 * np.pi * t / (3 * 60))
                              + self.rng.normal(0, 0.1, n_samples), 0, 1) * 100

        return EnvironmentalData(
            timestamp=t,
            ambient_temp=ambient_temp,
            humidity=humidity,
            atmospheric_pressure=atmospheric_pressure,
            solar_irradiance=solar_irradiance,
            wind_speed=wind_speed_field,
            wind_direction=wind_direction,
            cloud_cover=cloud_cover
        )

    def generate_multi_unit_dashboard(
        self,
        n_units: int = 5,
        n_samples: int = 1000
    ) -> Tuple[List[PowerPlantData], GridData, EnvironmentalData]:
        """生成多机组+电网+环境的完整数据看板（专利200+参数场景）"""
        unit_types = ["thermal", "thermal", "thermal", "wind", "solar"]
        capacities = [600, 300, 1000, 200, 100]

        plants = []
        for i in range(min(n_units, len(unit_types))):
            plant = self.generate_power_plant_data(
                unit_id=f"UNIT_{i+1:03d}",
                n_samples=n_samples,
                unit_type=unit_types[i],
                capacity_mw=capacities[i]
            )
            plants.append(plant)

        grid = self.generate_grid_data(n_samples=n_samples)
        env = self.generate_environmental_data(n_samples=n_samples)

        return plants, grid, env
