"""
CN119691945B 专利核心数据模型 — 基于多功能智能体的数字化电力系统

Defines the abstract representation of the power system domain:
- 发电侧数据 (PowerPlantData) — 从电厂侧提取的生产要素数据
- 电网侧数据 (GridData) — 从电网侧提取的控制生产要素数据
- 生产要素向量 (ProductionFactorVector) — 统一向量表示
- 目标数据向量 (TargetDataVector) — 电力功能需求的目标表示
- 功能性算子 (FunctionalOperator) — 学习到的映射函数
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np


# ==============================================================================
# 电力功能类型枚举 — 对应专利中的"多种不同电力功能需求"
# ==============================================================================
class PowerFunctionType(Enum):
    """电力系统功能类型"""
    LOAD_FORECASTING = "load_forecasting"           # 负荷预测
    FAULT_DIAGNOSIS = "fault_diagnosis"              # 故障诊断
    DISPATCH_OPTIMIZATION = "dispatch_optimization"  # 优化调度
    VOLTAGE_STABILITY = "voltage_stability"          # 电压稳定评估
    EQUIPMENT_HEALTH = "equipment_health"            # 设备健康管理
    POWER_QUALITY = "power_quality"                  # 电能质量分析
    RENEWABLE_INTEGRATION = "renewable_integration"  # 可再生能源消纳
    MARKET_TRADING = "market_trading"                # 电力市场交易
    EMISSION_MONITORING = "emission_monitoring"      # 碳排放监测
    RELAY_PROTECTION = "relay_protection"            # 继电保护整定


# ==============================================================================
# 核心数据容器
# ==============================================================================
@dataclass
class PowerPlantData:
    """电厂侧电力数据 — 对应专利步骤1中的'电厂侧的电力数据'

    Examples of 200+ parameters reduced to key dimensions:
    - 发电机参数: 有功/无功功率、电压、电流、频率、功率因数
    - 热力参数: 主蒸汽温度/压力、再热蒸汽温度、给水温度、排烟温度
    - 燃料参数: 煤耗率、热值、灰分、硫分
    - 环保参数: SO₂/NOₓ/粉尘排放浓度
    """
    unit_id: str
    timestamp: np.ndarray                          # 时间戳序列

    # 电气参数 (electrical parameters)
    active_power: np.ndarray                       # 有功功率 (MW)
    reactive_power: np.ndarray                     # 无功功率 (MVAR)
    voltage: np.ndarray                            # 机端电压 (kV)
    current: np.ndarray                            # 机端电流 (kA)
    frequency: np.ndarray                          # 频率 (Hz)
    power_factor: np.ndarray                       # 功率因数

    # 热力参数 (thermal parameters) — 火电特有
    main_steam_temp: Optional[np.ndarray] = None   # 主蒸汽温度 (°C)
    main_steam_pressure: Optional[np.ndarray] = None  # 主蒸汽压力 (MPa)
    reheat_steam_temp: Optional[np.ndarray] = None # 再热蒸汽温度 (°C)
    feedwater_temp: Optional[np.ndarray] = None    # 给水温度 (°C)
    exhaust_temp: Optional[np.ndarray] = None      # 排烟温度 (°C)

    # 燃料参数 (fuel parameters)
    coal_consumption: Optional[np.ndarray] = None  # 煤耗率 (g/kWh)
    calorific_value: Optional[np.ndarray] = None   # 热值 (kJ/kg)

    # 环保参数 (environmental parameters)
    so2_emission: Optional[np.ndarray] = None      # SO₂排放 (mg/Nm³)
    nox_emission: Optional[np.ndarray] = None      # NOₓ排放 (mg/Nm³)
    dust_emission: Optional[np.ndarray] = None     # 粉尘排放 (mg/Nm³)

    # 新能源参数 (renewable parameters)
    solar_irradiance: Optional[np.ndarray] = None  # 太阳辐照度 (W/m²) — 光伏
    wind_speed: Optional[np.ndarray] = None        # 风速 (m/s) — 风电

    # 元数据
    capacity_mw: float = 0.0                       # 装机容量
    unit_type: str = "thermal"                     # 机组类型: thermal/hydro/wind/solar/nuclear

    def to_vector(self) -> np.ndarray:
        """将电厂数据展平为特征向量（专利中的'特征生产要素数据'）"""
        vectors = []
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                arr = field_value
                vectors.extend([
                    np.mean(arr), np.std(arr), np.min(arr), np.max(arr),
                    np.percentile(arr, 25), np.percentile(arr, 50), np.percentile(arr, 75)
                ])
        return np.array(vectors)

    def get_dimension_labels(self) -> List[str]:
        """获取每个维度对应的标签"""
        labels = []
        stats = ['mean', 'std', 'min', 'max', 'p25', 'p50', 'p75']
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                for stat in stats:
                    labels.append(f"{field_name}_{stat}")
        return labels


@dataclass
class GridData:
    """电网侧电力数据 — 对应专利步骤1中的'电网侧的电力数据'

    Examples:
    - 节点参数: 母线电压幅值/相角、注入功率
    - 线路参数: 有功/无功潮流、负载率、线损
    - 系统参数: 系统频率、旋转备用、AGC信号
    """
    timestamp: np.ndarray

    # 母线参数
    bus_voltage_magnitude: np.ndarray              # 母线电压幅值 (pu)
    bus_voltage_angle: np.ndarray                  # 母线电压相角 (rad)

    # 线路参数
    line_active_flow: np.ndarray                   # 线路有功潮流 (MW)
    line_reactive_flow: np.ndarray                 # 线路无功潮流 (MVAR)
    line_loading: np.ndarray                       # 线路负载率 (%)

    # 系统参数
    system_frequency: np.ndarray                   # 系统频率 (Hz)
    spinning_reserve: np.ndarray                   # 旋转备用 (MW)
    agc_signal: Optional[np.ndarray] = None        # AGC调节信号 (MW)

    # 区域参数
    area_id: str = ""
    total_load: Optional[np.ndarray] = None        # 区域总负荷 (MW)
    total_generation: Optional[np.ndarray] = None  # 区域总发电 (MW)

    def to_vector(self) -> np.ndarray:
        """将电网数据展平为向量（专利中的'控制生产要素数据'）"""
        vectors = []
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                arr = field_value
                vectors.extend([
                    np.mean(arr), np.std(arr), np.min(arr), np.max(arr),
                    np.percentile(arr, 25), np.percentile(arr, 50), np.percentile(arr, 75)
                ])
        return np.array(vectors)

    def get_dimension_labels(self) -> List[str]:
        labels = []
        stats = ['mean', 'std', 'min', 'max', 'p25', 'p50', 'p75']
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                for stat in stats:
                    labels.append(f"{field_name}_{stat}")
        return labels


@dataclass
class EnvironmentalData:
    """环境要素数据 — 太阳辐照度、风速、温度、湿度等200+参数的外部条件"""
    timestamp: np.ndarray
    ambient_temp: np.ndarray                       # 环境温度 (°C)
    humidity: np.ndarray                           # 湿度 (%)
    atmospheric_pressure: np.ndarray               # 大气压力 (hPa)
    solar_irradiance: Optional[np.ndarray] = None  # 太阳辐照度 (W/m²)
    wind_speed: Optional[np.ndarray] = None        # 风速 (m/s)
    wind_direction: Optional[np.ndarray] = None    # 风向 (°)
    cloud_cover: Optional[np.ndarray] = None       # 云量 (%)

    def to_vector(self) -> np.ndarray:
        vectors = []
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                arr = field_value
                vectors.extend([
                    np.mean(arr), np.std(arr), np.min(arr), np.max(arr),
                    np.percentile(arr, 25), np.percentile(arr, 50), np.percentile(arr, 75)
                ])
        return np.array(vectors)

    def get_dimension_labels(self) -> List[str]:
        labels = []
        stats = ['mean', 'std', 'min', 'max', 'p25', 'p50', 'p75']
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, np.ndarray) and field_value is not None:
                for stat in stats:
                    labels.append(f"{field_name}_{stat}")
        return labels


# ==============================================================================
# 生产要素向量 — 对应专利"将生产要素数据向量化"的核心创新
# ==============================================================================
@dataclass
class ProductionFactorVector:
    """统一的生产要素向量 — 将200+复杂参数转化为可计算的数字特征

    这是专利的核心创新点：生产要素数据向量化
    将煤耗、光照、风速等参数转化为可计算的数字特征向量
    """
    values: np.ndarray                             # 向量值
    dimension_labels: List[str] = field(default_factory=list)  # 维度标签
    source: str = ""                               # 数据来源
    timestamp: Optional[float] = None

    @property
    def dimension(self) -> int:
        return len(self.values)

    def __add__(self, other: 'ProductionFactorVector') -> 'ProductionFactorVector':
        return ProductionFactorVector(
            values=np.concatenate([self.values, other.values]),
            dimension_labels=self.dimension_labels + other.dimension_labels,
            source=f"{self.source}+{other.source}",
            timestamp=self.timestamp
        )

    def __repr__(self) -> str:
        return f"ProductionFactorVector(dim={self.dimension}, source={self.source})"


@dataclass
class FeatureProductionFactor:
    """特征生产要素 — 从电力数据中提取的不可直接控制的特征量"""
    vector: ProductionFactorVector
    feature_names: List[str] = field(default_factory=list)


@dataclass
class ControlProductionFactor:
    """控制生产要素 — 可直接调节/控制的参数（如AGC设定值、AVR目标等）"""
    vector: ProductionFactorVector
    control_names: List[str] = field(default_factory=list)
    bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)


# ==============================================================================
# 目标数据向量 — 对应专利中的"构建目标数据向量"
# ==============================================================================
@dataclass
class TargetDataVector:
    """目标数据向量 — 基于电力功能需求构建的目标表示

    Examples:
    - 负荷预测: [预测时域, 时间粒度, 置信水平, 峰谷指标]
    - 优化调度: [成本权重, 排放权重, 可靠性权重, 时间窗口]
    """
    function_type: PowerFunctionType
    values: np.ndarray
    target_labels: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dimension(self) -> int:
        return len(self.values)

    def __repr__(self) -> str:
        return f"TargetDataVector(func={self.function_type.value}, dim={self.dimension})"


# ==============================================================================
# 功能性算子 — 对应专利"以映射函数为内核的功能性算子"
# ==============================================================================
@dataclass
class FunctionalOperator:
    """功能性算子 — AI学习到的目标→关键控制因子的映射函数内核

    这是智能体的核心：输入目标需求，输出控制决策
    f: TargetDataVector → ControlProductionFactor
    """
    function_type: PowerFunctionType
    operator_id: str
    mapping_function: Callable[[np.ndarray], np.ndarray]  # 核心映射函数
    feature_importance: Dict[str, float] = field(default_factory=dict)
    model_type: str = "unknown"                            # ML模型类型
    training_metrics: Dict[str, float] = field(default_factory=dict)
    version: str = "1.0.0"

    def apply(self, target: TargetDataVector) -> np.ndarray:
        """应用算子：从目标数据向量映射到控制结果"""
        return self.mapping_function(target.values)

    def inverse_apply(self, control_result: np.ndarray) -> np.ndarray:
        """逆向应用：从控制结果推断目标需求"""
        raise NotImplementedError("Inverse mapping not implemented for this operator")

    def __repr__(self) -> str:
        return (f"FunctionalOperator(id={self.operator_id}, "
                f"func={self.function_type.value}, model={self.model_type})")


# ==============================================================================
# 智能体结果与配置
# ==============================================================================
@dataclass
class AgentResult:
    """智能体执行结果"""
    agent_id: str
    function_type: PowerFunctionType
    success: bool
    output: np.ndarray                               # 输出控制建议
    confidence: float                                # 置信度 0-1
    explanation: Optional[Dict[str, float]] = None   # 决策解释 (SHAP/sensitivity)
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        status = "OK" if self.success else "FAIL"
        return (f"AgentResult({self.agent_id}) {status} "
                f"confidence={self.confidence:.2%}, time={self.execution_time_ms:.1f}ms")


@dataclass
class AgentConfig:
    """智能体配置"""
    function_type: PowerFunctionType
    agent_name: str = ""
    learning_rate: float = 0.001
    max_iterations: int = 1000
    convergence_threshold: float = 1e-6
    enable_online_learning: bool = True
    enable_explanation: bool = True
    custom_params: Dict[str, Any] = field(default_factory=dict)
