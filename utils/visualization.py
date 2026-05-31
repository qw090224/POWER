"""可视化工具"""

import numpy as np
from typing import List, Optional, Dict
import warnings


def plot_power_curve(plant_data, save_path: Optional[str] = None):
    """绘制发电机组功率曲线"""
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(14, 10))

        # 有功功率
        ax = axes[0]
        ax.plot(plant_data.active_power[:500], 'b-', alpha=0.7, linewidth=0.5,
                label='Active Power (MW)')
        ax.set_ylabel('Active Power (MW)')
        ax.set_title(f'Unit {plant_data.unit_id} — Power Generation Profile')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # 频率
        ax = axes[1]
        ax.plot(plant_data.frequency[:500], 'r-', alpha=0.7, linewidth=0.5,
                label='Frequency (Hz)')
        ax.axhline(y=50.0, color='k', linestyle='--', alpha=0.3)
        ax.set_ylabel('Frequency (Hz)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # 排放
        ax = axes[2]
        if plant_data.so2_emission is not None:
            ax.plot(plant_data.so2_emission[:500], 'orange', alpha=0.7, linewidth=0.3,
                    label='SO₂ (mg/Nm³)')
        if plant_data.nox_emission is not None:
            ax.plot(plant_data.nox_emission[:500], 'green', alpha=0.7, linewidth=0.3,
                    label='NOₓ (mg/Nm³)')
        ax.set_ylabel('Emission (mg/Nm³)')
        ax.set_xlabel('Time (minutes)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
    except ImportError:
        warnings.warn("matplotlib not installed. Cannot generate plots.")


def plot_feature_importance(
    importance: Dict[str, float],
    top_n: int = 20,
    title: str = "Key Control Factors Importance",
    save_path: Optional[str] = None
):
    """绘制关键控制生产要素重要性"""
    try:
        import matplotlib.pyplot as plt

        sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        names, values = zip(*sorted_items)

        fig, ax = plt.subplots(figsize=(12, 6))
        y_pos = range(len(names))
        ax.barh(y_pos, values, color='steelblue', alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Importance')
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
    except ImportError:
        warnings.warn("matplotlib not installed.")


def plot_agent_results(
    results: List,
    save_path: Optional[str] = None
):
    """绘制智能体执行结果对比"""
    try:
        import matplotlib.pyplot as plt

        agents = [r.agent_id[-8:] for r in results if r.success]
        confidences = [r.confidence * 100 for r in results if r.success]
        times = [r.execution_time_ms for r in results if r.success]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # 置信度
        colors = ['green' if c > 80 else 'orange' if c > 60 else 'red'
                  for c in confidences]
        ax1.bar(range(len(agents)), confidences, color=colors, alpha=0.8)
        ax1.set_xticks(range(len(agents)))
        ax1.set_xticklabels(agents, rotation=45, fontsize=8)
        ax1.set_ylabel('Confidence (%)')
        ax1.set_title('Agent Confidence')
        ax1.set_ylim(0, 105)

        # 执行时间
        ax2.bar(range(len(agents)), times, color='steelblue', alpha=0.8)
        ax2.set_xticks(range(len(agents)))
        ax2.set_xticklabels(agents, rotation=45, fontsize=8)
        ax2.set_ylabel('Execution Time (ms)')
        ax2.set_title('Agent Performance')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return fig
    except ImportError:
        warnings.warn("matplotlib not installed.")
