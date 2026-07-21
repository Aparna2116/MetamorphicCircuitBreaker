"""
Results Visualizer
===================
Generates publication-quality plots for method comparison and analysis.
"""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns

from base_paper.evaluation.metrics import EvaluationResult


# Use a clean, academic style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "figure.facecolor": "white",
})

COLORS = {
    "UI-SumRank": "#2563EB",
    "DeepGini": "#DC2626",
    "QuoTe": "#16A34A",
    "Random": "#9CA3AF",
}
DEFAULT_COLOR = "#7C3AED"


class Visualizer:
    """Visualization tools for prioritization evaluation results.

    Example:
        >>> viz = Visualizer()
        >>> viz.plot_fault_detection_curves(results, save_path="results/fdc.png")
        >>> viz.plot_apfd_comparison(apfd_scores, save_path="results/apfd.png")
    """

    def __init__(self, style: str = "seaborn-v0_8-whitegrid") -> None:
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("default")

    def plot_fault_detection_curves(
        self,
        results: List[EvaluationResult],
        title: str = "Fault Detection Curves",
        save_path: Optional[str] = None,
        figsize: tuple = (10, 6),
    ) -> plt.Figure:
        """Plot cumulative fault detection curves for all methods.

        Args:
            results: List of EvaluationResult from different methods.
            title: Plot title.
            save_path: If provided, saves the figure to this path.
            figsize: Figure size tuple.

        Returns:
            Matplotlib Figure object.
        """
        fig, ax = plt.subplots(figsize=figsize)

        for result in results:
            n = result.num_tests
            x = np.linspace(0, 1, len(result.fault_detection_curve))
            y = np.array(result.fault_detection_curve)
            color = COLORS.get(result.method_name, DEFAULT_COLOR)
            label = f"{result.method_name} (APFD={result.apfd:.3f})"
            ax.plot(x, y, label=label, color=color, linewidth=2.5)

        # Random baseline reference
        ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="Random baseline")

        ax.set_xlabel("Fraction of Test Cases Executed")
        ax.set_ylabel("Fraction of Faults Detected")
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches="tight")

        return fig

    def plot_apfd_comparison(
        self,
        apfd_scores: Dict[str, List[float]],
        title: str = "APFD Score Comparison",
        save_path: Optional[str] = None,
        figsize: tuple = (10, 6),
    ) -> plt.Figure:
        """Plot APFD score distribution comparison (box plot).

        Args:
            apfd_scores: Dict mapping method_name → list of APFD scores.
            title: Plot title.
            save_path: Save path for figure.
            figsize: Figure size.

        Returns:
            Matplotlib Figure object.
        """
        fig, ax = plt.subplots(figsize=figsize)
        methods = list(apfd_scores.keys())
        data = [apfd_scores[m] for m in methods]
        colors = [COLORS.get(m, DEFAULT_COLOR) for m in methods]

        bp = ax.boxplot(
            data,
            labels=methods,
            patch_artist=True,
            notch=True,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(title)
        ax.set_xlabel("Prioritization Method")
        ax.set_ylabel("APFD Score")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5, label="Random (0.5)")
        ax.legend()
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches="tight")

        return fig

    def plot_class_analysis(
        self,
        class_scores: Dict[int, Dict[str, float]],
        class_names: Optional[List[str]] = None,
        title: str = "Per-Class APFD Analysis",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot per-class APFD scores for class-adaptive analysis.

        Args:
            class_scores: Dict mapping class_idx → {method_name: APFD}.
            class_names: Optional list of class name strings.
            title: Plot title.
            save_path: Save path.

        Returns:
            Matplotlib Figure object.
        """
        classes = sorted(class_scores.keys())
        methods = list(next(iter(class_scores.values())).keys())
        x = np.arange(len(classes))
        width = 0.8 / len(methods)

        fig, ax = plt.subplots(figsize=(max(12, len(classes) * 1.5), 6))

        for i, method in enumerate(methods):
            scores = [class_scores[c].get(method, 0.0) for c in classes]
            offset = (i - len(methods) / 2) * width + width / 2
            color = COLORS.get(method, DEFAULT_COLOR)
            ax.bar(x + offset, scores, width * 0.9, label=method, color=color, alpha=0.8)

        if class_names:
            ax.set_xticks(x)
            ax.set_xticklabels(class_names, rotation=45, ha="right")
        else:
            ax.set_xticks(x)
            ax.set_xticklabels([f"Class {c}" for c in classes], rotation=45, ha="right")

        ax.set_title(title)
        ax.set_ylabel("APFD Score")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        ax.axhline(0.5, linestyle="--", color="gray", alpha=0.5)
        ax.legend()
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches="tight")

        return fig
