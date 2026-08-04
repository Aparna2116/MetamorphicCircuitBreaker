#!/usr/bin/env python3
"""
scripts/generate_report.py
============================
Converts all result files in the ``results/`` directory into a multi-page
PDF report with charts.

Supported result types (auto-detected by JSON schema):
  • comparison   — results/comparison/comparison_*.json
  • ablation     — results/ablation/ablation_results.json
  • cifar10      — results/cifar10/cifar10_results.json
  • isic2019     — results/isic2019/isic2019_results.json
  • prioritization summary CSV — results/cifar10/prioritization_summary.csv

Chart types generated:
  • Comparison   → bar chart (APFD/RAUC means + std error bars) + box plots
  • Ablation     → grouped bar chart (APFD + RAUC side-by-side)
  • Single-run   → summary card (metrics table + fault-rate gauge)
  • CSV summary  → score distribution histogram + class breakdown bar

Output:
  results/report.pdf   (or --output PATH)

Usage:
    python -m scripts.generate_report
    python -m scripts.generate_report --results-dir results --output results/report.pdf
    python -m scripts.generate_report --no-verbose
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Matplotlib — only stdlib-compatible dependency ─────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend — no display needed
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import ticker
    import numpy as np
except ImportError as e:
    print(f"[generate_report] ERROR: matplotlib is required.\n  pip install matplotlib\n  {e}")
    sys.exit(1)

# ── Optional: pandas for CSV ──────────────────────────────────────────────
try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette (accessible, publication-friendly)
# ─────────────────────────────────────────────────────────────────────────────

_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B2", "#937860", "#DA8BC3", "#8C8C8C",
    "#CCB974", "#64B5CD",
]
_BG   = "#F8F9FA"
_GRID = "#E0E0E0"
_TEXT = "#212529"


def _style() -> None:
    """Apply a clean, publication-quality style globally."""
    plt.rcParams.update({
        "figure.facecolor":  _BG,
        "axes.facecolor":    _BG,
        "axes.edgecolor":    _GRID,
        "axes.grid":         True,
        "grid.color":        _GRID,
        "grid.linewidth":    0.8,
        "axes.prop_cycle":   plt.cycler(color=_PALETTE),
        "font.family":       "DejaVu Sans",
        "font.size":         10,
        "axes.titlesize":    12,
        "axes.titleweight":  "bold",
        "axes.labelsize":    10,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   9,
        "legend.framealpha": 0.85,
        "figure.dpi":        150,
        "savefig.dpi":       200,
        "savefig.facecolor": _BG,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Result detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> Optional[Dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  [warn] Could not load {path.name}: {e}")
        return None


def _detect_type(data: Dict, filename: str) -> str:
    """Return one of: 'comparison', 'ablation', 'single_experiment', 'unknown'."""
    if "all_apfd" in data and "all_rauc" in data:
        return "comparison"
    # Ablation: dict of variant_name → {apfd, rauc, mode, alpha}
    if isinstance(data, dict):
        values = list(data.values())
        if values and all(
            isinstance(v, dict) and "apfd" in v and "rauc" in v and "mode" in v
            for v in values
        ):
            return "ablation"
    if "num_samples" in data and "num_faults" in data and "priority_order" in data:
        return "single_experiment"
    return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Page generators
# ─────────────────────────────────────────────────────────────────────────────

def _title_page(pdf: PdfPages, results_dir: Path, file_list: List[str]) -> None:
    """Render a cover page."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("#1A237E")

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_facecolor("#1A237E")

    # Gradient strip
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(
        grad, aspect="auto", cmap="Blues",
        extent=[0, 1, 0.82, 0.88], transform=ax.transAxes,
        alpha=0.5,
    )

    # Title
    ax.text(
        0.5, 0.72, "MetamorphicCircuitBreaker",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=28, fontweight="bold", color="white",
    )
    ax.text(
        0.5, 0.63, "Experiment Results Report",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=18, color="#90CAF9",
    )

    # Timestamp
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M")
    ax.text(
        0.5, 0.55, f"Generated:  {ts}",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=12, color="#B0BEC5",
    )

    # Divider
    ax.axhline(0.50, xmin=0.1, xmax=0.9, color="#42A5F5", linewidth=1.5,
               transform=ax.transAxes)

    # File list
    ax.text(
        0.5, 0.45, "Result files included:",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=11, color="#90CAF9", fontweight="bold",
    )
    file_text = "\n".join(f"  • {f}" for f in file_list)
    ax.text(
        0.5, 0.30, file_text,
        ha="center", va="center", transform=ax.transAxes,
        fontsize=10, color="#CFD8DC",
        fontfamily="monospace",
    )

    # Results dir
    ax.text(
        0.5, 0.10, f"results dir:  {results_dir.resolve()}",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=9, color="#546E7A",
    )

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _section_divider(pdf: PdfPages, title: str, subtitle: str = "") -> None:
    """Thin coloured divider page between sections."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor(_BG)
    ax = fig.add_axes([0.1, 0.35, 0.8, 0.3])
    ax.set_axis_off()
    ax.set_facecolor(_BG)
    ax.axhline(0.75, color=_PALETTE[0], linewidth=3)
    ax.text(0.0, 0.55, title, fontsize=22, fontweight="bold", color=_TEXT, va="center")
    if subtitle:
        ax.text(0.0, 0.25, subtitle, fontsize=13, color="#555555", va="center")
    ax.axhline(0.0, color=_GRID, linewidth=1)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── Comparison charts ─────────────────────────────────────────────────────

def _comparison_charts(pdf: PdfPages, data: Dict, filename: str) -> None:
    """
    Two pages for a comparison result:
      Page 1: bar chart (means + error bars) for APFD and RAUC
      Page 2: box plots of per-run distributions (when all_apfd available)
    """
    dataset   = data.get("dataset", "?")
    arch      = data.get("arch", "?")
    n_runs    = data.get("n_runs", "?")
    apfd_summ = data.get("apfd", {})
    rauc_summ = data.get("rauc", {})
    all_apfd  = data.get("all_apfd", {})
    all_rauc  = data.get("all_rauc", {})

    methods = list(apfd_summ.keys())
    if not methods:
        return

    apfd_means = [apfd_summ[m]["mean"] for m in methods]
    apfd_stds  = [apfd_summ[m]["std"]  for m in methods]
    rauc_means = [rauc_summ[m]["mean"] for m in methods]
    rauc_stds  = [rauc_summ[m]["std"]  for m in methods]

    colors = [
        _PALETTE[0] if m == "CUI-MTP" else _PALETTE[i % len(_PALETTE)]
        for i, m in enumerate(methods)
    ]

    # ── Page 1: bar charts ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Comparison Results — {dataset.upper()} / {arch}  ({n_runs} runs)",
        fontsize=14, fontweight="bold", color=_TEXT, y=1.01,
    )

    for ax, metric, means, stds, label in [
        (axes[0], "APFD", apfd_means, apfd_stds, "APFD (↑ better)"),
        (axes[1], "RAUC", rauc_means, rauc_stds, "RAUC (↑ better)"),
    ]:
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors,
                      edgecolor="white", linewidth=0.8, error_kw={"elinewidth": 1.2})
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(metric)

        # Highlight CUI-MTP
        if "CUI-MTP" in methods:
            idx = methods.index("CUI-MTP")
            bars[idx].set_edgecolor(_PALETTE[0])
            bars[idx].set_linewidth(2.5)

        # Value labels on bars
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(stds) * 0.05 + 0.001,
                f"{val:.4f}", ha="center", va="bottom", fontsize=7.5,
            )

        # Baseline random line
        ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--",
                   label="Random baseline (0.5)" if metric == "APFD" else None)
        if metric == "APFD":
            ax.legend(fontsize=8)

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ── Page 2: box plots (only when multi-run data available) ────────────
    if all_apfd and any(len(v) > 1 for v in all_apfd.values()):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Per-Run Score Distributions — {dataset.upper()} / {arch}",
            fontsize=14, fontweight="bold", color=_TEXT, y=1.01,
        )

        for ax, all_vals, metric in [
            (axes[0], all_apfd, "APFD"),
            (axes[1], all_rauc, "RAUC"),
        ]:
            plot_methods = [m for m in methods if m in all_vals]
            plot_data    = [all_vals[m] for m in plot_methods]
            bp = ax.boxplot(
                plot_data, patch_artist=True, notch=False,
                medianprops={"color": "#212529", "linewidth": 2},
                whiskerprops={"linewidth": 1},
                capprops={"linewidth": 1},
            )
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)

            ax.set_xticks(range(1, len(plot_methods) + 1))
            ax.set_xticklabels(plot_methods, rotation=35, ha="right", fontsize=9)
            ax.set_title(f"{metric} distribution across {n_runs} runs")
            ax.set_ylabel(metric)
            if metric == "APFD":
                ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--")

        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


# ── Ablation charts ────────────────────────────────────────────────────────

def _ablation_charts(pdf: PdfPages, data: Dict, filename: str) -> None:
    """Grouped bar chart for ablation results."""
    variants = list(data.keys())
    if not variants:
        return

    apfd_vals = [data[v]["apfd"] for v in variants]
    rauc_vals = [data[v]["rauc"] for v in variants]

    x = np.arange(len(variants))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.suptitle("Ablation Study — APFD and RAUC by Variant",
                 fontsize=14, fontweight="bold", color=_TEXT)

    bars1 = ax.bar(x - width / 2, apfd_vals, width, label="APFD",
                   color=_PALETTE[0], edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, rauc_vals, width, label="RAUC",
                   color=_PALETTE[1], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Score")
    ax.legend()

    # Highlight "Full CUI-MTP"
    full_label = "Full CUI-MTP"
    if full_label in variants:
        fi = variants.index(full_label)
        bars1[fi].set_edgecolor(_PALETTE[0])
        bars1[fi].set_linewidth(2.5)
        bars2[fi].set_edgecolor(_PALETTE[1])
        bars2[fi].set_linewidth(2.5)

    # Value annotations
    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{bar.get_height():.4f}",
            ha="center", va="bottom", fontsize=7.5,
        )

    ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--",
               label="Random baseline (0.5)")

    # Mode/alpha table below the chart
    col_labels  = ["Variant", "Mode", "Alpha", "APFD", "RAUC"]
    table_data  = [
        [v, data[v]["mode"], f"{data[v]['alpha']:.1f}",
         f"{data[v]['apfd']:.4f}", f"{data[v]['rauc']:.4f}"]
        for v in variants
    ]
    table = ax.table(
        cellText=table_data, colLabels=col_labels,
        loc="bottom", cellLoc="center",
        bbox=[0, -0.55, 1, 0.42],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(_GRID)
        if r == 0:
            cell.set_facecolor(_PALETTE[0])
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(_BG if r % 2 == 0 else "white")

    fig.subplots_adjust(bottom=0.42)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── Single-experiment summary ─────────────────────────────────────────────

def _single_experiment_chart(pdf: PdfPages, data: Dict, filename: str) -> None:
    """Summary card for a single-run experiment (cifar10 / isic2019)."""
    dataset   = data.get("dataset", Path(filename).stem)
    arch      = data.get("arch", "?")
    n_samples = data.get("num_samples", len(data.get("priority_order", [])))
    n_faults  = data.get("num_faults", None)
    apfd      = data.get("apfd", None)
    rauc      = data.get("rauc", None)
    runtime   = data.get("runtime_seconds", None)

    fault_rate = (n_faults / n_samples) if (n_faults is not None and n_samples > 0) else None

    fig = plt.figure(figsize=(13, 7))
    fig.suptitle(
        f"Single Experiment Summary — {dataset.upper()} / {arch}",
        fontsize=14, fontweight="bold", color=_TEXT, y=1.01,
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.4)

    # ── Metric cards (APFD, RAUC, Fault rate) ─────────────────────────────
    card_specs = [
        ("APFD", apfd, "Average Percentage of\nFaults Detected", _PALETTE[0]),
        ("RAUC", rauc, "Relative Area Under\nthe Curve", _PALETTE[1]),
        ("Fault Rate", fault_rate, f"{n_faults} / {n_samples} faults", _PALETTE[2]),
    ]

    for i, (label, value, subtitle, color) in enumerate(card_specs):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(color + "1A")  # very light tint
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

        val_str = f"{value:.4f}" if value is not None else "N/A"
        ax.text(0.5, 0.65, val_str, ha="center", va="center", transform=ax.transAxes,
                fontsize=26, fontweight="bold", color=color)
        ax.text(0.5, 0.38, label, ha="center", va="center", transform=ax.transAxes,
                fontsize=12, fontweight="bold", color=_TEXT)
        ax.text(0.5, 0.18, subtitle, ha="center", va="center", transform=ax.transAxes,
                fontsize=8, color="#555555")
        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(False)

    # ── Gauge-style fault fraction pie ────────────────────────────────────
    ax_pie = fig.add_subplot(gs[1, 0])
    if fault_rate is not None:
        wedges, texts, autotexts = ax_pie.pie(
            [fault_rate, 1 - fault_rate],
            labels=["Faults", "Correct"],
            colors=[_PALETTE[3], _PALETTE[2]],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        for at in autotexts:
            at.set_fontsize(9)
        ax_pie.set_title("Fault Fraction", fontsize=11, fontweight="bold")
    else:
        ax_pie.set_visible(False)

    # ── Priority score histogram (top-50 positions) ────────────────────────
    ax_hist = fig.add_subplot(gs[1, 1:])
    priority_order = data.get("priority_order", [])
    if priority_order and n_faults and n_faults > 0:
        # Build a binary fault-detected-at-position array
        # priority_order stores original indices; check against fault count heuristic
        cumulative = np.arange(1, len(priority_order) + 1)
        # We approximate a detection curve: rank vs cumulative fraction
        ax_hist.plot(
            cumulative / len(priority_order),
            cumulative / len(priority_order),
            color="#AAAAAA", linewidth=1, linestyle="--", label="Random baseline",
        )
        # We don't have per-image fault flags here; show position density
        ax_hist.set_xlabel("Fraction of test suite reviewed")
        ax_hist.set_ylabel("Fraction of suite reviewed")
        ax_hist.set_title(
            f"Priority Order — {len(priority_order)} test cases  |  "
            f"APFD={apfd:.4f}  RAUC={rauc:.4f}",
        )
        ax_hist.legend(fontsize=8)
        note = (
            f"Dataset: {dataset}  |  Arch: {arch}  |  "
            f"Runtime: {runtime:.1f}s" if runtime else ""
        )
        ax_hist.text(0.02, 0.04, note, transform=ax_hist.transAxes,
                     fontsize=8, color="#777777")
    else:
        ax_hist.set_visible(False)

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── CSV prioritization summary ─────────────────────────────────────────────

def _csv_summary_chart(pdf: PdfPages, csv_path: Path) -> None:
    """Score distribution and class breakdown from a CSV prioritization summary."""
    if not _HAS_PANDAS:
        print(f"  [skip] pandas not installed — skipping CSV charts ({csv_path.name})")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  [warn] Could not read {csv_path.name}: {e}")
        return

    required_cols = {"cui_score", "adaptive_priority_score", "predicted_class", "is_fault"}
    if not required_cols.issubset(set(df.columns)):
        print(f"  [skip] {csv_path.name} missing expected columns — skipping")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle(
        f"Prioritization Summary — {csv_path.name}",
        fontsize=14, fontweight="bold", color=_TEXT,
    )

    # ── Score distribution histogram ──────────────────────────────────────
    ax = axes[0]
    ax.hist(df["cui_score"], bins=25, color=_PALETTE[0], alpha=0.85, edgecolor="white")
    ax.set_xlabel("CUI Score")
    ax.set_ylabel("Count")
    ax.set_title("CUI Score Distribution")

    ax2 = axes[1]
    ax2.hist(df["adaptive_priority_score"], bins=25, color=_PALETTE[1], alpha=0.85, edgecolor="white")
    ax2.set_xlabel("Adaptive Priority Score")
    ax2.set_ylabel("Count")
    ax2.set_title("Adaptive Priority Score Distribution")

    # ── Fault/correct breakdown per class ────────────────────────────────
    ax3 = axes[2]
    class_faults  = df.groupby("predicted_class")["is_fault"].sum()
    class_totals  = df.groupby("predicted_class")["is_fault"].count()
    class_correct = class_totals - class_faults
    classes_x     = class_faults.index.astype(str)
    x = np.arange(len(classes_x))
    w = 0.4
    ax3.bar(x - w/2, class_faults.values,  w, label="Faults",  color=_PALETTE[3], alpha=0.85)
    ax3.bar(x + w/2, class_correct.values, w, label="Correct", color=_PALETTE[2], alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Class {c}" for c in classes_x], rotation=30, ha="right", fontsize=8)
    ax3.set_ylabel("Count")
    ax3.set_title("Faults vs Correct by Predicted Class")
    ax3.legend()

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main scanner + assembler
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(results_dir: Path, output_path: Path, verbose: bool = True) -> None:
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    _style()

    # ── Collect all result files ──────────────────────────────────────────
    json_files = sorted(results_dir.rglob("*.json"))
    csv_files  = sorted(results_dir.rglob("*.csv"))

    # Exclude hidden dirs (e.g. .score_cache)
    json_files = [f for f in json_files if not any(p.startswith(".") for p in f.parts)]
    csv_files  = [f for f in csv_files  if not any(p.startswith(".") for p in f.parts)]

    all_files = json_files + csv_files
    if not all_files:
        print(f"[generate_report] No result files found in {results_dir}")
        sys.exit(1)

    file_labels = [str(f.relative_to(results_dir)) for f in all_files]
    log(f"\n[generate_report] Found {len(all_files)} result file(s):")
    for label in file_labels:
        log(f"  • {label}")

    # ── Categorise ────────────────────────────────────────────────────────
    comparison_files: List[Tuple[Path, Dict]] = []
    ablation_files:   List[Tuple[Path, Dict]] = []
    single_exp_files: List[Tuple[Path, Dict]] = []

    for jf in json_files:
        data = _load_json(jf)
        if data is None:
            continue
        kind = _detect_type(data, jf.name)
        log(f"  [{kind}] {jf.relative_to(results_dir)}")
        if kind == "comparison":
            comparison_files.append((jf, data))
        elif kind == "ablation":
            ablation_files.append((jf, data))
        elif kind == "single_experiment":
            single_exp_files.append((jf, data))
        else:
            log(f"  [skip] Unrecognised schema in {jf.name}")

    # ── Build PDF ──────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"\n[generate_report] Writing PDF → {output_path}")

    with PdfPages(output_path) as pdf:
        # Cover
        _title_page(pdf, results_dir, file_labels)
        log("  ✓ Cover page")

        # ── Comparison results ────────────────────────────────────────────
        if comparison_files:
            _section_divider(pdf, "Comparison Results",
                             "CUI-MTP vs. oracle-free baselines — APFD and RAUC")
            for jf, data in comparison_files:
                log(f"  ✓ Comparison charts — {jf.name}")
                _comparison_charts(pdf, data, jf.name)

        # ── Ablation study ────────────────────────────────────────────────
        if ablation_files:
            _section_divider(pdf, "Ablation Study",
                             "Contribution of each component — APFD and RAUC")
            for jf, data in ablation_files:
                log(f"  ✓ Ablation charts — {jf.name}")
                _ablation_charts(pdf, data, jf.name)

        # ── Single-run experiments ─────────────────────────────────────────
        if single_exp_files:
            _section_divider(pdf, "Single-Run Experiments",
                             "Per-experiment summary: APFD, RAUC, fault rate")
            for jf, data in single_exp_files:
                log(f"  ✓ Single-experiment summary — {jf.name}")
                _single_experiment_chart(pdf, data, jf.name)

        # ── CSV summaries ──────────────────────────────────────────────────
        if csv_files:
            _section_divider(pdf, "Prioritization Score Summaries",
                             "Score distributions and class breakdowns (CSV data)")
            for cf in csv_files:
                log(f"  ✓ CSV chart — {cf.name}")
                _csv_summary_chart(pdf, cf)

        # ── PDF metadata ───────────────────────────────────────────────────
        info = pdf.infodict()
        info["Title"]    = "MetamorphicCircuitBreaker — Experiment Results Report"
        info["Author"]   = "MetamorphicCircuitBreaker / generate_report.py"
        info["Subject"]  = "CUI-MTP test case prioritization results"
        info["Keywords"] = "APFD RAUC metamorphic testing deep learning"
        info["CreationDate"] = datetime.now()

    log(f"\n[generate_report] ✓ Report saved → {output_path}")
    log(f"  Pages: {len(comparison_files)*2 + len(ablation_files) + len(single_exp_files) + len(csv_files) + 1 + 4} (approx)")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="generate-report",
        description="Generate a PDF results report from all result files in results/",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results-dir", default="results",
        help="Root directory to scan for result JSON/CSV files.",
    )
    parser.add_argument(
        "--output", default="results/report.pdf",
        help="Output PDF path.",
    )
    parser.add_argument(
        "--no-verbose", dest="verbose", action="store_false",
        help="Suppress progress output.",
    )
    parser.set_defaults(verbose=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"[generate_report] ERROR: results directory not found: {results_dir}")
        sys.exit(1)

    generate_report(
        results_dir=results_dir,
        output_path=Path(args.output),
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
