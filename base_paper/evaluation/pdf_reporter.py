"""
PDF & Matplotlib Report Generator for Comparison Experiments
==============================================================
Generates publication-quality PDF reports containing:
  1. Multi-Run Results — APFD Table
  2. Multi-Run Results — RAUC Table
  3. Statistical Significance Table (Wilcoxon Signed-Rank Test)
  4. Matplotlib Visualizations (Bar charts, boxplots, effect sizes)

Output files generated:
  - <output_dir>/comparison_<dataset>_<arch>.pdf (Full PDF Report)
  - <output_dir>/comparison_<dataset>_<arch>_plots.png (Standalone Plot Image)
  - <output_dir>/comparison_<dataset>_<arch>_plots.pdf (Standalone Plot PDF)
"""

from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


# ── Color Palette ────────────────────────────────────────────────────────────
METHOD_COLORS = {
    "CUI-MTP": "#1E40AF",    # Deep Blue
    "DeepGini": "#DC2626",   # Red
    "EX2": "#D97706",        # Amber
    "Random": "#6B7280",     # Neutral Gray
    "QUOTE": "#059669",      # Emerald Green
    "SeedPrior": "#7C3AED",  # Purple
    "DistXplore": "#DB2777", # Pink
}
DEFAULT_COLOR = "#4B5563"


def generate_plots(
    apfd_summary: Dict[str, Dict[str, float]],
    rauc_summary: Dict[str, Dict[str, float]],
    all_apfd: Dict[str, List[float]],
    sig_results: Optional[List[Any]] = None,
    title_prefix: str = "CIFAR-10 / ResNet-18",
    save_png_path: Optional[Path] = None,
    save_pdf_path: Optional[Path] = None,
    show_plots: bool = True,
) -> plt.Figure:
    """Generate matplotlib grid plots for APFD, RAUC, and statistical comparisons."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 200,
        "figure.facecolor": "white",
    })

    has_sig = sig_results is not None and len(sig_results) > 0
    nrows = 2 if has_sig else 1
    ncols = 2

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(13, 5.5 * nrows))
    if nrows == 1:
        axes = np.array([axes])

    # ── Panel 1: APFD Mean ± Std Bar Chart ──────────────────────────────────
    ax1 = axes[0, 0]
    methods_apfd = sorted(apfd_summary.keys(), key=lambda k: apfd_summary[k]["mean"], reverse=True)
    means_apfd = [apfd_summary[m]["mean"] for m in methods_apfd]
    stds_apfd = [apfd_summary[m]["std"] for m in methods_apfd]
    bar_colors = [METHOD_COLORS.get(m, DEFAULT_COLOR) for m in methods_apfd]

    bars1 = ax1.bar(methods_apfd, means_apfd, yerr=stds_apfd, capsize=4,
                    color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax1.set_title(f"APFD Score Comparison ({title_prefix})", fontweight="bold")
    ax1.set_ylabel("Mean APFD Score")
    ax1.set_ylim(0.40, max(max(means_apfd) + 0.05, 0.55))
    ax1.axhline(0.50, color="red", linestyle="--", linewidth=1, label="Random Baseline (0.50)")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # Add value labels above bars
    for bar, m, s in zip(bars1, means_apfd, stds_apfd):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.002,
                 f"{m:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # ── Panel 2: RAUC Mean ± Std Bar Chart ──────────────────────────────────
    ax2 = axes[0, 1]
    methods_rauc = sorted(rauc_summary.keys(), key=lambda k: rauc_summary[k]["mean"], reverse=True)
    means_rauc = [rauc_summary[m]["mean"] for m in methods_rauc]
    stds_rauc = [rauc_summary[m]["std"] for m in methods_rauc]
    bar_colors_rauc = [METHOD_COLORS.get(m, DEFAULT_COLOR) for m in methods_rauc]

    bars2 = ax2.bar(methods_rauc, means_rauc, yerr=stds_rauc, capsize=4,
                    color=bar_colors_rauc, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax2.set_title(f"RAUC Score Comparison ({title_prefix})", fontweight="bold")
    ax2.set_ylabel("Mean RAUC Score")
    ax2.set_ylim(0.0, max(max(means_rauc) + 0.05, 0.20))
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    for bar, m, s in zip(bars2, means_rauc, stds_rauc):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.002,
                 f"{m:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # ── Panel 3: APFD Multi-Run Boxplot ─────────────────────────────────────
    if has_sig:
        ax3 = axes[1, 0]
        data_box = [all_apfd[m] for m in methods_apfd]
        bp = ax3.boxplot(data_box, tick_labels=methods_apfd, patch_artist=True, notch=False)
        for patch, color in zip(bp["boxes"], bar_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax3.set_title("APFD Score Distribution Across Runs", fontweight="bold")
        ax3.set_ylabel("APFD Score")
        ax3.tick_params(axis="x", rotation=30)
        ax3.grid(axis="y", linestyle=":", alpha=0.6)

        # ── Panel 4: Wilcoxon Mean Difference & Effect Size ─────────────────
        ax4 = axes[1, 1]
        baselines = [r.method_b for r in sig_results]
        mean_diffs = [r.mean_diff for r in sig_results]
        effects = [r.effect_size for r in sig_results]
        sig_flags = [r.significant for r in sig_results]

        y_pos = np.arange(len(baselines))
        bar_colors_sig = ["#16A34A" if s else "#DC2626" for s in sig_flags]

        bars4 = ax4.barh(y_pos, mean_diffs, color=bar_colors_sig, alpha=0.8, edgecolor="black")
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(baselines)
        ax4.axvline(0, color="black", linestyle="-", linewidth=0.8)
        ax4.set_title("Wilcoxon Mean Δ (CUI-MTP vs Baselines)", fontweight="bold")
        ax4.set_xlabel("Mean APFD Difference (Positive = CUI-MTP Better)")
        ax4.grid(axis="x", linestyle=":", alpha=0.6)

        for bar, diff, eff, sig in zip(bars4, mean_diffs, effects, sig_flags):
            sig_str = "✓ Sig" if sig else "✗ Not Sig"
            ha = "left" if diff >= 0 else "right"
            offset = 0.0005 if diff >= 0 else -0.0005
            ax4.text(diff + offset, bar.get_y() + bar.get_height() / 2,
                     f" {diff:+.4f} ({sig_str}, δ={eff:.2f})",
                     va="center", ha=ha, fontsize=8, fontweight="bold")

    plt.tight_layout()

    if save_png_path:
        fig.savefig(save_png_path, bbox_inches="tight", dpi=300)
    if save_pdf_path:
        fig.savefig(save_pdf_path, bbox_inches="tight")

    if show_plots:
        try:
            plt.show()
        except Exception:
            pass

    return fig


def generate_pdf_report(
    dataset_name: str,
    arch_name: str,
    n_runs: int,
    n_test: int,
    apfd_summary: Dict[str, Dict[str, float]],
    rauc_summary: Dict[str, Dict[str, float]],
    sig_results: Optional[List[Any]],
    plot_image_path: Optional[Path],
    output_pdf_path: Path,
) -> None:
    """Generate professional PDF report with the 3 tables and embedded matplotlib figures."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=15,
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1F2937"),
        spaceBefore=12,
        spaceAfter=8,
    )

    cell_bold = ParagraphStyle("CellBold", fontName="Helvetica-Bold", fontSize=9, leading=11, textColor=colors.HexColor("#1F2937"))
    cell_normal = ParagraphStyle("CellNormal", fontName="Helvetica", fontSize=9, leading=11, textColor=colors.HexColor("#374151"))
    cell_center = ParagraphStyle("CellCenter", fontName="Helvetica", fontSize=9, leading=11, alignment=1, textColor=colors.HexColor("#374151"))
    cell_sig_yes = ParagraphStyle("CellSigYes", fontName="Helvetica-Bold", fontSize=9, leading=11, alignment=1, textColor=colors.HexColor("#059669"))
    cell_sig_no = ParagraphStyle("CellSigNo", fontName="Helvetica-Bold", fontSize=9, leading=11, alignment=1, textColor=colors.HexColor("#DC2626"))

    story = []

    # ── Title & Metadata Banner ──────────────────────────────────────────────
    story.append(Paragraph("CUI-MTP Experiment Results Report", title_style))
    meta_text = (
        f"<b>Dataset:</b> {dataset_name.upper()} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<b>Architecture:</b> {arch_name} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<b>Independent Runs:</b> {n_runs} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"<b>Test Samples:</b> {n_test}"
    )
    story.append(Paragraph(meta_text, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#3B82F6"), spaceAfter=15))

    # ── Table 1: APFD Multi-Run Results ─────────────────────────────────────
    story.append(Paragraph("Table 1: Multi-Run Results — APFD (Average Percentage of Faults Detected)", heading_style))
    table1_data = [[
        Paragraph("<b>Method</b>", cell_bold),
        Paragraph("<b>Mean</b>", cell_bold),
        Paragraph("<b>Std</b>", cell_bold),
        Paragraph("<b>Min</b>", cell_bold),
        Paragraph("<b>Max</b>", cell_bold),
    ]]

    sorted_apfd = sorted(apfd_summary.items(), key=lambda x: -x[1]["mean"])
    for method, s in sorted_apfd:
        is_cui = method == "CUI-MTP"
        p_style = cell_bold if is_cui else cell_normal
        table1_data.append([
            Paragraph(f"<b>{method}</b>" if is_cui else method, p_style),
            Paragraph(f"{s['mean']:.4f}", p_style),
            Paragraph(f"{s['std']:.4f}", p_style),
            Paragraph(f"{s['min']:.4f}", p_style),
            Paragraph(f"{s['max']:.4f}", p_style),
        ])

    t1 = Table(table1_data, colWidths=[160, 80, 80, 80, 80])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t1)
    story.append(Spacer(1, 15))

    # ── Table 2: RAUC Multi-Run Results ─────────────────────────────────────
    story.append(Paragraph("Table 2: Multi-Run Results — RAUC (Rank-based Area Under Curve)", heading_style))
    table2_data = [[
        Paragraph("<b>Method</b>", cell_bold),
        Paragraph("<b>Mean</b>", cell_bold),
        Paragraph("<b>Std</b>", cell_bold),
        Paragraph("<b>Min</b>", cell_bold),
        Paragraph("<b>Max</b>", cell_bold),
    ]]

    sorted_rauc = sorted(rauc_summary.items(), key=lambda x: -x[1]["mean"])
    for method, s in sorted_rauc:
        is_cui = method == "CUI-MTP"
        p_style = cell_bold if is_cui else cell_normal
        table2_data.append([
            Paragraph(f"<b>{method}</b>" if is_cui else method, p_style),
            Paragraph(f"{s['mean']:.4f}", p_style),
            Paragraph(f"{s['std']:.4f}", p_style),
            Paragraph(f"{s['min']:.4f}", p_style),
            Paragraph(f"{s['max']:.4f}", p_style),
        ])

    t2 = Table(table2_data, colWidths=[160, 80, 80, 80, 80])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 15))

    # ── Table 3: Statistical Significance Table ─────────────────────────────
    if sig_results and len(sig_results) > 0:
        story.append(Paragraph("Table 3: Statistical Significance Table (Wilcoxon Signed-Rank Test)", heading_style))
        table3_data = [[
            Paragraph("<b>Baseline</b>", cell_bold),
            Paragraph("<b>Mean Δ</b>", cell_bold),
            Paragraph("<b>Statistic</b>", cell_bold),
            Paragraph("<b>p-value</b>", cell_bold),
            Paragraph("<b>Sig?</b>", cell_bold),
            Paragraph("<b>Effect (Cliff's δ)</b>", cell_bold),
        ]]

        for r in sig_results:
            sig_p = cell_sig_yes if r.significant else cell_sig_no
            sig_str = "✓ YES" if r.significant else "✗ NO"
            table3_data.append([
                Paragraph(r.method_b, cell_normal),
                Paragraph(f"{r.mean_diff:+.4f}", cell_center),
                Paragraph(f"{r.statistic:.2f}", cell_center),
                Paragraph(f"{r.p_value:.4f}", cell_center),
                Paragraph(sig_str, sig_p),
                Paragraph(f"{r.effect_size:+.4f}", cell_center),
            ])

        t3 = Table(table3_data, colWidths=[120, 75, 75, 75, 65, 110])
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF3C7")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#92400E")),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FDE68A")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFFBEB")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t3)
        story.append(Spacer(1, 15))

    # ── Embedded Matplotlib Visualizations ───────────────────────────────────
    if plot_image_path and plot_image_path.exists():
        story.append(Paragraph("Visual Evaluation & Performance Charts", heading_style))
        story.append(Spacer(1, 5))
        # Responsive image width fitting printable page width (~540 pt)
        img = Image(str(plot_image_path), width=530, height=400)
        story.append(img)

    doc.build(story)
