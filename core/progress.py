"""
core/progress.py — Verbose Progress Reporter
=============================================
Lightweight stage-level progress reporter that prints timestamped banners
and optional per-step counters to stdout.  All existing logger.* calls are
preserved unchanged; this adds a parallel user-facing layer that is visible
regardless of log level.

Usage::

    from core.progress import ProgressReporter

    pr = ProgressReporter(total_stages=4, command="run-comparison")
    pr.start()

    with pr.stage("Loading dataset"):
        images, labels = load_cifar10(...)

    with pr.stage("Loading model"):
        model = load_model(...)

    with pr.stage("Multi-run experiment", total_steps=n_runs) as s:
        for run in range(n_runs):
            s.step(f"Run {run + 1}/{n_runs}")
            ...

    pr.finish()
"""

import sys
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Optional


# ── ANSI colour helpers (auto-disabled on non-TTY) ──────────────────────────

def _supports_colour() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


_USE_COLOUR = _supports_colour()

_C = {
    "reset":  "\033[0m"  if _USE_COLOUR else "",
    "bold":   "\033[1m"  if _USE_COLOUR else "",
    "dim":    "\033[2m"  if _USE_COLOUR else "",
    "cyan":   "\033[36m" if _USE_COLOUR else "",
    "green":  "\033[32m" if _USE_COLOUR else "",
    "yellow": "\033[33m" if _USE_COLOUR else "",
    "blue":   "\033[34m" if _USE_COLOUR else "",
    "magenta":"\033[35m" if _USE_COLOUR else "",
    "red":    "\033[31m" if _USE_COLOUR else "",
}


def _ts() -> str:
    """Return current time as [HH:MM:SS]."""
    return datetime.now().strftime("%H:%M:%S")


def _fmt(text: str, *codes: str) -> str:
    prefix = "".join(_C[c] for c in codes)
    return f"{prefix}{text}{_C['reset']}" if prefix else text


# ── StepTracker returned by stage context manager ───────────────────────────

class StepTracker:
    """Tracks individual steps within a stage."""

    def __init__(self, stage_label: str, total_steps: Optional[int] = None) -> None:
        self._label = stage_label
        self._total = total_steps
        self._current = 0

    def step(self, description: str = "") -> None:
        """Print a step update inside the current stage."""
        self._current += 1
        if self._total is not None:
            counter = f"[{self._current}/{self._total}]"
        else:
            counter = f"[{self._current}]"
        ts = _fmt(f"[{_ts()}]", "dim")
        ctr = _fmt(counter, "cyan", "bold")
        desc = _fmt(description, "dim") if description else ""
        sep = "  " if description else ""
        print(f"  {ts} {ctr}{sep}{desc}", flush=True)

    def substep(self, description: str) -> None:
        """Print a sub-step without incrementing counter."""
        ts = _fmt(f"[{_ts()}]", "dim")
        arrow = _fmt("   →", "dim")
        desc = _fmt(description, "dim")
        print(f"  {ts} {arrow} {desc}", flush=True)


# ── Main ProgressReporter ────────────────────────────────────────────────────

class ProgressReporter:
    """
    Stage-based progress reporter for experiment scripts.

    Args:
        total_stages: Expected number of stages (for display only).
        command: Name of the running command (displayed in header).
        verbose: If False, all output is suppressed (pass-through no-op).
    """

    def __init__(
        self,
        total_stages: int,
        command: str = "",
        verbose: bool = True,
    ) -> None:
        self.total_stages = total_stages
        self.command = command
        self.verbose = verbose
        self._stage_idx = 0
        self._run_start: float = 0.0

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """Print a header banner when the command starts."""
        if not self.verbose:
            return
        self._run_start = time.perf_counter()
        width = 62
        cmd_label = f"  {self.command}  " if self.command else ""
        header = (
            f"\n{_fmt('═' * width, 'cyan', 'bold')}\n"
            f"  {_fmt('▶  ' + cmd_label, 'bold', 'cyan')}  "
            f"{_fmt(_ts(), 'dim')}\n"
            f"{_fmt('═' * width, 'cyan', 'bold')}"
        )
        print(header, flush=True)

    def finish(self, extra: str = "") -> None:
        """Print a footer with total elapsed time."""
        if not self.verbose:
            return
        elapsed = time.perf_counter() - self._run_start
        width = 62
        time_str = _fmt(f"{elapsed:.1f}s", "bold", "green")
        extra_str = _fmt(f"  {extra}", "dim") if extra else ""
        footer = (
            f"{_fmt('─' * width, 'dim')}\n"
            f"  {_fmt('✓ Done', 'bold', 'green')}  total {time_str}{extra_str}\n"
            f"{_fmt('═' * width, 'cyan', 'bold')}\n"
        )
        print(footer, flush=True)

    # ── Stage context manager ───────────────────────────────────────────────

    @contextmanager
    def stage(self, label: str, total_steps: Optional[int] = None):
        """
        Context manager for a named stage.

        Yields a :class:`StepTracker` that can report per-step updates.

        Example::

            with pr.stage("Loading dataset") as s:
                for i, batch in enumerate(batches):
                    s.step(f"batch {i}")
                    process(batch)
        """
        if not self.verbose:
            tracker = StepTracker(label, total_steps)
            yield tracker
            return

        self._stage_idx += 1
        stage_num = f"Stage {self._stage_idx}/{self.total_stages}"
        t0 = time.perf_counter()

        ts = _fmt(f"[{_ts()}]", "dim")
        stage_badge = _fmt(f"[{stage_num}]", "magenta", "bold")
        label_str = _fmt(label, "bold")
        print(f"\n{ts} {stage_badge} {label_str}", flush=True)

        tracker = StepTracker(label, total_steps)
        try:
            yield tracker
        finally:
            elapsed = time.perf_counter() - t0
            ts2 = _fmt(f"[{_ts()}]", "dim")
            check = _fmt("✓", "green", "bold")
            done_str = _fmt(f"{stage_num} complete", "dim")
            time_str = _fmt(f"{elapsed:.2f}s", "green")
            print(f"  {ts2} {check} {done_str} — {time_str}", flush=True)

    # ── Inline print helpers ────────────────────────────────────────────────

    def info(self, message: str) -> None:
        """Print an inline informational note (no stage context needed)."""
        if not self.verbose:
            return
        ts = _fmt(f"[{_ts()}]", "dim")
        bullet = _fmt("•", "blue")
        print(f"  {ts} {bullet} {message}", flush=True)

    def warn(self, message: str) -> None:
        """Print an inline warning note."""
        if not self.verbose:
            return
        ts = _fmt(f"[{_ts()}]", "dim")
        bullet = _fmt("⚠", "yellow")
        msg = _fmt(message, "yellow")
        print(f"  {ts} {bullet} {msg}", flush=True)

    def result(self, label: str, value) -> None:
        """Print a key=value result line."""
        if not self.verbose:
            return
        ts = _fmt(f"[{_ts()}]", "dim")
        key = _fmt(f"{label}:", "bold")
        val = _fmt(str(value), "cyan")
        print(f"  {ts}   {key} {val}", flush=True)
