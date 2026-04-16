"""Python-side helpers for the ins_fusion_lab scaffold."""

from .analysis import (
    format_summary_report,
    history_to_dataframe,
    plot_core_panels,
    plot_window_panels,
    run_log_files,
    slice_dataframe_by_time,
    summarize_history,
)
from .replay import describe_project

__all__ = [
    "describe_project",
    "format_summary_report",
    "history_to_dataframe",
    "plot_core_panels",
    "plot_window_panels",
    "run_log_files",
    "slice_dataframe_by_time",
    "summarize_history",
]
