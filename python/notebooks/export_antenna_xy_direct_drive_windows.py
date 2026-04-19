"""抽取 device->GNSS antenna x/y 的 direct-drive 窗口并导出局部诊断。"""

from __future__ import annotations

import argparse
import math
import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

_MATPLOTLIB_CJK_FONT_NAME: str | None = None


DEFAULT_INPUT_CSV = (
    PROJECT_ROOT /
    "artifacts" /
    "antenna_xy_state_analysis_zero_init" /
    "antenna_xy_state_full.csv"
)


def _prepare_matplotlib_cache_dir() -> Path:
    if "MPLCONFIGDIR" in os.environ and os.environ["MPLCONFIGDIR"].strip():
        cache_dir = Path(os.environ["MPLCONFIGDIR"]).expanduser()
    else:
        cache_dir = Path.cwd() / ".mpl-cache"
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _configure_matplotlib_fonts():
    global _MATPLOTLIB_CJK_FONT_NAME

    import matplotlib
    from matplotlib import font_manager

    if _MATPLOTLIB_CJK_FONT_NAME is not None:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [
            _MATPLOTLIB_CJK_FONT_NAME,
            "DejaVu Sans",
        ]
        matplotlib.rcParams["axes.unicode_minus"] = False
        return _MATPLOTLIB_CJK_FONT_NAME

    preferred_candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Songti SC",
        "STHeiti",
        "Heiti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
    ]
    if "INS_FUSION_MPL_FONT" in os.environ and os.environ["INS_FUSION_MPL_FONT"].strip():
        preferred_candidates.insert(0, os.environ["INS_FUSION_MPL_FONT"].strip())

    available_font_names = {font.name for font in font_manager.fontManager.ttflist}
    selected_font = "DejaVu Sans"
    for candidate in preferred_candidates:
        if candidate in available_font_names:
            selected_font = candidate
            break

    _MATPLOTLIB_CJK_FONT_NAME = selected_font
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [selected_font, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return selected_font


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="抽取 antenna x/y direct-drive 窗口并导出局部诊断"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="export_antenna_xy_state_analysis.py 导出的 full CSV",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-tag", type=str, default="")
    parser.add_argument(
        "--source",
        choices=("velocity", "position"),
        default="velocity",
        help="分析哪条 GNSS 正门在直接推动 antenna x/y，默认 velocity",
    )
    parser.add_argument(
        "--window-gap-s",
        type=float,
        default=1.5,
        help="相邻 direct-drive GNSS 样本超过这个时间间隔就切成新窗口，默认 1.5 s",
    )
    parser.add_argument(
        "--local-half-window-s",
        type=float,
        default=0.2,
        help="计算局部激励峰值时，两侧各看的时间窗长度，默认 0.2 s",
    )
    parser.add_argument(
        "--plot-context-pre-s",
        type=float,
        default=2.0,
        help="每个窗口画图时向前多看多少秒，默认 2 s",
    )
    parser.add_argument(
        "--plot-context-post-s",
        type=float,
        default=2.0,
        help="每个窗口画图时向后多看多少秒，默认 2 s",
    )
    parser.add_argument(
        "--turn-context-pad-s",
        type=float,
        default=2.0,
        help="判断这段是否真的在变 heading 时，窗口前后各额外看的时间长度，默认 2 s",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="默认导出前多少个最值得看的窗口图，默认 6",
    )
    parser.add_argument(
        "--meaningful-net-change-m",
        type=float,
        default=0.03,
        help="把窗口视为“确实在推状态”的净状态变化门槛，默认 0.03 m",
    )
    parser.add_argument(
        "--strong-net-change-m",
        type=float,
        default=0.05,
        help="把窗口视为“强推动”的净状态变化门槛，默认 0.05 m",
    )
    parser.add_argument(
        "--strong-efficiency",
        type=float,
        default=0.60,
        help="把窗口视为“强推动”的效率门槛，默认 0.60",
    )
    parser.add_argument(
        "--clear-turn-heading-change-deg",
        type=float,
        default=5.0,
        help="把窗口视为明显转弯的 heading 变化门槛，默认 5 deg",
    )
    parser.add_argument(
        "--mild-turn-heading-change-deg",
        type=float,
        default=2.0,
        help="把窗口视为轻微变向的 heading 变化门槛，默认 2 deg",
    )
    parser.add_argument(
        "--clear-turn-local-yaw-rate-radps",
        type=float,
        default=0.08,
        help="把窗口视为明显转弯的局部 yaw rate 门槛，默认 0.08 rad/s",
    )
    parser.add_argument(
        "--mild-turn-local-yaw-rate-radps",
        type=float,
        default=0.04,
        help="把窗口视为轻微变向的局部 yaw rate 门槛，默认 0.04 rad/s",
    )
    return parser.parse_args()


def _resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        directory_name = f"antenna_xy_{args.source}_direct_drive_windows"
        if args.output_tag.strip():
            directory_name += f"_{args.output_tag.strip()}"
        output_dir = PROJECT_ROOT / "artifacts" / directory_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _source_prefix(source: str) -> str:
    if source == "position":
        return "gnss_pos"
    return "gnss_vel"


def _source_label(source: str) -> str:
    if source == "position":
        return "GNSS position"
    return "GNSS velocity"


def _compute_local_peak(
    df: pd.DataFrame,
    *,
    source_column: str,
    output_column: str,
    half_window_s: float,
) -> None:
    times = df["time_s"].to_numpy()
    values = df[source_column].to_numpy()
    peaks: list[float] = []
    for current_time_s in times:
        left = times.searchsorted(current_time_s - half_window_s, side="left")
        right = times.searchsorted(current_time_s + half_window_s, side="right")
        if right <= left:
            peaks.append(0.0)
            continue
        peaks.append(float(values[left:right].max()))
    df[output_column] = peaks


def _classify_window(
    row: pd.Series,
    *,
    meaningful_net_change_m: float,
    strong_net_change_m: float,
    strong_efficiency: float,
) -> str:
    net_change = float(row["net_state_change_norm_m"])
    efficiency = float(row["state_change_efficiency"])
    if net_change >= strong_net_change_m and efficiency >= strong_efficiency:
        return "强推动"
    if net_change >= meaningful_net_change_m and efficiency >= 0.45:
        return "中等推动"
    if net_change < meaningful_net_change_m * 0.5:
        return "轻微扰动"
    return "混合/待查"


def _classify_turn_window(
    row: pd.Series,
    *,
    clear_turn_heading_change_deg: float,
    mild_turn_heading_change_deg: float,
    clear_turn_local_yaw_rate_radps: float,
    mild_turn_local_yaw_rate_radps: float,
) -> str:
    heading_change_deg = float(row["context_heading_change_deg"])
    heading_range_deg = float(row["context_heading_range_deg"])
    local_yaw_rate_radps = float(row["max_local_abs_yaw_rate_200ms_radps"])
    if (
        heading_change_deg >= clear_turn_heading_change_deg or
        heading_range_deg >= clear_turn_heading_change_deg or
        local_yaw_rate_radps >= clear_turn_local_yaw_rate_radps
    ):
        return "明显转弯"
    if (
        heading_change_deg >= mild_turn_heading_change_deg or
        heading_range_deg >= mild_turn_heading_change_deg or
        local_yaw_rate_radps >= mild_turn_local_yaw_rate_radps
    ):
        return "轻微变向"
    return "平顺/近直行"


def _build_focus_dataframe(
    df: pd.DataFrame,
    *,
    source: str,
    window_gap_s: float,
) -> pd.DataFrame:
    prefix = _source_prefix(source)
    focus_df = df[
        (df[f"{prefix}_attempted"] > 0) &
        (df[f"{prefix}_directly_drove_antenna_xy"])
    ].copy()
    focus_df["direct_drive_dx_norm_m"] = (
        focus_df[f"{prefix}_antenna_x_dx"] ** 2 +
        focus_df[f"{prefix}_antenna_y_dx"] ** 2
    ) ** 0.5
    focus_df["window_id"] = (
        focus_df["time_s"].diff().fillna(window_gap_s + 1.0) > window_gap_s
    ).cumsum()
    return focus_df


def _ensure_heading_columns(df: pd.DataFrame) -> None:
    if "yaw_unwrapped_rad" in df.columns and "yaw_unwrapped_deg" in df.columns:
        return

    if "yaw_rad" in df.columns:
        yaw_unwrapped_rad = np.unwrap(df["yaw_rad"].to_numpy(dtype=float))
    else:
        time_s = df["time_s"].to_numpy(dtype=float)
        yaw_rate_radps = df["yaw_rate_radps"].to_numpy(dtype=float)
        yaw_unwrapped_rad = np.zeros(len(df), dtype=float)
        if len(df) > 1:
            dt = np.diff(time_s, prepend=time_s[0])
            yaw_unwrapped_rad = np.cumsum(yaw_rate_radps * dt)

    df["yaw_unwrapped_rad"] = yaw_unwrapped_rad
    df["yaw_unwrapped_deg"] = np.degrees(yaw_unwrapped_rad)


def _heading_change_metrics(
    df: pd.DataFrame,
    *,
    start_time_s: float,
    end_time_s: float,
    context_pad_s: float,
) -> dict[str, float]:
    window_df = df[
        (df["time_s"] >= start_time_s) &
        (df["time_s"] <= end_time_s)
    ].copy()
    context_df = df[
        (df["time_s"] >= start_time_s - context_pad_s) &
        (df["time_s"] <= end_time_s + context_pad_s)
    ].copy()

    if window_df.empty:
        window_df = context_df.copy()
    if context_df.empty:
        context_df = window_df.copy()

    window_heading_change_deg = 0.0
    context_heading_change_deg = 0.0
    context_heading_range_deg = 0.0
    if not window_df.empty:
        window_heading_change_deg = abs(
            float(window_df["yaw_unwrapped_deg"].iloc[-1] - window_df["yaw_unwrapped_deg"].iloc[0])
        )
    if not context_df.empty:
        context_heading_change_deg = abs(
            float(
                context_df["yaw_unwrapped_deg"].iloc[-1] -
                context_df["yaw_unwrapped_deg"].iloc[0]
            )
        )
        context_heading_range_deg = float(
            context_df["yaw_unwrapped_deg"].max() - context_df["yaw_unwrapped_deg"].min()
        )

    return {
        "window_heading_change_deg": window_heading_change_deg,
        "context_heading_change_deg": context_heading_change_deg,
        "context_heading_range_deg": context_heading_range_deg,
    }


def _summarize_windows(
    df: pd.DataFrame,
    focus_df: pd.DataFrame,
    *,
    source: str,
    turn_context_pad_s: float,
    meaningful_net_change_m: float,
    strong_net_change_m: float,
    strong_efficiency: float,
    clear_turn_heading_change_deg: float,
    mild_turn_heading_change_deg: float,
    clear_turn_local_yaw_rate_radps: float,
    mild_turn_local_yaw_rate_radps: float,
) -> pd.DataFrame:
    summary_rows: list[dict[str, float | int | str]] = []
    prefix = _source_prefix(source)
    innovation_unit = "m" if source == "position" else "mps"

    for window_id, window_df in focus_df.groupby("window_id", sort=True):
        start_index = int(window_df.index[0])
        end_index = int(window_df.index[-1])
        start_row = df.loc[start_index]
        end_row = df.loc[end_index]

        start_x = float(start_row["device_to_gnss_antenna_x_state_m"])
        start_y = float(start_row["device_to_gnss_antenna_y_state_m"])
        end_x = float(end_row["device_to_gnss_antenna_x_state_m"])
        end_y = float(end_row["device_to_gnss_antenna_y_state_m"])
        delta_x = end_x - start_x
        delta_y = end_y - start_y
        net_state_change_norm_m = math.hypot(delta_x, delta_y)

        start_std_norm_m = math.hypot(
            float(start_row["device_to_gnss_antenna_x_state_std_m"]),
            float(start_row["device_to_gnss_antenna_y_state_std_m"]),
        )
        end_std_norm_m = math.hypot(
            float(end_row["device_to_gnss_antenna_x_state_std_m"]),
            float(end_row["device_to_gnss_antenna_y_state_std_m"]),
        )
        std_norm_drop_m = start_std_norm_m - end_std_norm_m

        sum_abs_dx_norm_m = float(window_df["direct_drive_dx_norm_m"].sum())
        state_change_efficiency = (
            net_state_change_norm_m / sum_abs_dx_norm_m
            if sum_abs_dx_norm_m > 1e-12
            else 0.0
        )
        heading_metrics = _heading_change_metrics(
            df,
            start_time_s=float(window_df["time_s"].iloc[0]),
            end_time_s=float(window_df["time_s"].iloc[-1]),
            context_pad_s=turn_context_pad_s,
        )

        row = {
            "window_id": int(window_id),
            "start_event_index": start_index,
            "end_event_index": end_index,
            "start_timestamp_ms": int(window_df["timestamp_ms"].iloc[0]),
            "end_timestamp_ms": int(window_df["timestamp_ms"].iloc[-1]),
            "start_time_s": float(window_df["time_s"].iloc[0]),
            "end_time_s": float(window_df["time_s"].iloc[-1]),
            "duration_s": float(window_df["time_s"].iloc[-1] - window_df["time_s"].iloc[0]),
            "sample_count": int(len(window_df)),
            "sum_abs_dx_x_m": float(window_df[f"{prefix}_antenna_x_dx"].abs().sum()),
            "sum_abs_dx_y_m": float(window_df[f"{prefix}_antenna_y_dx"].abs().sum()),
            "sum_abs_dx_norm_m": sum_abs_dx_norm_m,
            "max_abs_dx_norm_m": float(window_df["direct_drive_dx_norm_m"].max()),
            "mean_abs_dx_norm_m": float(window_df["direct_drive_dx_norm_m"].mean()),
            "start_state_x_m": start_x,
            "start_state_y_m": start_y,
            "end_state_x_m": end_x,
            "end_state_y_m": end_y,
            "delta_state_x_m": delta_x,
            "delta_state_y_m": delta_y,
            "net_state_change_norm_m": net_state_change_norm_m,
            "state_change_efficiency": state_change_efficiency,
            "start_std_norm_m": start_std_norm_m,
            "end_std_norm_m": end_std_norm_m,
            "std_norm_drop_m": std_norm_drop_m,
            f"mean_{prefix}_nis": float(window_df[f"{prefix}_nis"].mean()),
            f"p90_{prefix}_nis": float(window_df[f"{prefix}_nis"].quantile(0.9)),
            f"mean_{prefix}_innovation_norm_{innovation_unit}": float(
                window_df[f"{prefix}_innovation_norm"].mean()
            ),
            f"p90_{prefix}_innovation_norm_{innovation_unit}": float(
                window_df[f"{prefix}_innovation_norm"].quantile(0.9)
            ),
            "max_local_abs_yaw_rate_200ms_radps": float(
                window_df["local_abs_yaw_rate_200ms_radps"].max()
            ),
            "mean_local_abs_yaw_rate_200ms_radps": float(
                window_df["local_abs_yaw_rate_200ms_radps"].mean()
            ),
            "max_local_abs_lateral_accel_200ms_mps2": float(
                window_df["local_abs_lateral_accel_200ms_mps2"].max()
            ),
            "mean_local_abs_lateral_accel_200ms_mps2": float(
                window_df["local_abs_lateral_accel_200ms_mps2"].mean()
            ),
            "note_sample": str(window_df["note"].iloc[0]),
        }
        row.update(heading_metrics)
        row["window_label"] = _classify_window(
            pd.Series(row),
            meaningful_net_change_m=meaningful_net_change_m,
            strong_net_change_m=strong_net_change_m,
            strong_efficiency=strong_efficiency,
        )
        row["turn_label"] = _classify_turn_window(
            pd.Series(row),
            clear_turn_heading_change_deg=clear_turn_heading_change_deg,
            mild_turn_heading_change_deg=mild_turn_heading_change_deg,
            clear_turn_local_yaw_rate_radps=clear_turn_local_yaw_rate_radps,
            mild_turn_local_yaw_rate_radps=mild_turn_local_yaw_rate_radps,
        )
        summary_rows.append(row)

    return pd.DataFrame(summary_rows).sort_values(
        ["sum_abs_dx_norm_m", "net_state_change_norm_m"],
        ascending=[False, False],
    )


def _detail_columns(source: str) -> list[str]:
    prefix = _source_prefix(source)
    columns = [
        "event_index",
        "timestamp_ms",
        "time_s",
        "input_kind",
        "yaw_rad",
        "yaw_unwrapped_deg",
        f"{prefix}_attempted",
        f"{prefix}_accepted",
        f"{prefix}_nis",
        f"{prefix}_gate",
        f"{prefix}_innovation_norm",
        f"{prefix}_directly_drove_antenna_xy",
        f"{prefix}_antenna_x_dx",
        f"{prefix}_antenna_y_dx",
        f"{prefix}_measured_n",
        f"{prefix}_measured_e",
        f"{prefix}_predicted_n",
        f"{prefix}_predicted_e",
        "device_to_gnss_antenna_x_state_m",
        "device_to_gnss_antenna_y_state_m",
        "device_to_gnss_antenna_x_state_std_m",
        "device_to_gnss_antenna_y_state_std_m",
        "local_abs_yaw_rate_200ms_radps",
        "local_abs_lateral_accel_200ms_mps2",
        "wheel_applied",
        "nhc_applied",
        "note",
    ]
    if source == "velocity":
        columns.extend(
            [
                "gnss_vel_measured_speed_xy_mps",
                "gnss_vel_predicted_speed_xy_mps",
            ]
        )
    return columns


def _plot_window(
    context_df: pd.DataFrame,
    direct_drive_df: pd.DataFrame,
    summary_row: pd.Series,
    *,
    source: str,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    prefix = _source_prefix(source)
    source_label = _source_label(source)

    figure, axes = plt.subplots(3, 1, figsize=(14, 11), constrained_layout=True)
    title = textwrap.dedent(
        f"""
        {source_label} direct-drive window {int(summary_row['window_id'])} | {summary_row['window_label']} | {summary_row['turn_label']}
        sum|dx|={summary_row['sum_abs_dx_norm_m']:.3f} m, net_state_change={summary_row['net_state_change_norm_m']:.3f} m,
        efficiency={summary_row['state_change_efficiency']:.2f}, local_yaw_max={summary_row['max_local_abs_yaw_rate_200ms_radps']:.3f} rad/s,
        context_heading_change={summary_row['context_heading_change_deg']:.2f} deg, heading_range={summary_row['context_heading_range_deg']:.2f} deg
        """
    ).strip()
    figure.suptitle(title)

    axes[0].plot(
        context_df["time_s"],
        context_df["device_to_gnss_antenna_x_state_m"],
        color="#1f77b4",
        linewidth=1.2,
        label="antenna x state",
    )
    axes[0].plot(
        context_df["time_s"],
        context_df["device_to_gnss_antenna_y_state_m"],
        color="#d62728",
        linewidth=1.2,
        label="antenna y state",
    )
    axes[0].scatter(
        direct_drive_df["time_s"],
        direct_drive_df["device_to_gnss_antenna_x_state_m"],
        color="#1f77b4",
        s=18,
        alpha=0.9,
    )
    axes[0].scatter(
        direct_drive_df["time_s"],
        direct_drive_df["device_to_gnss_antenna_y_state_m"],
        color="#d62728",
        s=18,
        alpha=0.9,
    )
    axes[0].set_title("antenna x/y 状态")
    axes[0].set_ylabel("m")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(
        direct_drive_df["time_s"],
        direct_drive_df[f"{prefix}_antenna_x_dx"],
        color="#1f77b4",
        linewidth=1.1,
        marker="o",
        markersize=3.5,
        label="dx_x",
    )
    axes[1].plot(
        direct_drive_df["time_s"],
        direct_drive_df[f"{prefix}_antenna_y_dx"],
        color="#d62728",
        linewidth=1.1,
        marker="o",
        markersize=3.5,
        label="dx_y",
    )
    nis_axis = axes[1].twinx()
    nis_axis.plot(
        direct_drive_df["time_s"],
        direct_drive_df[f"{prefix}_nis"],
        color="#9467bd",
        linewidth=1.0,
        alpha=0.9,
        label=f"{prefix}_nis",
    )
    axes[1].set_title(f"{source_label} 对 antenna x/y 的单步校正")
    axes[1].set_ylabel("dx [m]")
    nis_axis.set_ylabel("NIS")
    axes[1].grid(True, alpha=0.3)
    left_handles, left_labels = axes[1].get_legend_handles_labels()
    right_handles, right_labels = nis_axis.get_legend_handles_labels()
    axes[1].legend(left_handles + right_handles, left_labels + right_labels, loc="best")

    axes[2].plot(
        context_df["time_s"],
        context_df["local_abs_yaw_rate_200ms_radps"],
        color="#8c564b",
        linewidth=1.2,
        label="local |yaw rate|",
    )
    axes[2].plot(
        context_df["time_s"],
        context_df["local_abs_lateral_accel_200ms_mps2"],
        color="#2ca02c",
        linewidth=1.2,
        label="local |lateral accel|",
    )
    yaw_axis = axes[2].twinx()
    yaw_axis.plot(
        context_df["time_s"],
        context_df["yaw_unwrapped_deg"],
        color="#7f7f7f",
        linewidth=1.0,
        alpha=0.8,
        label="yaw unwrap [deg]",
    )
    axes[2].set_title("窗口附近激励")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylabel("excitation")
    yaw_axis.set_ylabel("yaw [deg]")
    left_handles, left_labels = axes[2].get_legend_handles_labels()
    right_handles, right_labels = yaw_axis.get_legend_handles_labels()
    axes[2].legend(left_handles + right_handles, left_labels + right_labels, loc="best")

    for axis in axes:
        axis.axvline(
            float(summary_row["start_time_s"]),
            color="#7f7f7f",
            linestyle="--",
            linewidth=1.0,
        )
        axis.axvline(
            float(summary_row["end_time_s"]),
            color="#7f7f7f",
            linestyle="--",
            linewidth=1.0,
        )

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    output_dir = _resolve_output_dir(args)
    detail_dir = output_dir / "window_details"
    plot_dir = output_dir / "window_plots"
    detail_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    source_label = _source_label(args.source)

    full_df = pd.read_csv(args.input_csv)
    _ensure_heading_columns(full_df)
    full_df["abs_lateral_accel_mps2"] = full_df["lateral_accel_mps2"].abs()
    _compute_local_peak(
        full_df,
        source_column="abs_yaw_rate_radps",
        output_column="local_abs_yaw_rate_200ms_radps",
        half_window_s=args.local_half_window_s,
    )
    _compute_local_peak(
        full_df,
        source_column="abs_lateral_accel_mps2",
        output_column="local_abs_lateral_accel_200ms_mps2",
        half_window_s=args.local_half_window_s,
    )

    focus_df = _build_focus_dataframe(
        full_df,
        source=args.source,
        window_gap_s=args.window_gap_s,
    )
    if focus_df.empty:
        summary_txt_path = output_dir / "summary.txt"
        summary_txt_path.write_text(
            "\n".join(
                [
                    "=== antenna x/y direct-drive 窗口摘要 ===",
                    "",
                    f"没有找到 {source_label} direct-drive 样本。",
                    f"- input_csv: {args.input_csv}",
                ]
            ) + "\n",
            encoding="utf-8",
        )
        print(summary_txt_path.read_text(encoding="utf-8"), flush=True)
        return
    summary_df = _summarize_windows(
        full_df,
        focus_df,
        source=args.source,
        turn_context_pad_s=args.turn_context_pad_s,
        meaningful_net_change_m=args.meaningful_net_change_m,
        strong_net_change_m=args.strong_net_change_m,
        strong_efficiency=args.strong_efficiency,
        clear_turn_heading_change_deg=args.clear_turn_heading_change_deg,
        mild_turn_heading_change_deg=args.mild_turn_heading_change_deg,
        clear_turn_local_yaw_rate_radps=args.clear_turn_local_yaw_rate_radps,
        mild_turn_local_yaw_rate_radps=args.mild_turn_local_yaw_rate_radps,
    )
    summary_csv_path = output_dir / "direct_drive_window_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    top_windows_df = summary_df.head(max(args.top_k, 0)).copy()
    top_csv_path = output_dir / "top_direct_drive_windows.csv"
    top_windows_df.to_csv(top_csv_path, index=False)

    for _, summary_row in top_windows_df.iterrows():
        window_id = int(summary_row["window_id"])
        context_df = full_df[
            (full_df["time_s"] >= float(summary_row["start_time_s"]) - args.plot_context_pre_s) &
            (full_df["time_s"] <= float(summary_row["end_time_s"]) + args.plot_context_post_s)
        ].copy()
        direct_drive_df = focus_df[focus_df["window_id"] == window_id].copy()
        detail_csv_path = detail_dir / f"window_{window_id:03d}.csv"
        detail_df = context_df[_detail_columns(args.source)].copy()
        detail_df.to_csv(detail_csv_path, index=False)
        plot_path = plot_dir / f"window_{window_id:03d}.png"
        _plot_window(
            context_df,
            direct_drive_df,
            summary_row,
            source=args.source,
            output_path=plot_path,
        )

    strong_count = int((summary_df["window_label"] == "强推动").sum())
    medium_count = int((summary_df["window_label"] == "中等推动").sum())
    mild_count = int((summary_df["window_label"] == "轻微扰动").sum())
    mixed_count = int((summary_df["window_label"] == "混合/待查").sum())
    meaningful_count = int(
        (summary_df["net_state_change_norm_m"] >= args.meaningful_net_change_m).sum()
    )
    high_excitation_weak_change_count = int(
        (
            (summary_df["max_local_abs_yaw_rate_200ms_radps"] >= 0.20) &
            (summary_df["net_state_change_norm_m"] < args.meaningful_net_change_m)
        ).sum()
    )
    clear_turn_window_count = int((summary_df["turn_label"] == "明显转弯").sum())
    mild_turn_window_count = int((summary_df["turn_label"] == "轻微变向").sum())
    smooth_window_count = int((summary_df["turn_label"] == "平顺/近直行").sum())
    clear_turn_sample_count = int(
        summary_df.loc[summary_df["turn_label"] == "明显转弯", "sample_count"].sum()
    )
    mild_turn_sample_count = int(
        summary_df.loc[summary_df["turn_label"] == "轻微变向", "sample_count"].sum()
    )
    smooth_sample_count = int(
        summary_df.loc[summary_df["turn_label"] == "平顺/近直行", "sample_count"].sum()
    )
    direct_drive_sample_count = len(focus_df)
    turn_sample_ratio = (
        (clear_turn_sample_count + mild_turn_sample_count) / direct_drive_sample_count
        if direct_drive_sample_count > 0
        else 0.0
    )

    summary_lines = [
        "=== antenna x/y direct-drive 窗口摘要 ===",
        "",
        "=== 这份诊断在看什么（大白话） ===",
        f"- 这次专门看的不是 {source_label} 有没有给 antenna x/y 打非零校正量，而是这些样本是不是主要落在真正有 heading 变化的几段里。",
        "- 如果绝大多数样本都落在“明显转弯 / 轻微变向”窗口，说明 supervisor 这道门大体开在了该开的地方。",
        "- 如果还有不少样本落在“平顺/近直行”窗口，就说明这道门还偏宽，下一步更应该继续收 supervisor 条件，而不是急着动滤波主方程。",
        "- 这里用两类东西判断是不是在转弯：一是窗口附近的 heading 变化量，二是局部 |yaw rate| 峰值。",
        "",
        "=== 输入 / 输出 ===",
        f"- input_csv: {args.input_csv}",
        f"- source: {args.source} ({source_label})",
        f"- summary_csv: {summary_csv_path}",
        f"- top_windows_csv: {top_csv_path}",
        f"- detail_dir: {detail_dir}",
        f"- plot_dir: {plot_dir}",
        "",
        "=== 全局统计 ===",
        f"- direct_drive_sample_count: {direct_drive_sample_count}",
        f"- direct_drive_window_count: {len(summary_df)}",
        f"- window_gap_s: {args.window_gap_s:.2f}",
        f"- turn_context_pad_s: {args.turn_context_pad_s:.2f}",
        f"- top_k_plotted: {len(top_windows_df)}",
        f"- meaningful_window_count(net_change >= {args.meaningful_net_change_m:.3f} m): {meaningful_count}",
        f"- strong_window_count: {strong_count}",
        f"- medium_window_count: {medium_count}",
        f"- mild_window_count: {mild_count}",
        f"- mixed_window_count: {mixed_count}",
        f"- high_excitation_but_weak_change_count(|yaw|>=0.20 and net_change<{args.meaningful_net_change_m:.3f} m): {high_excitation_weak_change_count}",
        f"- clear_turn_window_count: {clear_turn_window_count}",
        f"- mild_turn_window_count: {mild_turn_window_count}",
        f"- smooth_window_count: {smooth_window_count}",
        f"- clear_turn_sample_count: {clear_turn_sample_count}",
        f"- mild_turn_sample_count: {mild_turn_sample_count}",
        f"- smooth_window_sample_count: {smooth_sample_count}",
        f"- turn_like_sample_ratio(clear+mild): {turn_sample_ratio:.3f}",
        "",
        "=== Top 窗口（按 sum|dx| 排序） ===",
    ]

    for _, row in top_windows_df.iterrows():
        summary_lines.append(
            "- "
            f"window={int(row['window_id'])}, label={row['window_label']}, turn={row['turn_label']}, "
            f"time=[{row['start_time_s']:.3f}, {row['end_time_s']:.3f}] s, "
            f"samples={int(row['sample_count'])}, "
            f"sum|dx|={row['sum_abs_dx_norm_m']:.4f} m, "
            f"net_change={row['net_state_change_norm_m']:.4f} m, "
            f"efficiency={row['state_change_efficiency']:.2f}, "
            f"std_drop={row['std_norm_drop_m']:.4f} m, "
            f"heading_change={row['context_heading_change_deg']:.2f} deg, "
            f"heading_range={row['context_heading_range_deg']:.2f} deg, "
            f"yaw_max={row['max_local_abs_yaw_rate_200ms_radps']:.3f} rad/s, "
            f"lat_max={row['max_local_abs_lateral_accel_200ms_mps2']:.3f} m/s^2"
        )

    summary_txt_path = output_dir / "summary.txt"
    summary_txt_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(summary_txt_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
