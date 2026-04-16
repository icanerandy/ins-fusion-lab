"""wheel speed 与高质量 GNSS speed 的一致性分析。

这个脚本专门回答一个非常具体的问题：
1. wheel speed 和 GNSS speed 原始上到底对不对得齐？
2. 它们之间有没有明显的固定比例偏差？
3. 有没有“整体慢半拍 / 快半拍”的时间延迟？
4. 最差短时失锁窗口附近，wheel 原始速度本身到底是不是已经偏了？

为什么这个问题值得单独做？
因为如果 raw wheel 和 raw GNSS 自己就不一致，
那我们后面去改 Kalman / ESKF / NHC，很多时候都是在错误方向上忙。

反过来，如果 raw wheel 和 raw GNSS 本身就已经高度一致，
那“融合后前向速度偏保守”这个问题就更像是模型层、门控层、
或者状态耦合层把本来没问题的输入处理坏了。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import ins_fusion_cpp as cpp
from ins_fusion.analysis import _configure_matplotlib_fonts, _prepare_matplotlib_cache_dir


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "speed_alignment_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 这里沿用短时失锁评估里已经验证过的一套“高质量参考 GNSS”门限。
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0

# lag 扫描范围。
# 负值表示“wheel 时间更早，需要往后平移才能和 GNSS 对齐”；
# 正值表示“wheel 时间更晚，需要往前取样才能和 GNSS 对齐”。
LAG_SCAN_MIN_S = -1.5
LAG_SCAN_MAX_S = 1.5
LAG_SCAN_STEP_S = 0.05

# 我们继续盯住当前最差短时失锁窗口的两个起点。
TRACKED_CASES = [
    ("h05_rank01", 1759196270495),
    ("h05_rank02", 1759196259507),
]
CASE_WINDOW_PRE_S = 8.0
CASE_WINDOW_POST_S = 10.0


@dataclass(frozen=True)
class AlignmentFitResult:
    lag_s: float
    alpha: float
    beta: float
    rmse_scale_mps: float
    rmse_affine_mps: float
    corr: float
    ratio_p10: float
    ratio_p50: float
    ratio_p90: float
    sample_count: int


def load_dataset() -> cpp.ReplayDataset:
    return cpp.load_replay_dataset(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        False,
    )


def build_wheel_dataframe(dataset: cpp.ReplayDataset) -> pd.DataFrame:
    rows = [
        {
            "timestamp_ms": sample.timestamp_ms,
            "time_s": sample.timestamp_ms * 1e-3,
            "wheel_speed_mps": sample.speed_mps,
        }
        for sample in dataset.wheel_speed_samples
        if sample.valid
    ]
    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        raise RuntimeError("wheel speed 数据为空")
    return dataframe


def build_good_gnss_speed_dataframe(dataset: cpp.ReplayDataset) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for measurement in dataset.local_gnss_measurements:
        if not (measurement.useful and measurement.has_velocity):
            continue
        if measurement.hdop > REFERENCE_MAX_HDOP:
            continue
        if measurement.satellites_used < REFERENCE_MIN_SATELLITES:
            continue

        gnss_speed_mps = float(
            np.hypot(
                measurement.velocity_ned_mps.x,
                measurement.velocity_ned_mps.y,
            )
        )
        if gnss_speed_mps < REFERENCE_MIN_SPEED_MPS:
            continue

        rows.append(
            {
                "timestamp_ms": measurement.timestamp_ms,
                "time_s": measurement.timestamp_ms * 1e-3,
                "gnss_speed_mps": gnss_speed_mps,
                "hdop": measurement.hdop,
                "satellites_used": measurement.satellites_used,
            }
        )

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        raise RuntimeError("找不到满足质量门限的 GNSS speed 样本")
    return dataframe


def fit_alignment(
    wheel_df: pd.DataFrame,
    gnss_df: pd.DataFrame,
    lag_s: float,
) -> AlignmentFitResult:
    wheel_time = wheel_df["time_s"].to_numpy(dtype=float)
    wheel_speed = wheel_df["wheel_speed_mps"].to_numpy(dtype=float)
    gnss_time = gnss_df["time_s"].to_numpy(dtype=float) + lag_s
    gnss_speed = gnss_df["gnss_speed_mps"].to_numpy(dtype=float)

    valid_mask = (gnss_time >= wheel_time[0]) & (gnss_time <= wheel_time[-1])
    if int(valid_mask.sum()) < 5:
        raise RuntimeError("有效对齐样本过少，无法拟合")

    aligned_wheel = np.interp(gnss_time[valid_mask], wheel_time, wheel_speed)
    aligned_gnss = gnss_speed[valid_mask]

    # scale-only:
    #   gnss ~= alpha * wheel
    #
    # 如果 alpha 明显偏离 1，就更像“固定比例偏差”。
    alpha = float(
        np.dot(aligned_wheel, aligned_gnss) /
        max(np.dot(aligned_wheel, aligned_wheel), 1e-12)
    )

    # affine:
    #   gnss ~= alpha * wheel + beta
    #
    # beta 用来检查是否存在“固定偏置”，例如始终差 0.5 m/s。
    beta = float(aligned_gnss.mean() - alpha * aligned_wheel.mean())

    pred_scale = alpha * aligned_wheel
    pred_affine = alpha * aligned_wheel + beta
    ratio = aligned_gnss / np.maximum(aligned_wheel, 1e-6)

    return AlignmentFitResult(
        lag_s=lag_s,
        alpha=alpha,
        beta=beta,
        rmse_scale_mps=float(np.sqrt(np.mean((pred_scale - aligned_gnss) ** 2))),
        rmse_affine_mps=float(np.sqrt(np.mean((pred_affine - aligned_gnss) ** 2))),
        corr=float(np.corrcoef(aligned_wheel, aligned_gnss)[0, 1]),
        ratio_p10=float(np.quantile(ratio, 0.10)),
        ratio_p50=float(np.quantile(ratio, 0.50)),
        ratio_p90=float(np.quantile(ratio, 0.90)),
        sample_count=int(valid_mask.sum()),
    )


def scan_lag(
    wheel_df: pd.DataFrame,
    gnss_df: pd.DataFrame,
) -> tuple[pd.DataFrame, AlignmentFitResult]:
    rows: list[dict[str, float | int]] = []
    best_result: AlignmentFitResult | None = None

    for lag_s in np.arange(LAG_SCAN_MIN_S, LAG_SCAN_MAX_S + 0.5 * LAG_SCAN_STEP_S, LAG_SCAN_STEP_S):
        fit = fit_alignment(wheel_df, gnss_df, float(lag_s))
        rows.append(
            {
                "lag_s": fit.lag_s,
                "alpha": fit.alpha,
                "beta": fit.beta,
                "rmse_scale_mps": fit.rmse_scale_mps,
                "rmse_affine_mps": fit.rmse_affine_mps,
                "corr": fit.corr,
                "ratio_p10": fit.ratio_p10,
                "ratio_p50": fit.ratio_p50,
                "ratio_p90": fit.ratio_p90,
                "sample_count": fit.sample_count,
            }
        )
        if best_result is None or fit.rmse_affine_mps < best_result.rmse_affine_mps:
            best_result = fit

    return pd.DataFrame(rows), best_result  # type: ignore[return-value]


def build_aligned_global_dataframe(
    wheel_df: pd.DataFrame,
    gnss_df: pd.DataFrame,
    lag_s: float,
) -> pd.DataFrame:
    wheel_time = wheel_df["time_s"].to_numpy(dtype=float)
    wheel_speed = wheel_df["wheel_speed_mps"].to_numpy(dtype=float)
    gnss_time = gnss_df["time_s"].to_numpy(dtype=float) + lag_s

    valid_mask = (gnss_time >= wheel_time[0]) & (gnss_time <= wheel_time[-1])
    aligned_wheel = np.interp(gnss_time[valid_mask], wheel_time, wheel_speed)

    result_df = gnss_df.loc[valid_mask, ["timestamp_ms", "time_s", "gnss_speed_mps"]].copy()
    result_df["aligned_wheel_speed_mps"] = aligned_wheel
    result_df["speed_ratio"] = (
        result_df["gnss_speed_mps"] /
        np.maximum(result_df["aligned_wheel_speed_mps"], 1e-6)
    )
    return result_df.reset_index(drop=True)


def build_case_summary_dataframe(
    aligned_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for case_label, start_timestamp_ms in TRACKED_CASES:
        start_time_s = start_timestamp_ms * 1e-3
        window_df = aligned_df[
            (aligned_df["time_s"] >= start_time_s - CASE_WINDOW_PRE_S) &
            (aligned_df["time_s"] <= start_time_s + CASE_WINDOW_POST_S)
        ].copy()
        if window_df.empty:
            continue

        wheel_speed = window_df["aligned_wheel_speed_mps"]
        gnss_speed = window_df["gnss_speed_mps"]
        ratio = window_df["speed_ratio"]

        rows.append(
            {
                "case_label": case_label,
                "start_timestamp_ms": start_timestamp_ms,
                "sample_count": int(len(window_df)),
                "wheel_mean_mps": float(wheel_speed.mean()),
                "gnss_mean_mps": float(gnss_speed.mean()),
                "ratio_p10": float(ratio.quantile(0.10)),
                "ratio_p50": float(ratio.quantile(0.50)),
                "ratio_p90": float(ratio.quantile(0.90)),
                "rmse_mps": float(np.sqrt(np.mean((wheel_speed - gnss_speed) ** 2))),
                "corr": float(np.corrcoef(wheel_speed, gnss_speed)[0, 1]),
            }
        )

    return pd.DataFrame(rows)


def build_summary_text(
    gnss_df: pd.DataFrame,
    best_fit: AlignmentFitResult,
    case_summary_df: pd.DataFrame,
) -> str:
    lines = [
        "=== wheel / GNSS speed 一致性分析摘要 ===",
        f"- wheel_log: {WHEEL_SPEED_LOG}",
        f"- gnss_log: {GNSS_JSON_LOG}",
        f"- good_gnss_count: {len(gnss_df)}",
        f"- reference_max_hdop: {REFERENCE_MAX_HDOP:.1f}",
        f"- reference_min_satellites: {REFERENCE_MIN_SATELLITES}",
        f"- reference_min_speed_mps: {REFERENCE_MIN_SPEED_MPS:.1f}",
        f"- best_lag_s: {best_fit.lag_s:.3f}",
        f"- best_alpha_scale: {best_fit.alpha:.6f}",
        f"- best_beta_mps: {best_fit.beta:.6f}",
        f"- best_rmse_scale_mps: {best_fit.rmse_scale_mps:.6f}",
        f"- best_rmse_affine_mps: {best_fit.rmse_affine_mps:.6f}",
        f"- best_corr: {best_fit.corr:.6f}",
        f"- ratio_p10: {best_fit.ratio_p10:.6f}",
        f"- ratio_p50: {best_fit.ratio_p50:.6f}",
        f"- ratio_p90: {best_fit.ratio_p90:.6f}",
        "",
    ]

    for _, row in case_summary_df.iterrows():
        lines.extend(
            [
                f"=== Case {row['case_label']} ===",
                f"- start_timestamp_ms: {int(row['start_timestamp_ms'])}",
                f"- sample_count: {int(row['sample_count'])}",
                f"- wheel_mean_mps: {row['wheel_mean_mps']:.6f}",
                f"- gnss_mean_mps: {row['gnss_mean_mps']:.6f}",
                f"- ratio_p10: {row['ratio_p10']:.6f}",
                f"- ratio_p50: {row['ratio_p50']:.6f}",
                f"- ratio_p90: {row['ratio_p90']:.6f}",
                f"- rmse_mps: {row['rmse_mps']:.6f}",
                f"- corr: {row['corr']:.6f}",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def save_plot(
    lag_scan_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    case_summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    lag_ax = axes[0, 0]
    lag_ax.plot(
        lag_scan_df["lag_s"],
        lag_scan_df["rmse_affine_mps"],
        marker="o",
        markersize=3,
        linewidth=1.2,
    )
    lag_ax.set_title("RMSE vs lag")
    lag_ax.set_xlabel("Lag [s]")
    lag_ax.set_ylabel("Affine RMSE [m/s]")
    lag_ax.grid(True, alpha=0.3)

    scatter_ax = axes[0, 1]
    scatter_ax.scatter(
        aligned_df["aligned_wheel_speed_mps"],
        aligned_df["gnss_speed_mps"],
        s=10,
        alpha=0.45,
    )
    speed_min = float(min(aligned_df["aligned_wheel_speed_mps"].min(), aligned_df["gnss_speed_mps"].min()))
    speed_max = float(max(aligned_df["aligned_wheel_speed_mps"].max(), aligned_df["gnss_speed_mps"].max()))
    scatter_ax.plot([speed_min, speed_max], [speed_min, speed_max], linestyle="--", color="tab:red")
    scatter_ax.set_title("Aligned wheel vs GNSS speed")
    scatter_ax.set_xlabel("Wheel speed [m/s]")
    scatter_ax.set_ylabel("GNSS speed [m/s]")
    scatter_ax.grid(True, alpha=0.3)

    for ax, (case_label, start_timestamp_ms) in zip(axes[1], TRACKED_CASES):
        start_time_s = start_timestamp_ms * 1e-3
        window_df = aligned_df[
            (aligned_df["time_s"] >= start_time_s - CASE_WINDOW_PRE_S) &
            (aligned_df["time_s"] <= start_time_s + CASE_WINDOW_POST_S)
        ].copy()
        if window_df.empty:
            ax.set_title(f"{case_label}: no data")
            ax.grid(True, alpha=0.3)
            continue

        ax.plot(
            window_df["time_s"],
            window_df["aligned_wheel_speed_mps"],
            linewidth=1.8,
            label="wheel",
        )
        ax.scatter(
            window_df["time_s"],
            window_df["gnss_speed_mps"],
            s=22,
            label="GNSS",
        )
        ax.axvline(start_time_s, linestyle="--", color="tab:red", alpha=0.75, label="case start")

        case_row_df = case_summary_df[case_summary_df["case_label"] == case_label]
        title_suffix = ""
        if not case_row_df.empty:
            case_row = case_row_df.iloc[0]
            title_suffix = (
                f" | ratio_p50={case_row['ratio_p50']:.4f}"
                f" | rmse={case_row['rmse_mps']:.4f}"
            )

        ax.set_title(f"{case_label}{title_suffix}")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Speed [m/s]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    dataset = load_dataset()
    wheel_df = build_wheel_dataframe(dataset)
    gnss_df = build_good_gnss_speed_dataframe(dataset)

    lag_scan_df, best_fit = scan_lag(wheel_df, gnss_df)
    aligned_df = build_aligned_global_dataframe(wheel_df, gnss_df, best_fit.lag_s)
    case_summary_df = build_case_summary_dataframe(aligned_df)
    summary_text = build_summary_text(gnss_df, best_fit, case_summary_df)

    lag_scan_path = OUTPUT_DIR / "lag_scan.csv"
    aligned_path = OUTPUT_DIR / "aligned_samples.csv"
    case_summary_path = OUTPUT_DIR / "case_summary.csv"
    summary_path = OUTPUT_DIR / "summary.txt"
    figure_path = OUTPUT_DIR / "speed_alignment_summary.png"

    lag_scan_df.to_csv(lag_scan_path, index=False)
    aligned_df.to_csv(aligned_path, index=False)
    case_summary_df.to_csv(case_summary_path, index=False)
    summary_path.write_text(summary_text, encoding="utf-8")
    save_plot(lag_scan_df, aligned_df, case_summary_df, figure_path)

    print(summary_text, flush=True)
    print(f"已保存 lag 扫描: {lag_scan_path}", flush=True)
    print(f"已保存对齐样本: {aligned_path}", flush=True)
    print(f"已保存 case 摘要: {case_summary_path}", flush=True)
    print(f"已保存总摘要: {summary_path}", flush=True)
    print(f"已保存图片: {figure_path}", flush=True)


if __name__ == "__main__":
    main()
