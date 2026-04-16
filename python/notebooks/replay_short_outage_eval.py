"""短时 GNSS 中断漂移评估脚本。

设计目标：
1. 不再只看“真实长隧道/长失锁”这种极端窗口
2. 从 GNSS 正常段里抽取一批起点
3. 在这些起点上，复制一份当前滤波器状态
4. 人工屏蔽后续 5/10/20/30 s 的 GNSS，只靠 IMU + wheel 继续传播
5. 用窗口末端真实 GNSS 点，评估短时漂移

这更接近我们真正关心的问题：
- 如果车在隧道里断 5 s，会漂多少
- 如果断 10/20/30 s，会怎么退化

而不是只拿一段 300+ s 的长失锁去看“最后一定会漂很远”。
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import ins_fusion_cpp as cpp
from ins_fusion.analysis import (
    _configure_matplotlib_fonts,
    _prepare_matplotlib_cache_dir,
    run_log_files,
)


WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "short_outage_eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTAGE_HORIZONS_S = [5.0, 10.0, 20.0, 30.0]

# 为了避免把几乎相邻的起点都拿来重复统计，
# 默认只每 10 s 取一个起点。
START_STRIDE_S = 10.0

# 起点和终点参考 GNSS 的质量门限。
# 这里故意比“硬重捕获”宽松一些，因为我们要的是统计短时中断表现，
# 不是只留下极少数最完美的 RTK 级窗口。
REFERENCE_MAX_HDOP = 2.0
REFERENCE_MIN_SATELLITES = 8
REFERENCE_MIN_SPEED_MPS = 5.0
REFERENCE_MAX_DELAY_S = 1.5


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)


@dataclass(frozen=True)
class EventRef:
    timestamp_ms: int
    priority: int
    kind: str
    index: int


@dataclass
class CandidateWindow:
    start_gnss_index: int
    start_event_pos: int
    start_timestamp_ms: int
    ref_gnss_index_by_horizon: dict[float, int]
    ref_event_pos_by_horizon: dict[float, int]


def build_replay_config(enable_nhc: bool | None = None) -> cpp.ReplayRunnerConfig:
    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = False
    config.enable_nhc = _env_flag("INS_FUSION_ENABLE_NHC", False) if enable_nhc is None else enable_nhc

    # 当前这套配置是最近几轮调试后较稳的工作点。
    config.filter.enable_full_3d_nominal_attitude = True
    config.filter.enable_xy_gyro_tilt_propagation = False
    config.filter.enable_tilt_leveling = False
    config.filter.enable_static_tilt_update = False
    config.filter.enable_gnss_course_yaw_only_update = True
    config.filter.imu_to_vehicle_roll_rad = math.radians(179.87)
    config.filter.imu_to_vehicle_pitch_rad = math.radians(-24.82)
    config.filter.imu_to_vehicle_yaw_rad = math.radians(-179.97)
    config.filter.enable_vehicle_reference_lever_arm_compensation = _env_flag(
        "INS_FUSION_ENABLE_LEVER_ARM_COMPENSATION",
        config.filter.enable_vehicle_reference_lever_arm_compensation,
    )
    config.filter.vehicle_ref_to_imu_x_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_X_M",
        config.filter.vehicle_ref_to_imu_x_m,
    )
    config.filter.vehicle_ref_to_imu_y_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Y_M",
        config.filter.vehicle_ref_to_imu_y_m,
    )
    config.filter.vehicle_ref_to_imu_z_m = _env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Z_M",
        config.filter.vehicle_ref_to_imu_z_m,
    )
    config.filter.enable_nhc_outage_aware_gate = _env_flag(
        "INS_FUSION_ENABLE_NHC_OUTAGE_AWARE",
        config.filter.enable_nhc_outage_aware_gate,
    )
    config.filter.enable_nhc_relax_lateral_when_gnss_available = _env_flag(
        "INS_FUSION_ENABLE_NHC_RELAX_LATERAL_WHEN_GNSS_AVAILABLE",
        config.filter.enable_nhc_relax_lateral_when_gnss_available,
    )
    config.filter.nhc_lateral_noise_scale_when_gnss_available = _env_float(
        "INS_FUSION_NHC_LATERAL_NOISE_SCALE_WHEN_GNSS_AVAILABLE",
        config.filter.nhc_lateral_noise_scale_when_gnss_available,
    )
    config.filter.nhc_outage_initial_hold_s = _env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_HOLD_S",
        config.filter.nhc_outage_initial_hold_s,
    )
    config.filter.nhc_outage_noise_ramp_s = _env_float(
        "INS_FUSION_NHC_OUTAGE_NOISE_RAMP_S",
        config.filter.nhc_outage_noise_ramp_s,
    )
    config.filter.nhc_outage_initial_noise_scale = _env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_NOISE_SCALE",
        config.filter.nhc_outage_initial_noise_scale,
    )
    return config


def clone_vector3(source: cpp.Vector3) -> cpp.Vector3:
    target = cpp.Vector3()
    target.x = source.x
    target.y = source.y
    target.z = source.z
    return target


def clone_quaternion(source: cpp.Quaternion) -> cpp.Quaternion:
    target = cpp.Quaternion()
    target.w = source.w
    target.x = source.x
    target.y = source.y
    target.z = source.z
    return target


def clone_state(source: cpp.NominalState3D) -> cpp.NominalState3D:
    target = cpp.NominalState3D()
    target.timestamp_ms = source.timestamp_ms
    target.position_ned_m = clone_vector3(source.position_ned_m)
    target.velocity_ned_mps = clone_vector3(source.velocity_ned_mps)
    target.q_nb = clone_quaternion(source.q_nb)
    target.gyro_bias_radps = clone_vector3(source.gyro_bias_radps)
    target.odo_scale = source.odo_scale
    target.initialized = source.initialized
    return target


def clone_wheel_sample(source: cpp.WheelSpeedSample) -> cpp.WheelSpeedSample:
    target = cpp.WheelSpeedSample()
    target.timestamp_ms = source.timestamp_ms
    target.speed_mps = source.speed_mps
    target.valid = source.valid
    return target


def diagonal_covariance_flat(diagonal_values: list[float]) -> list[float]:
    state_dim = len(diagonal_values)
    values = [0.0] * (state_dim * state_dim)
    for index, diagonal_value in enumerate(diagonal_values):
        values[index * state_dim + index] = diagonal_value
    return values


def _distance_m(position_a: cpp.Vector3, position_b: cpp.Vector3) -> float:
    dn = position_a.x - position_b.x
    de = position_a.y - position_b.y
    dd = position_a.z - position_b.z
    return math.sqrt(dn * dn + de * de + dd * dd)


def _yaw_from_quaternion(q_nb: cpp.Quaternion) -> float:
    siny_cosp = 2.0 * (q_nb.w * q_nb.z + q_nb.x * q_nb.y)
    cosy_cosp = 1.0 - 2.0 * (q_nb.y * q_nb.y + q_nb.z * q_nb.z)
    return math.atan2(siny_cosp, cosy_cosp)


def _normalize_angle(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def _gnss_course_from_velocity(velocity_ned_mps: cpp.Vector3) -> float:
    return math.atan2(velocity_ned_mps.y, velocity_ned_mps.x)


def load_dataset() -> cpp.ReplayDataset:
    return cpp.load_replay_dataset(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        False,
    )


def build_event_refs(dataset: cpp.ReplayDataset) -> list[EventRef]:
    events: list[EventRef] = []

    for index, sample in enumerate(dataset.imu_samples):
        events.append(EventRef(sample.timestamp_ms, 0, "imu", index))

    for index, sample in enumerate(dataset.wheel_speed_samples):
        events.append(EventRef(sample.timestamp_ms, 1, "wheel", index))

    for index, sample in enumerate(dataset.local_gnss_measurements):
        events.append(EventRef(sample.timestamp_ms, 2, "gnss", index))

    events.sort(key=lambda item: (item.timestamp_ms, item.priority))
    return events


def is_good_reference_fix(measurement: cpp.LocalGnssMeasurement) -> bool:
    if not measurement.useful or not measurement.has_position or not measurement.has_velocity:
        return False
    if measurement.hdop > REFERENCE_MAX_HDOP:
        return False
    if measurement.satellites_used < REFERENCE_MIN_SATELLITES:
        return False
    speed_mps = math.hypot(measurement.velocity_ned_mps.x, measurement.velocity_ned_mps.y)
    if speed_mps < REFERENCE_MIN_SPEED_MPS:
        return False
    return True


def select_candidate_windows(
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
) -> list[CandidateWindow]:
    gnss_measurements = dataset.local_gnss_measurements
    useful_indices = [
        index for index, measurement in enumerate(gnss_measurements)
        if is_good_reference_fix(measurement)
    ]

    if not useful_indices:
        raise RuntimeError("找不到满足质量门限的 useful GNSS 参考点")

    event_pos_by_gnss_index = {
        event.index: event_pos
        for event_pos, event in enumerate(events)
        if event.kind == "gnss"
    }

    candidates: list[CandidateWindow] = []
    last_selected_start_ts = -10**18

    for useful_pos, start_gnss_index in enumerate(useful_indices):
        start_measurement = gnss_measurements[start_gnss_index]
        if (start_measurement.timestamp_ms - last_selected_start_ts) * 1e-3 < START_STRIDE_S:
            continue

        ref_gnss_index_by_horizon: dict[float, int] = {}
        ref_event_pos_by_horizon: dict[float, int] = {}
        all_horizons_found = True

        for horizon_s in OUTAGE_HORIZONS_S:
            target_timestamp_ms = start_measurement.timestamp_ms + int(round(horizon_s * 1000.0))

            chosen_gnss_index = None
            for next_useful_pos in range(useful_pos + 1, len(useful_indices)):
                candidate_index = useful_indices[next_useful_pos]
                candidate_measurement = gnss_measurements[candidate_index]
                if candidate_measurement.timestamp_ms < target_timestamp_ms:
                    continue

                delay_s = (candidate_measurement.timestamp_ms - target_timestamp_ms) * 1e-3
                if delay_s > REFERENCE_MAX_DELAY_S:
                    break

                chosen_gnss_index = candidate_index
                break

            if chosen_gnss_index is None:
                all_horizons_found = False
                break

            ref_gnss_index_by_horizon[horizon_s] = chosen_gnss_index
            ref_event_pos_by_horizon[horizon_s] = event_pos_by_gnss_index[chosen_gnss_index]

        if not all_horizons_found:
            continue

        candidates.append(
            CandidateWindow(
                start_gnss_index=start_gnss_index,
                start_event_pos=event_pos_by_gnss_index[start_gnss_index],
                start_timestamp_ms=start_measurement.timestamp_ms,
                ref_gnss_index_by_horizon=ref_gnss_index_by_horizon,
                ref_event_pos_by_horizon=ref_event_pos_by_horizon,
            )
        )
        last_selected_start_ts = start_measurement.timestamp_ms

    return candidates


def step_filter_with_event(
    filter_obj: cpp.VehicleEskf3D,
    event: EventRef,
    dataset: cpp.ReplayDataset,
    config: cpp.ReplayRunnerConfig,
    latest_wheel_sample: cpp.WheelSpeedSample | None,
) -> cpp.WheelSpeedSample | None:
    if event.kind == "imu":
        imu_sample = dataset.imu_samples[event.index]
        filter_obj.predict(imu_sample)
        if latest_wheel_sample is not None and config.enable_nhc:
            # Python 侧的 outage 分叉回放要和 C++ 主链保持同一口径：
            # NHC 不只依赖 wheel，还需要当前这一帧 IMU 来做动态门控和车体系变换。
            filter_obj.update_nhc_constraint(
                imu_sample.timestamp_ms,
                latest_wheel_sample,
                imu_sample,
            )
        if latest_wheel_sample is not None and config.enable_static_constraint:
            filter_obj.update_static_constraint(imu_sample, latest_wheel_sample)
        return latest_wheel_sample

    if event.kind == "wheel":
        latest_wheel_sample = clone_wheel_sample(dataset.wheel_speed_samples[event.index])
        if config.enable_wheel_speed_update:
            filter_obj.update_wheel_speed(latest_wheel_sample)
        return latest_wheel_sample

    if event.kind == "gnss" and config.enable_gnss_position_update:
        filter_obj.update_gnss_position(dataset.local_gnss_measurements[event.index])

    return latest_wheel_sample


def collect_snapshots_from_history(
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
    candidates: list[CandidateWindow],
    history: cpp.ReplayHistory,
) -> list[dict]:
    latest_wheel_index: int | None = None

    candidate_by_start_event_pos = {
        candidate.start_event_pos: candidate
        for candidate in candidates
    }
    sorted_start_positions = sorted(candidate_by_start_event_pos.keys())
    selected_steps = cpp.select_history_steps(history, sorted_start_positions)
    selected_step_by_event_pos = {
        event_pos: step
        for event_pos, step in zip(sorted_start_positions, selected_steps)
    }

    snapshots: list[dict] = []

    for event_pos, event in enumerate(events):
        if event.kind == "wheel":
            latest_wheel_index = event.index

        candidate = candidate_by_start_event_pos.get(event_pos)
        if candidate is None:
            continue

        step = selected_step_by_event_pos[event_pos]
        snapshots.append(
            {
                "candidate": candidate,
                "state": clone_state(step.state),
                # 第一版短时中断评估先使用历史里已经记录下来的协方差对角线，
                # 组装成一个对角协方差矩阵作为分叉起点。
                #
                # 这不是最完美的“全协方差快照”，
                # 但比“完全不带协方差、直接重置默认 P”更接近现场，
                # 也能让短时中断统计先跑起来。
                "covariance_flat": diagonal_covariance_flat(list(step.debug.covariance_diag)),
                "latest_wheel_sample": (
                    clone_wheel_sample(dataset.wheel_speed_samples[latest_wheel_index])
                    if latest_wheel_index is not None else None
                ),
            }
        )

    return snapshots


def simulate_candidate_outage(
    snapshot: dict,
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
    config: cpp.ReplayRunnerConfig,
) -> list[dict]:
    candidate: CandidateWindow = snapshot["candidate"]
    filter_obj = cpp.VehicleEskf3D(config.filter)
    filter_obj.initialize(snapshot["state"])
    filter_obj.set_covariance_flat(snapshot["covariance_flat"])

    latest_wheel_sample = snapshot["latest_wheel_sample"]

    ref_event_pos_to_horizons: dict[int, list[float]] = {}
    for horizon_s, ref_event_pos in candidate.ref_event_pos_by_horizon.items():
        ref_event_pos_to_horizons.setdefault(ref_event_pos, []).append(horizon_s)

    max_ref_event_pos = max(candidate.ref_event_pos_by_horizon.values())
    rows: list[dict] = []

    for event_pos in range(candidate.start_event_pos + 1, max_ref_event_pos + 1):
        event = events[event_pos]

        if event.kind == "gnss":
            # 人工屏蔽 outage 窗口内的 GNSS。
            # 注意：如果这条 GNSS 正好就是某个 horizon 的参考终点，
            # 这里要先记录“屏蔽该 GNSS 前”的预测状态，再继续 suppress。
            horizons = ref_event_pos_to_horizons.get(event_pos, [])
            if horizons:
                reference_measurement = dataset.local_gnss_measurements[event.index]
                predicted_state = filter_obj.state
                predicted_yaw_rad = _yaw_from_quaternion(predicted_state.q_nb)
                reference_course_rad = _gnss_course_from_velocity(reference_measurement.velocity_ned_mps)
                course_error_deg = math.degrees(
                    _normalize_angle(predicted_yaw_rad - reference_course_rad)
                )

                for horizon_s in horizons:
                    rows.append(
                        {
                            "start_timestamp_ms": candidate.start_timestamp_ms,
                            "start_gnss_index": candidate.start_gnss_index,
                            "horizon_s": horizon_s,
                            "reference_timestamp_ms": reference_measurement.timestamp_ms,
                            "start_n_m": snapshot["state"].position_ned_m.x,
                            "start_e_m": snapshot["state"].position_ned_m.y,
                            "pred_n_m": predicted_state.position_ned_m.x,
                            "pred_e_m": predicted_state.position_ned_m.y,
                            "ref_n_m": reference_measurement.position_ned_m.x,
                            "ref_e_m": reference_measurement.position_ned_m.y,
                            "drift_m": _distance_m(
                                predicted_state.position_ned_m,
                                reference_measurement.position_ned_m,
                            ),
                            "pred_speed_mps": math.sqrt(
                                predicted_state.velocity_ned_mps.x ** 2 +
                                predicted_state.velocity_ned_mps.y ** 2
                            ),
                            "ref_speed_mps": math.sqrt(
                                reference_measurement.velocity_ned_mps.x ** 2 +
                                reference_measurement.velocity_ned_mps.y ** 2
                            ),
                            "ref_hdop": reference_measurement.hdop,
                            "ref_satellites": reference_measurement.satellites_used,
                            "course_error_deg": course_error_deg,
                        }
                    )

            continue

        latest_wheel_sample = step_filter_with_event(
            filter_obj,
            event,
            dataset,
            config,
            latest_wheel_sample,
        )

    return rows


def evaluate_short_outages() -> tuple[pd.DataFrame, str]:
    start_time = time.perf_counter()

    config = build_replay_config()
    evaluator_config = cpp.ShortOutageEvaluatorConfig()
    evaluator_config.horizons_s = OUTAGE_HORIZONS_S
    evaluator_config.start_stride_s = START_STRIDE_S
    evaluator_config.reference_max_hdop = REFERENCE_MAX_HDOP
    evaluator_config.reference_min_satellites = REFERENCE_MIN_SATELLITES
    evaluator_config.reference_min_speed_mps = REFERENCE_MIN_SPEED_MPS
    evaluator_config.reference_max_delay_s = REFERENCE_MAX_DELAY_S

    print("[1/2] 开始在 C++ 侧评估 5/10/20/30 s 中断窗口...", flush=True)
    results = cpp.evaluate_short_outages_from_logs(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        config,
        evaluator_config,
        True,
    )

    print(f"[2/2] 评估完成，结果条数={len(results)}", flush=True)
    dataframe = pd.DataFrame(
        [
            {
                "start_timestamp_ms": item.start_timestamp_ms,
                "start_gnss_index": item.start_gnss_index,
                "horizon_s": item.horizon_s,
                "reference_timestamp_ms": item.reference_timestamp_ms,
                "start_n_m": item.start_n_m,
                "start_e_m": item.start_e_m,
                "pred_n_m": item.pred_n_m,
                "pred_e_m": item.pred_e_m,
                "ref_n_m": item.ref_n_m,
                "ref_e_m": item.ref_e_m,
                "drift_m": item.drift_m,
                "pred_speed_mps": item.pred_speed_mps,
                "ref_speed_mps": item.ref_speed_mps,
                "ref_hdop": item.ref_hdop,
                "ref_satellites": item.ref_satellites,
                "course_error_deg": item.course_error_deg,
            }
            for item in results
        ]
    )
    if dataframe.empty:
        raise RuntimeError("短时中断评估没有产出任何结果")

    candidate_window_count = dataframe["start_timestamp_ms"].nunique()
    summary_lines = [
        "=== 短时 GNSS 中断漂移评估摘要 ===",
        f"- nhc_enabled: {config.enable_nhc}",
        "- lever_arm_m: "
        f"({config.filter.vehicle_ref_to_imu_x_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_y_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_z_m:.2f})",
        f"- nhc_outage_aware: {config.filter.enable_nhc_outage_aware_gate}",
        "- nhc_relax_lateral_when_gnss_available: "
        f"{config.filter.enable_nhc_relax_lateral_when_gnss_available}",
        "- nhc_lateral_noise_scale_when_gnss_available: "
        f"{config.filter.nhc_lateral_noise_scale_when_gnss_available:.1f}",
        f"- nhc_outage_initial_hold_s: {config.filter.nhc_outage_initial_hold_s:.1f}",
        f"- nhc_outage_noise_ramp_s: {config.filter.nhc_outage_noise_ramp_s:.1f}",
        f"- candidate_window_count: {candidate_window_count}",
        f"- sampled_start_stride_s: {START_STRIDE_S:.1f}",
        f"- reference_max_hdop: {REFERENCE_MAX_HDOP:.1f}",
        f"- reference_min_satellites: {REFERENCE_MIN_SATELLITES}",
        f"- reference_min_speed_mps: {REFERENCE_MIN_SPEED_MPS:.1f}",
    ]

    for horizon_s in OUTAGE_HORIZONS_S:
        horizon_df = dataframe[dataframe["horizon_s"] == horizon_s]
        if horizon_df.empty:
            summary_lines.extend(
                [
                    f"=== Horizon {horizon_s:.0f}s ===",
                    "- count: 0",
                ]
            )
            continue

        drift = horizon_df["drift_m"]
        course_error = horizon_df["course_error_deg"].abs()
        summary_lines.extend(
            [
                f"=== Horizon {horizon_s:.0f}s ===",
                f"- count: {len(horizon_df)}",
                f"- drift_mean_m: {drift.mean():.3f}",
                f"- drift_p50_m: {drift.quantile(0.50):.3f}",
                f"- drift_p90_m: {drift.quantile(0.90):.3f}",
                f"- drift_p95_m: {drift.quantile(0.95):.3f}",
                f"- drift_max_m: {drift.max():.3f}",
                f"- course_error_abs_p50_deg: {course_error.quantile(0.50):.3f}",
                f"- course_error_abs_p90_deg: {course_error.quantile(0.90):.3f}",
                f"- course_error_abs_p95_deg: {course_error.quantile(0.95):.3f}",
            ]
        )

    summary_lines.append(f"- total_elapsed_s: {time.perf_counter() - start_time:.1f}")
    return dataframe, "\n".join(summary_lines) + "\n"


def save_outputs(dataframe: pd.DataFrame, summary_text: str) -> None:
    csv_path = OUTPUT_DIR / "short_outage_windows.csv"
    summary_path = OUTPUT_DIR / "summary.txt"
    figure_path = OUTPUT_DIR / "short_outage_drift.png"

    dataframe.to_csv(csv_path, index=False)
    summary_path.write_text(summary_text, encoding="utf-8")

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)

    boxplot_data = [
        dataframe.loc[dataframe["horizon_s"] == horizon_s, "drift_m"].to_numpy()
        for horizon_s in OUTAGE_HORIZONS_S
    ]
    axes[0].boxplot(
        boxplot_data,
        tick_labels=[f"{int(horizon)} s" for horizon in OUTAGE_HORIZONS_S],
        showfliers=False,
    )
    axes[0].set_title("短时中断末端位置漂移分布")
    axes[0].set_ylabel("Drift [m]")
    axes[0].grid(True, alpha=0.3)

    quantile_levels = [0.50, 0.90, 0.95]
    quantile_labels = ["p50", "p90", "p95"]
    for quantile_level, quantile_label in zip(quantile_levels, quantile_labels):
        axes[1].plot(
            OUTAGE_HORIZONS_S,
            [
                dataframe.loc[dataframe["horizon_s"] == horizon_s, "drift_m"].quantile(quantile_level)
                for horizon_s in OUTAGE_HORIZONS_S
            ],
            marker="o",
            label=quantile_label,
        )

    axes[1].plot(
        OUTAGE_HORIZONS_S,
        [
            dataframe.loc[dataframe["horizon_s"] == horizon_s, "drift_m"].max()
            for horizon_s in OUTAGE_HORIZONS_S
        ],
        marker="s",
        linestyle="--",
        label="max",
    )
    axes[1].set_title("不同中断时长下的漂移统计")
    axes[1].set_xlabel("Outage Duration [s]")
    axes[1].set_ylabel("Drift [m]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    print(f"已保存 CSV: {csv_path}", flush=True)
    print(f"已保存摘要: {summary_path}", flush=True)
    print(f"已保存图片: {figure_path}", flush=True)


def main() -> None:
    dataframe, summary_text = evaluate_short_outages()
    print(summary_text, flush=True)
    save_outputs(dataframe, summary_text)


if __name__ == "__main__":
    main()
