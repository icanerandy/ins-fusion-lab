"""短时 GNSS 中断窗口调试辅助函数。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import ins_fusion_cpp as cpp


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


def build_event_refs(dataset: cpp.ReplayDataset) -> list[EventRef]:
    events: list[EventRef] = []
    for index, sample in enumerate(dataset.imu_samples):
        events.append(EventRef(sample.timestamp_ms, 0, "imu", index))
    for index, sample in enumerate(dataset.wheel_speed_samples):
        events.append(EventRef(sample.timestamp_ms, 1, "wheel", index))
    for index, measurement in enumerate(dataset.local_gnss_measurements):
        events.append(EventRef(measurement.timestamp_ms, 2, "gnss", index))

    events.sort(key=lambda item: (item.timestamp_ms, item.priority))
    return events


def is_good_reference_fix(
    measurement: cpp.LocalGnssMeasurement,
    *,
    reference_max_hdop: float,
    reference_min_satellites: int,
    reference_min_speed_mps: float,
) -> bool:
    if not measurement.useful or not measurement.has_position or not measurement.has_velocity:
        return False
    if measurement.hdop > reference_max_hdop:
        return False
    if measurement.satellites_used < reference_min_satellites:
        return False

    speed_mps = math.hypot(
        measurement.velocity_ned_mps.x,
        measurement.velocity_ned_mps.y,
    )
    return speed_mps >= reference_min_speed_mps


def select_candidate_windows(
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
    *,
    horizons_s: list[float],
    start_stride_s: float,
    reference_max_hdop: float,
    reference_min_satellites: int,
    reference_min_speed_mps: float,
    reference_max_delay_s: float,
) -> list[CandidateWindow]:
    gnss_measurements = dataset.local_gnss_measurements
    useful_indices = [
        index for index, measurement in enumerate(gnss_measurements)
        if is_good_reference_fix(
            measurement,
            reference_max_hdop=reference_max_hdop,
            reference_min_satellites=reference_min_satellites,
            reference_min_speed_mps=reference_min_speed_mps,
        )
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
        if (start_measurement.timestamp_ms - last_selected_start_ts) * 1e-3 < start_stride_s:
            continue

        ref_gnss_index_by_horizon: dict[float, int] = {}
        ref_event_pos_by_horizon: dict[float, int] = {}
        all_horizons_found = True

        for horizon_s in horizons_s:
            target_timestamp_ms = start_measurement.timestamp_ms + int(round(horizon_s * 1000.0))

            chosen_gnss_index = None
            for next_useful_pos in range(useful_pos + 1, len(useful_indices)):
                candidate_index = useful_indices[next_useful_pos]
                candidate_measurement = gnss_measurements[candidate_index]
                if candidate_measurement.timestamp_ms < target_timestamp_ms:
                    continue

                delay_s = (candidate_measurement.timestamp_ms - target_timestamp_ms) * 1e-3
                if delay_s > reference_max_delay_s:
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
    target.accel_bias_mps2 = clone_vector3(source.accel_bias_mps2)
    target.odo_scale = source.odo_scale
    target.yaw_mount_residual_rad = source.yaw_mount_residual_rad
    target.lever_arm_x_m = source.lever_arm_x_m
    target.lever_arm_y_m = source.lever_arm_y_m
    target.device_to_gnss_antenna_x_m = source.device_to_gnss_antenna_x_m
    target.device_to_gnss_antenna_y_m = source.device_to_gnss_antenna_y_m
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


def collect_snapshots_from_history(
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
    candidates: list[CandidateWindow],
    history: cpp.ReplayHistory,
) -> list[dict[str, Any]]:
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

    snapshots: list[dict[str, Any]] = []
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
                "covariance_flat": diagonal_covariance_flat(list(step.debug.covariance_diag)),
                "latest_wheel_sample": (
                    clone_wheel_sample(dataset.wheel_speed_samples[latest_wheel_index])
                    if latest_wheel_index is not None else None
                ),
            }
        )

    return snapshots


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


def yaw_from_quaternion(q_nb: cpp.Quaternion) -> float:
    siny_cosp = 2.0 * (q_nb.w * q_nb.z + q_nb.x * q_nb.y)
    cosy_cosp = 1.0 - 2.0 * (q_nb.y * q_nb.y + q_nb.z * q_nb.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def gnss_course_from_velocity(velocity_ned_mps: cpp.Vector3) -> float:
    return math.atan2(velocity_ned_mps.y, velocity_ned_mps.x)


def _back_project_reference_position(
    measurement: cpp.LocalGnssMeasurement,
    reference_timestamp_ms: int,
) -> tuple[float, float]:
    dt_s = (measurement.timestamp_ms - reference_timestamp_ms) * 1e-3
    return (
        measurement.position_ned_m.x - measurement.velocity_ned_mps.x * dt_s,
        measurement.position_ned_m.y - measurement.velocity_ned_mps.y * dt_s,
    )


def aggregate_reference_measurement(
    dataset: cpp.ReplayDataset,
    *,
    first_reference_gnss_index: int,
    reference_max_hdop: float,
    reference_min_satellites: int,
    reference_min_speed_mps: float,
    reference_average_window_s: float,
    reference_average_max_fix_count: int,
) -> dict[str, float | int]:
    """把参考终点附近多帧高质量 GNSS 回推到同一时刻后再平均。

    大白话：
    1. 参考终点还是从“第一帧满足门限的 future GNSS”开始
    2. 但不直接信这一帧的单点位置
    3. 而是把后续几帧 GNSS 也拿来
    4. 先用各自 GNSS 速度回推到第一帧参考 GNSS 的时刻
    5. 再做平均

    这样能尽量压掉 GNSS 单点抖动，
    同时避免车辆在前进时直接平均原始位置造成的时序偏移。
    """

    measurements = dataset.local_gnss_measurements
    first_measurement = measurements[first_reference_gnss_index]
    reference_timestamp_ms = first_measurement.timestamp_ms
    window_end_timestamp_ms = reference_timestamp_ms + int(round(reference_average_window_s * 1000.0))
    max_fix_count = max(1, reference_average_max_fix_count)

    sum_n = 0.0
    sum_e = 0.0
    sum_v_n = 0.0
    sum_v_e = 0.0
    hdop_sum = 0.0
    satellites_min = first_measurement.satellites_used
    last_timestamp_ms = reference_timestamp_ms
    fix_count = 0

    for gnss_index in range(first_reference_gnss_index, len(measurements)):
        measurement = measurements[gnss_index]
        if measurement.timestamp_ms > window_end_timestamp_ms:
            break
        if not is_good_reference_fix(
            measurement,
            reference_max_hdop=reference_max_hdop,
            reference_min_satellites=reference_min_satellites,
            reference_min_speed_mps=reference_min_speed_mps,
        ):
            continue

        back_projected_n, back_projected_e = _back_project_reference_position(
            measurement,
            reference_timestamp_ms,
        )
        sum_n += back_projected_n
        sum_e += back_projected_e
        sum_v_n += measurement.velocity_ned_mps.x
        sum_v_e += measurement.velocity_ned_mps.y
        hdop_sum += measurement.hdop
        satellites_min = min(satellites_min, measurement.satellites_used)
        last_timestamp_ms = measurement.timestamp_ms
        fix_count += 1

        if fix_count >= max_fix_count:
            break

    if fix_count <= 0:
        return {
            "reference_timestamp_ms": reference_timestamp_ms,
            "reference_window_end_timestamp_ms": reference_timestamp_ms,
            "reference_fix_count": 1,
            "ref_n_m": first_measurement.position_ned_m.x,
            "ref_e_m": first_measurement.position_ned_m.y,
            "ref_v_n_mps": first_measurement.velocity_ned_mps.x,
            "ref_v_e_mps": first_measurement.velocity_ned_mps.y,
            "ref_hdop": first_measurement.hdop,
            "ref_satellites": first_measurement.satellites_used,
        }

    inv_fix_count = 1.0 / fix_count
    return {
        "reference_timestamp_ms": reference_timestamp_ms,
        "reference_window_end_timestamp_ms": last_timestamp_ms,
        "reference_fix_count": fix_count,
        "ref_n_m": sum_n * inv_fix_count,
        "ref_e_m": sum_e * inv_fix_count,
        "ref_v_n_mps": sum_v_n * inv_fix_count,
        "ref_v_e_mps": sum_v_e * inv_fix_count,
        "ref_hdop": hdop_sum * inv_fix_count,
        "ref_satellites": satellites_min,
    }


def simulate_outage_branch(
    snapshot: dict[str, Any],
    candidate: CandidateWindow,
    *,
    horizon_s: float,
    dataset: cpp.ReplayDataset,
    events: list[EventRef],
    config: cpp.ReplayRunnerConfig,
    history_base_timestamp_ms: int,
    reference_max_hdop: float,
    reference_min_satellites: int,
    reference_min_speed_mps: float,
    reference_average_window_s: float,
    reference_average_max_fix_count: int,
) -> tuple[list[dict[str, float | int | bool | str]], dict[str, float | int]]:
    """在给定快照上分叉一条“人工屏蔽 GNSS”的短时预测轨迹。"""

    if horizon_s not in candidate.ref_event_pos_by_horizon:
        raise KeyError(f"candidate does not contain horizon {horizon_s}")

    filter_obj = cpp.VehicleEskf3D(config.filter)
    filter_obj.initialize(snapshot["state"])
    filter_obj.set_covariance_flat(snapshot["covariance_flat"])
    latest_wheel_sample = snapshot["latest_wheel_sample"]

    ref_event_pos = candidate.ref_event_pos_by_horizon[horizon_s]
    reference_measurement = aggregate_reference_measurement(
        dataset,
        first_reference_gnss_index=candidate.ref_gnss_index_by_horizon[horizon_s],
        reference_max_hdop=reference_max_hdop,
        reference_min_satellites=reference_min_satellites,
        reference_min_speed_mps=reference_min_speed_mps,
        reference_average_window_s=reference_average_window_s,
        reference_average_max_fix_count=reference_average_max_fix_count,
    )
    start_timestamp_ms = candidate.start_timestamp_ms

    rows: list[dict[str, float | int | bool | str]] = [
        {
            "timestamp_ms": start_timestamp_ms,
            "time_s": (start_timestamp_ms - history_base_timestamp_ms) * 1e-3,
            "time_since_start_s": 0.0,
            "event_kind": "start_snapshot",
            "p_n": snapshot["state"].position_ned_m.x,
            "p_e": snapshot["state"].position_ned_m.y,
            "v_n": snapshot["state"].velocity_ned_mps.x,
            "v_e": snapshot["state"].velocity_ned_mps.y,
            "forward_speed_mps": math.hypot(
                snapshot["state"].velocity_ned_mps.x,
                snapshot["state"].velocity_ned_mps.y,
            ),
            "yaw_rad": yaw_from_quaternion(snapshot["state"].q_nb),
            "is_suppressed_gnss": False,
            "is_reference_gnss": False,
            "gnss_useful": False,
            "gnss_hdop": 0.0,
            "gnss_satellites": 0,
        }
    ]

    for event_pos in range(candidate.start_event_pos + 1, ref_event_pos + 1):
        event = events[event_pos]

        if event.kind == "gnss":
            measurement = dataset.local_gnss_measurements[event.index]
            current_state = filter_obj.state
            rows.append(
                {
                    "timestamp_ms": measurement.timestamp_ms,
                    "time_s": (measurement.timestamp_ms - history_base_timestamp_ms) * 1e-3,
                    "time_since_start_s": (measurement.timestamp_ms - start_timestamp_ms) * 1e-3,
                    "event_kind": "gnss_suppressed",
                    "p_n": current_state.position_ned_m.x,
                    "p_e": current_state.position_ned_m.y,
                    "v_n": current_state.velocity_ned_mps.x,
                    "v_e": current_state.velocity_ned_mps.y,
                    "forward_speed_mps": math.hypot(
                        current_state.velocity_ned_mps.x,
                        current_state.velocity_ned_mps.y,
                    ),
                    "yaw_rad": yaw_from_quaternion(current_state.q_nb),
                    "is_suppressed_gnss": True,
                    "is_reference_gnss": event_pos == ref_event_pos,
                    "gnss_useful": measurement.useful,
                    "gnss_hdop": measurement.hdop,
                    "gnss_satellites": measurement.satellites_used,
                    "gnss_n": (
                        reference_measurement["ref_n_m"]
                        if event_pos == ref_event_pos else measurement.position_ned_m.x
                    ),
                    "gnss_e": (
                        reference_measurement["ref_e_m"]
                        if event_pos == ref_event_pos else measurement.position_ned_m.y
                    ),
                    "reference_fix_count": (
                        reference_measurement["reference_fix_count"]
                        if event_pos == ref_event_pos else 0
                    ),
                    "reference_window_end_timestamp_ms": (
                        reference_measurement["reference_window_end_timestamp_ms"]
                        if event_pos == ref_event_pos else 0
                    ),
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

        current_state = filter_obj.state
        rows.append(
            {
                "timestamp_ms": event.timestamp_ms,
                "time_s": (event.timestamp_ms - history_base_timestamp_ms) * 1e-3,
                "time_since_start_s": (event.timestamp_ms - start_timestamp_ms) * 1e-3,
                "event_kind": event.kind,
                "p_n": current_state.position_ned_m.x,
                "p_e": current_state.position_ned_m.y,
                "v_n": current_state.velocity_ned_mps.x,
                "v_e": current_state.velocity_ned_mps.y,
                "forward_speed_mps": math.hypot(
                    current_state.velocity_ned_mps.x,
                    current_state.velocity_ned_mps.y,
                ),
                "yaw_rad": yaw_from_quaternion(current_state.q_nb),
                "is_suppressed_gnss": False,
                "is_reference_gnss": False,
                "gnss_useful": False,
                "gnss_hdop": 0.0,
                "gnss_satellites": 0,
            }
        )

    return rows, reference_measurement
