"""回放历史分析工具。

这一层不负责实现滤波算法，只负责把 C++ 暴露出来的 `ReplayHistory`
整理成适合 notebook / matplotlib / pandas 分析的表格和图。
"""

from __future__ import annotations

import heapq
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import ins_fusion_cpp as cpp

_MATPLOTLIB_CJK_FONT_NAME: str | None = None

_ERROR_STATE_COMPONENTS: tuple[tuple[str, int], ...] = (
    ("pos_n", 0),
    ("pos_e", 1),
    ("pos_d", 2),
    ("vel_n", 3),
    ("vel_e", 4),
    ("vel_d", 5),
    ("theta_x", 6),
    ("theta_y", 7),
    ("theta_z", 8),
    ("bias_gx", 9),
    ("bias_gy", 10),
    ("bias_gz", 11),
    ("bias_ax", 12),
    ("bias_ay", 13),
    ("bias_az", 14),
    ("odo_scale", 15),
    ("yaw_mount", 16),
    ("lever_x", 17),
    ("lever_y", 18),
    ("antenna_x", 19),
    ("antenna_y", 20),
)


@dataclass
class TopNisEvent:
    timestamp_ms: int
    time_s: float
    nis: float
    gate: float
    note: str


@dataclass
class AttitudeAnomalyWindow:
    start_time_s: float
    end_time_s: float
    duration_s: float
    max_abs_roll_deg: float
    max_abs_pitch_deg: float
    tilt_candidate_count: int
    tilt_applied_count: int


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _push_top_nis_event(
    heap: list[tuple[float, int, TopNisEvent]],
    *,
    limit: int,
    event: TopNisEvent,
    unique_key: int,
) -> None:
    """维护一个固定大小的最大 NIS 事件集合。

    这里用最小堆保存当前 top-k。
    堆元素格式：
    1. nis：用于排序
    2. unique_key：避免 nis 相同时比较 dataclass 失败
    3. event：真正要输出的事件对象
    """

    item = (event.nis, unique_key, event)
    if len(heap) < limit:
        heapq.heappush(heap, item)
        return

    if heap[0][0] < event.nis:
        heapq.heapreplace(heap, item)


def summarize_history(
    history: cpp.ReplayHistory,
    *,
    show_progress: bool = False,
    progress_every_rows: int = 100_000,
    top_k: int = 5,
) -> dict[str, Any]:
    """基于 ReplayHistory 生成轻量数值摘要。

    设计目标：
    1. 不依赖 pandas，尽量比全量 DataFrame 更快
    2. 先回答“哪些量测在起作用，哪些基本失效”
    3. 给出 top-N 异常点，便于后续局部放大排查
    """

    total_steps = len(history.steps)
    start_time = time.perf_counter()

    first_timestamp_ms = 0
    last_timestamp_ms = 0

    event_counts = {
        "IMU": 0,
        "WHEEL_SPEED": 0,
        "GNSS_POSITION": 0,
    }

    flag_counts = {
        "imu_propagated": 0,
        "wheel_applied": 0,
        "gnss_position_applied": 0,
        "gnss_velocity_applied": 0,
        "gnss_course_applied": 0,
        "nhc_applied": 0,
        "static_zero_applied": 0,
        "measurement_rejected": 0,
        "static_detected": 0,
    }

    attempted_counts = {
        "wheel": 0,
        "gnss_pos": 0,
        "gnss_vel": 0,
        "gnss_course": 0,
        "nhc": 0,
        "static_vel": 0,
        "static_gyro": 0,
        "static_tilt": 0,
    }

    accepted_counts = {
        "wheel": 0,
        "gnss_pos": 0,
        "gnss_vel": 0,
        "gnss_course": 0,
        "nhc": 0,
        "static_vel": 0,
        "static_gyro": 0,
        "static_tilt": 0,
    }

    note_counters = {
        "gnss_unusable_skip": 0,
        "gnss_pos_nis_reject": 0,
        "gnss_reacquire_reset": 0,
        "gnss_course_nis_reject": 0,
        "nhc_nis_reject": 0,
        "wheel_nis_reject": 0,
        "static_updates_reject": 0,
    }

    max_metrics = {
        "forward_speed_mps": 0.0,
        "lateral_speed_mps": 0.0,
        "vertical_speed_mps": 0.0,
        "roll_abs_rad": 0.0,
        "pitch_abs_rad": 0.0,
        "wheel_nis": 0.0,
        "gnss_pos_nis": 0.0,
        "gnss_vel_nis": 0.0,
        "gnss_course_nis": 0.0,
        "nhc_nis": 0.0,
        "static_vel_nis": 0.0,
        "static_gyro_nis": 0.0,
        "static_tilt_nis": 0.0,
        "gnss_pos_innovation_norm": 0.0,
        "gnss_vel_innovation_norm": 0.0,
    }

    speed_samples = {
        "forward": [],
        "lateral": [],
        "vertical": [],
    }

    wheel_top_heap: list[tuple[float, int, TopNisEvent]] = []
    gnss_pos_top_heap: list[tuple[float, int, TopNisEvent]] = []
    gnss_vel_top_heap: list[tuple[float, int, TopNisEvent]] = []
    gnss_course_top_heap: list[tuple[float, int, TopNisEvent]] = []
    nhc_top_heap: list[tuple[float, int, TopNisEvent]] = []
    static_tilt_top_heap: list[tuple[float, int, TopNisEvent]] = []
    gnss_reacquire_events: list[TopNisEvent] = []

    current_gnss_reject_run = 0
    current_gnss_reject_start_s = 0.0
    longest_gnss_reject_run = {
        "count": 0,
        "start_time_s": 0.0,
        "end_time_s": 0.0,
    }

    def finalize_gnss_reject_run(end_time_s: float) -> None:
        nonlocal current_gnss_reject_run, current_gnss_reject_start_s, longest_gnss_reject_run
        if current_gnss_reject_run <= 0:
            return
        if current_gnss_reject_run > longest_gnss_reject_run["count"]:
            longest_gnss_reject_run = {
                "count": current_gnss_reject_run,
                "start_time_s": current_gnss_reject_start_s,
                "end_time_s": end_time_s,
            }
        current_gnss_reject_run = 0
        current_gnss_reject_start_s = 0.0

    for step_index, step in enumerate(history.steps, start=1):
        if step_index == 1:
            first_timestamp_ms = step.event_timestamp_ms
        last_timestamp_ms = step.event_timestamp_ms
        time_s = (step.event_timestamp_ms - first_timestamp_ms) * 1e-3
        roll_rad, pitch_rad = _roll_pitch_from_quaternion(step.state.q_nb)

        event_counts[step.event_kind.name] = event_counts.get(step.event_kind.name, 0) + 1

        if step.flags.imu_propagated:
            flag_counts["imu_propagated"] += 1
        if step.flags.wheel_applied:
            flag_counts["wheel_applied"] += 1
        if step.flags.gnss_position_applied:
            flag_counts["gnss_position_applied"] += 1
        if step.flags.gnss_velocity_applied:
            flag_counts["gnss_velocity_applied"] += 1
        if step.flags.gnss_course_applied:
            flag_counts["gnss_course_applied"] += 1
        if step.flags.nhc_applied:
            flag_counts["nhc_applied"] += 1
        if step.flags.static_zero_applied:
            flag_counts["static_zero_applied"] += 1
        if step.flags.measurement_rejected:
            flag_counts["measurement_rejected"] += 1
        if step.debug.static_detection.detected:
            flag_counts["static_detected"] += 1

        if step.debug.wheel_speed.attempted:
            attempted_counts["wheel"] += 1
        if step.debug.wheel_speed.accepted:
            accepted_counts["wheel"] += 1

        if step.debug.gnss_position.attempted:
            attempted_counts["gnss_pos"] += 1
        if step.debug.gnss_position.accepted:
            accepted_counts["gnss_pos"] += 1

        if step.debug.gnss_velocity.attempted:
            attempted_counts["gnss_vel"] += 1
        if step.debug.gnss_velocity.accepted:
            accepted_counts["gnss_vel"] += 1

        if step.debug.gnss_course.attempted:
            attempted_counts["gnss_course"] += 1
        if step.debug.gnss_course.accepted:
            accepted_counts["gnss_course"] += 1

        if step.debug.nhc_velocity.attempted:
            attempted_counts["nhc"] += 1
        if step.debug.nhc_velocity.accepted:
            accepted_counts["nhc"] += 1

        if step.debug.static_zero_velocity.attempted:
            attempted_counts["static_vel"] += 1
        if step.debug.static_zero_velocity.accepted:
            accepted_counts["static_vel"] += 1

        if step.debug.static_gyro_bias.attempted:
            attempted_counts["static_gyro"] += 1
        if step.debug.static_gyro_bias.accepted:
            accepted_counts["static_gyro"] += 1

        if step.debug.static_tilt.attempted:
            attempted_counts["static_tilt"] += 1
        if step.debug.static_tilt.accepted:
            accepted_counts["static_tilt"] += 1

        if "skip gnss position update: unusable fix" in step.note:
            note_counters["gnss_unusable_skip"] += 1
        if "reject gnss position update: NIS gate failed" in step.note:
            note_counters["gnss_pos_nis_reject"] += 1
        if "apply gnss re-acquisition reset" in step.note:
            note_counters["gnss_reacquire_reset"] += 1
        if "reject gnss course pseudo-heading update by NIS" in step.note:
            note_counters["gnss_course_nis_reject"] += 1
        if "reject NHC update: NIS gate failed" in step.note:
            note_counters["nhc_nis_reject"] += 1
        if "reject wheel update: NIS gate failed" in step.note:
            note_counters["wheel_nis_reject"] += 1
        if "reject static updates:" in step.note:
            note_counters["static_updates_reject"] += 1

        wheel_nis = step.debug.wheel_speed.nis
        gnss_pos_nis = step.debug.gnss_position.nis
        gnss_vel_nis = step.debug.gnss_velocity.nis
        gnss_course_nis = step.debug.gnss_course.nis
        nhc_nis = step.debug.nhc_velocity.nis
        static_vel_nis = step.debug.static_zero_velocity.nis
        static_gyro_nis = step.debug.static_gyro_bias.nis
        static_tilt_nis = step.debug.static_tilt.nis

        gnss_pos_innovation_norm = math.sqrt(
            step.debug.gnss_position.innovation.x ** 2 +
            step.debug.gnss_position.innovation.y ** 2 +
            step.debug.gnss_position.innovation.z ** 2
        )
        gnss_vel_innovation_norm = math.sqrt(
            step.debug.gnss_velocity.innovation.x ** 2 +
            step.debug.gnss_velocity.innovation.y ** 2 +
            step.debug.gnss_velocity.innovation.z ** 2
        )

        max_metrics["forward_speed_mps"] = max(
            max_metrics["forward_speed_mps"],
            abs(step.debug.current_forward_speed_mps),
        )
        speed_samples["forward"].append(abs(step.debug.current_forward_speed_mps))
        max_metrics["lateral_speed_mps"] = max(
            max_metrics["lateral_speed_mps"],
            abs(step.debug.current_lateral_speed_mps),
        )
        speed_samples["lateral"].append(abs(step.debug.current_lateral_speed_mps))
        max_metrics["vertical_speed_mps"] = max(
            max_metrics["vertical_speed_mps"],
            abs(step.debug.current_vertical_speed_mps),
        )
        speed_samples["vertical"].append(abs(step.debug.current_vertical_speed_mps))
        max_metrics["roll_abs_rad"] = max(max_metrics["roll_abs_rad"], abs(roll_rad))
        max_metrics["pitch_abs_rad"] = max(max_metrics["pitch_abs_rad"], abs(pitch_rad))
        max_metrics["wheel_nis"] = max(max_metrics["wheel_nis"], wheel_nis)
        max_metrics["gnss_pos_nis"] = max(max_metrics["gnss_pos_nis"], gnss_pos_nis)
        max_metrics["gnss_vel_nis"] = max(max_metrics["gnss_vel_nis"], gnss_vel_nis)
        max_metrics["gnss_course_nis"] = max(max_metrics["gnss_course_nis"], gnss_course_nis)
        max_metrics["nhc_nis"] = max(max_metrics["nhc_nis"], nhc_nis)
        max_metrics["static_vel_nis"] = max(max_metrics["static_vel_nis"], static_vel_nis)
        max_metrics["static_gyro_nis"] = max(max_metrics["static_gyro_nis"], static_gyro_nis)
        max_metrics["static_tilt_nis"] = max(max_metrics["static_tilt_nis"], static_tilt_nis)
        max_metrics["gnss_pos_innovation_norm"] = max(
            max_metrics["gnss_pos_innovation_norm"],
            gnss_pos_innovation_norm,
        )
        max_metrics["gnss_vel_innovation_norm"] = max(
            max_metrics["gnss_vel_innovation_norm"],
            gnss_vel_innovation_norm,
        )

        if step.debug.wheel_speed.attempted:
            _push_top_nis_event(
                wheel_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=wheel_nis,
                    gate=step.debug.wheel_speed.gate,
                    note=step.note,
                ),
            )

        if step.debug.gnss_position.attempted:
            _push_top_nis_event(
                gnss_pos_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=gnss_pos_nis,
                    gate=step.debug.gnss_position.gate,
                    note=step.note,
                ),
            )

        if step.debug.gnss_velocity.attempted:
            _push_top_nis_event(
                gnss_vel_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=gnss_vel_nis,
                    gate=step.debug.gnss_velocity.gate,
                    note=step.note,
                ),
            )

        if step.debug.gnss_course.attempted:
            _push_top_nis_event(
                gnss_course_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=gnss_course_nis,
                    gate=step.debug.gnss_course.gate,
                    note=step.note,
                ),
            )

        if step.debug.nhc_velocity.attempted:
            _push_top_nis_event(
                nhc_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=nhc_nis,
                    gate=step.debug.nhc_velocity.gate,
                    note=step.note,
                ),
            )

        if step.debug.static_tilt.attempted:
            _push_top_nis_event(
                static_tilt_top_heap,
                limit=top_k,
                unique_key=step_index,
                event=TopNisEvent(
                    timestamp_ms=step.event_timestamp_ms,
                    time_s=time_s,
                    nis=static_tilt_nis,
                    gate=step.debug.static_tilt.gate,
                    note=step.note,
                ),
            )

        if step.event_kind.name == "GNSS_POSITION":
            is_gnss_pos_reject = "reject gnss position update: NIS gate failed" in step.note
            if is_gnss_pos_reject:
                if current_gnss_reject_run == 0:
                    current_gnss_reject_start_s = time_s
                current_gnss_reject_run += 1
            else:
                finalize_gnss_reject_run(time_s)

            if "apply gnss re-acquisition reset" in step.note:
                gnss_reacquire_events.append(
                    TopNisEvent(
                        timestamp_ms=step.event_timestamp_ms,
                        time_s=time_s,
                        nis=gnss_pos_nis,
                        gate=step.debug.gnss_position.gate,
                        note=step.note,
                    )
                )
                finalize_gnss_reject_run(time_s)

        if show_progress and progress_every_rows > 0 and step_index % progress_every_rows == 0:
            elapsed_s = time.perf_counter() - start_time
            ratio = 100.0 if total_steps == 0 else step_index * 100.0 / total_steps
            print(
                f"[summarize_history] 已处理 {step_index}/{total_steps} 行 "
                f"({ratio:.1f}%), elapsed={elapsed_s:.1f} s",
                flush=True,
            )

    duration_s = 0.0
    if total_steps > 0:
        duration_s = (last_timestamp_ms - first_timestamp_ms) * 1e-3

    finalize_gnss_reject_run(duration_s if total_steps > 0 else 0.0)

    speed_percentiles = {}
    for axis_name, values in speed_samples.items():
        if not values:
            speed_percentiles[axis_name] = {
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "p99_9": 0.0,
            }
            continue

        values_array = np.asarray(values, dtype=float)
        speed_percentiles[axis_name] = {
            "p90": float(np.percentile(values_array, 90.0)),
            "p95": float(np.percentile(values_array, 95.0)),
            "p99": float(np.percentile(values_array, 99.0)),
            "p99_9": float(np.percentile(values_array, 99.9)),
        }

    summary = {
        "total_steps": total_steps,
        "first_timestamp_ms": first_timestamp_ms,
        "last_timestamp_ms": last_timestamp_ms,
        "duration_s": duration_s,
        "event_counts": event_counts,
        "flag_counts": flag_counts,
        "attempted_counts": attempted_counts,
        "accepted_counts": accepted_counts,
        "note_counters": note_counters,
        "max_metrics": max_metrics,
        "speed_percentiles": speed_percentiles,
        "wheel_top_nis": [item[2] for item in sorted(wheel_top_heap, reverse=True)],
        "gnss_pos_top_nis": [item[2] for item in sorted(gnss_pos_top_heap, reverse=True)],
        "gnss_vel_top_nis": [item[2] for item in sorted(gnss_vel_top_heap, reverse=True)],
        "gnss_course_top_nis": [item[2] for item in sorted(gnss_course_top_heap, reverse=True)],
        "nhc_top_nis": [item[2] for item in sorted(nhc_top_heap, reverse=True)],
        "static_tilt_top_nis": [item[2] for item in sorted(static_tilt_top_heap, reverse=True)],
        "gnss_reacquire_events": gnss_reacquire_events,
        "longest_gnss_pos_reject_run": longest_gnss_reject_run,
        "elapsed_s": time.perf_counter() - start_time,
    }
    return summary


def format_summary_report(summary: dict[str, Any]) -> str:
    """把 `summarize_history()` 的结果格式化成便于终端阅读的报告。"""

    total_steps = summary["total_steps"]
    event_counts = summary["event_counts"]
    flag_counts = summary["flag_counts"]
    attempted_counts = summary["attempted_counts"]
    accepted_counts = summary["accepted_counts"]
    note_counters = summary["note_counters"]
    max_metrics = summary["max_metrics"]
    speed_percentiles = summary["speed_percentiles"]
    longest_gnss_pos_reject_run = summary["longest_gnss_pos_reject_run"]

    def format_accept_line(name: str, key: str) -> str:
        attempted = attempted_counts[key]
        accepted = accepted_counts[key]
        return (
            f"- {name}: attempted={attempted}, accepted={accepted}, "
            f"accept_rate={_safe_rate(accepted, attempted) * 100.0:.2f}%"
        )

    def format_top_events(title: str, events: list[TopNisEvent]) -> list[str]:
        lines = [title]
        if not events:
            lines.append("- 无")
            return lines

        for event in events:
            lines.append(
                "- "
                f"t={event.time_s:.1f}s, ts={event.timestamp_ms}, "
                f"NIS={event.nis:.3f}, gate={event.gate:.3f}, note={event.note}"
            )
        return lines

    lines = [
        "=== 回放数值摘要 ===",
        f"- total_steps: {total_steps}",
        f"- duration_s: {summary['duration_s']:.1f}",
        f"- event_counts: IMU={event_counts['IMU']}, "
        f"WHEEL_SPEED={event_counts['WHEEL_SPEED']}, "
        f"GNSS_POSITION={event_counts['GNSS_POSITION']}",
        f"- measurement_rejected: {flag_counts['measurement_rejected']}",
        f"- static_detected: {flag_counts['static_detected']}",
        f"- static_zero_applied: {flag_counts['static_zero_applied']}",
        "",
        "=== 更新接受率 ===",
        format_accept_line("wheel", "wheel"),
        format_accept_line("gnss_pos", "gnss_pos"),
        format_accept_line("gnss_vel", "gnss_vel"),
        format_accept_line("gnss_course", "gnss_course"),
        format_accept_line("nhc", "nhc"),
        format_accept_line("static_vel", "static_vel"),
        format_accept_line("static_gyro", "static_gyro"),
        format_accept_line("static_tilt", "static_tilt"),
        "",
        "=== 关键计数 ===",
        f"- imu_propagated: {flag_counts['imu_propagated']}",
        f"- wheel_applied: {flag_counts['wheel_applied']}",
        f"- gnss_position_applied: {flag_counts['gnss_position_applied']}",
        f"- gnss_velocity_applied: {flag_counts['gnss_velocity_applied']}",
        f"- gnss_course_applied: {flag_counts['gnss_course_applied']}",
        f"- nhc_applied: {flag_counts['nhc_applied']}",
        f"- gnss_unusable_skip: {note_counters['gnss_unusable_skip']}",
        f"- gnss_pos_nis_reject: {note_counters['gnss_pos_nis_reject']}",
        f"- gnss_reacquire_reset: {note_counters['gnss_reacquire_reset']}",
        f"- gnss_course_nis_reject: {note_counters['gnss_course_nis_reject']}",
        f"- nhc_nis_reject: {note_counters['nhc_nis_reject']}",
        f"- wheel_nis_reject: {note_counters['wheel_nis_reject']}",
        f"- static_updates_reject: {note_counters['static_updates_reject']}",
        "",
        "=== GNSS 长拒绝段 ===",
        f"- longest_gnss_pos_reject_run_count: {longest_gnss_pos_reject_run['count']}",
        f"- longest_gnss_pos_reject_run_start_s: {longest_gnss_pos_reject_run['start_time_s']:.1f}",
        f"- longest_gnss_pos_reject_run_end_s: {longest_gnss_pos_reject_run['end_time_s']:.1f}",
        "",
        "=== 极值 ===",
        f"- max_forward_speed_mps: {max_metrics['forward_speed_mps']:.3f}",
        f"- max_lateral_speed_mps: {max_metrics['lateral_speed_mps']:.3f}",
        f"- max_vertical_speed_mps: {max_metrics['vertical_speed_mps']:.3f}",
        f"- max_abs_roll_rad: {max_metrics['roll_abs_rad']:.3f}",
        f"- max_abs_pitch_rad: {max_metrics['pitch_abs_rad']:.3f}",
        f"- max_wheel_nis: {max_metrics['wheel_nis']:.3f}",
        f"- max_gnss_pos_nis: {max_metrics['gnss_pos_nis']:.3f}",
        f"- max_gnss_vel_nis: {max_metrics['gnss_vel_nis']:.3f}",
        f"- max_gnss_course_nis: {max_metrics['gnss_course_nis']:.3f}",
        f"- max_nhc_nis: {max_metrics['nhc_nis']:.3f}",
        f"- max_static_vel_nis: {max_metrics['static_vel_nis']:.3f}",
        f"- max_static_gyro_nis: {max_metrics['static_gyro_nis']:.3f}",
        f"- max_static_tilt_nis: {max_metrics['static_tilt_nis']:.3f}",
        f"- max_gnss_pos_innovation_norm_m: {max_metrics['gnss_pos_innovation_norm']:.3f}",
        f"- max_gnss_vel_innovation_norm_mps: {max_metrics['gnss_vel_innovation_norm']:.3f}",
        "",
        "=== 速度分位数 ===",
        f"- forward_speed_p90_mps: {speed_percentiles['forward']['p90']:.3f}",
        f"- forward_speed_p95_mps: {speed_percentiles['forward']['p95']:.3f}",
        f"- forward_speed_p99_mps: {speed_percentiles['forward']['p99']:.3f}",
        f"- forward_speed_p99_9_mps: {speed_percentiles['forward']['p99_9']:.3f}",
        f"- lateral_speed_p90_mps: {speed_percentiles['lateral']['p90']:.3f}",
        f"- lateral_speed_p95_mps: {speed_percentiles['lateral']['p95']:.3f}",
        f"- lateral_speed_p99_mps: {speed_percentiles['lateral']['p99']:.3f}",
        f"- lateral_speed_p99_9_mps: {speed_percentiles['lateral']['p99_9']:.3f}",
        f"- vertical_speed_p90_mps: {speed_percentiles['vertical']['p90']:.3f}",
        f"- vertical_speed_p95_mps: {speed_percentiles['vertical']['p95']:.3f}",
        f"- vertical_speed_p99_mps: {speed_percentiles['vertical']['p99']:.3f}",
        f"- vertical_speed_p99_9_mps: {speed_percentiles['vertical']['p99_9']:.3f}",
        "",
    ]

    lines.extend(format_top_events("=== Top GNSS 位置 NIS ===", summary["gnss_pos_top_nis"]))
    lines.append("")
    lines.extend(format_top_events("=== GNSS 重捕获事件 ===", summary["gnss_reacquire_events"]))
    lines.append("")
    lines.extend(format_top_events("=== Top wheel NIS ===", summary["wheel_top_nis"]))
    lines.append("")
    lines.extend(format_top_events("=== Top GNSS 速度 NIS ===", summary["gnss_vel_top_nis"]))
    lines.append("")
    lines.extend(format_top_events("=== Top GNSS course NIS ===", summary["gnss_course_top_nis"]))
    lines.append("")
    lines.extend(format_top_events("=== Top NHC NIS ===", summary["nhc_top_nis"]))
    lines.append("")
    lines.extend(format_top_events("=== Top static tilt NIS ===", summary["static_tilt_top_nis"]))
    lines.append("")
    lines.append(f"=== 摘要耗时 ===\n- elapsed_s: {summary['elapsed_s']:.1f}")

    return "\n".join(lines)



def run_log_files(
    wheel_speed_log: str | Path,
    imu_log: str | Path,
    gnss_json_log: str | Path,
    config: cpp.ReplayRunnerConfig | None = None,
) -> cpp.ReplayHistory:
    """直接从三份原始日志生成一整段回放历史。"""

    runner = cpp.ReplayRunner(config or cpp.ReplayRunnerConfig())
    return runner.run_log_files(
        str(wheel_speed_log),
        str(imu_log),
        str(gnss_json_log),
    )


def _yaw_from_quaternion(quaternion: Any) -> float:
    return math.atan2(
        2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
        1.0 - 2.0 * (quaternion.y * quaternion.y + quaternion.z * quaternion.z),
    )


def _roll_pitch_from_quaternion(quaternion: Any) -> tuple[float, float]:
    sinr_cosp = 2.0 * (quaternion.w * quaternion.x + quaternion.y * quaternion.z)
    cosr_cosp = 1.0 - 2.0 * (quaternion.x * quaternion.x + quaternion.y * quaternion.y)
    roll_rad = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (quaternion.w * quaternion.y - quaternion.z * quaternion.x)
    if abs(sinp) >= 1.0:
        pitch_rad = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch_rad = math.asin(sinp)

    return roll_rad, pitch_rad


def _vector3_norm(vector: Any) -> float:
    return math.sqrt(vector.x * vector.x + vector.y * vector.y + vector.z * vector.z)


def _array_value(values: Any, index: int) -> float:
    try:
        return float(values[index])
    except (IndexError, TypeError, ValueError):
        return 0.0


def _flatten_measurement_dx(prefix: str, values: Any) -> dict[str, float]:
    row: dict[str, float] = {}
    squared_norm = 0.0
    for name, index in _ERROR_STATE_COMPONENTS:
        component = _array_value(values, index)
        row[f"{prefix}_{name}"] = component
        squared_norm += component * component
    row[f"{prefix}_norm"] = math.sqrt(squared_norm)
    return row


def _step_to_row(
    step: Any,
    *,
    event_index: int,
    base_timestamp_ms: int,
) -> dict[str, Any]:
    yaw = _yaw_from_quaternion(step.state.q_nb)
    roll_rad, pitch_rad = _roll_pitch_from_quaternion(step.state.q_nb)
    gnss_pos_innovation_norm = _vector3_norm(step.debug.gnss_position.innovation)
    gnss_vel_innovation_norm = _vector3_norm(step.debug.gnss_velocity.innovation)
    static_vel_innovation_norm = _vector3_norm(step.debug.static_zero_velocity.innovation)
    imu_body_accel_norm = _vector3_norm(step.debug.imu_body_accel_mps2)
    imu_body_gyro_norm = _vector3_norm(step.debug.imu_body_gyro_radps)

    row = {
        "event_index": event_index,
        "timestamp_ms": step.event_timestamp_ms,
        "time_s": (step.event_timestamp_ms - base_timestamp_ms) * 1e-3,
        "event_kind": step.event_kind.name,
        "note": step.note,
        "p_n": step.state.position_ned_m.x,
        "p_e": step.state.position_ned_m.y,
        "p_d": step.state.position_ned_m.z,
        "v_n": step.state.velocity_ned_mps.x,
        "v_e": step.state.velocity_ned_mps.y,
        "v_d": step.state.velocity_ned_mps.z,
        "roll_rad": roll_rad,
        "pitch_rad": pitch_rad,
        "yaw_rad": yaw,
        "q_w": step.state.q_nb.w,
        "q_x": step.state.q_nb.x,
        "q_y": step.state.q_nb.y,
        "q_z": step.state.q_nb.z,
        "gyro_bias_x_radps": step.state.gyro_bias_radps.x,
        "gyro_bias_y_radps": step.state.gyro_bias_radps.y,
        "gyro_bias_z_radps": step.state.gyro_bias_radps.z,
        "accel_bias_x_mps2": step.state.accel_bias_mps2.x,
        "accel_bias_y_mps2": step.state.accel_bias_mps2.y,
        "accel_bias_z_mps2": step.state.accel_bias_mps2.z,
        "odo_scale": step.state.odo_scale,
        "yaw_mount_state_rad": step.state.yaw_mount_residual_rad,
        "yaw_mount_state_deg": math.degrees(step.state.yaw_mount_residual_rad),
        "lever_arm_x_state_m": step.state.lever_arm_x_m,
        "lever_arm_y_state_m": step.state.lever_arm_y_m,
        "device_to_gnss_antenna_x_state_m": step.state.device_to_gnss_antenna_x_m,
        "device_to_gnss_antenna_y_state_m": step.state.device_to_gnss_antenna_y_m,
        "forward_speed_mps": step.debug.current_forward_speed_mps,
        "lateral_speed_mps": step.debug.current_lateral_speed_mps,
        "vertical_speed_mps": step.debug.current_vertical_speed_mps,
        "p_ref_n": step.debug.current_vehicle_reference_position_ned_m.x,
        "p_ref_e": step.debug.current_vehicle_reference_position_ned_m.y,
        "p_ref_d": step.debug.current_vehicle_reference_position_ned_m.z,
        "v_ref_n": step.debug.current_vehicle_reference_velocity_ned_mps.x,
        "v_ref_e": step.debug.current_vehicle_reference_velocity_ned_mps.y,
        "v_ref_d": step.debug.current_vehicle_reference_velocity_ned_mps.z,
        "imu_body_gyro_x_radps": step.debug.imu_body_gyro_radps.x,
        "imu_body_gyro_y_radps": step.debug.imu_body_gyro_radps.y,
        "imu_body_gyro_z_radps": step.debug.imu_body_gyro_radps.z,
        "imu_body_gyro_norm_radps": imu_body_gyro_norm,
        "imu_body_accel_x_mps2": step.debug.imu_body_accel_mps2.x,
        "imu_body_accel_y_mps2": step.debug.imu_body_accel_mps2.y,
        "imu_body_accel_z_mps2": step.debug.imu_body_accel_mps2.z,
        "imu_body_accel_norm_mps2": imu_body_accel_norm,
        "imu_propagated": step.flags.imu_propagated,
        "wheel_applied": step.flags.wheel_applied,
        "gnss_position_applied": step.flags.gnss_position_applied,
        "gnss_velocity_applied": step.flags.gnss_velocity_applied,
        "gnss_course_applied": step.flags.gnss_course_applied,
        "nhc_applied": step.flags.nhc_applied,
        "static_zero_applied": step.flags.static_zero_applied,
        "measurement_rejected": step.flags.measurement_rejected,
        "static_detected": step.debug.static_detection.detected,
        "static_wheel_speed_mps": step.debug.static_detection.wheel_speed_mps,
        "static_accel_abs_error_mps2": step.debug.static_detection.accel_abs_error_mps2,
        "static_gyro_abs_radps": step.debug.static_detection.gyro_abs_radps,
        "tilt_candidate": step.debug.tilt_leveling.candidate,
        "tilt_applied": step.debug.tilt_leveling.applied,
        "tilt_accel_abs_error_mps2": step.debug.tilt_leveling.accel_abs_error_mps2,
        "tilt_gyro_abs_radps": step.debug.tilt_leveling.gyro_abs_radps,
        "tilt_nis": step.debug.tilt_leveling.nis,
        "tilt_gate": step.debug.tilt_leveling.gate,
        "forward_accel_candidate": step.debug.forward_accel_propagation.candidate,
        "forward_accel_applied": step.debug.forward_accel_propagation.applied,
        "forward_accel_wheel_age_s": step.debug.forward_accel_propagation.wheel_age_s,
        "forward_linear_accel_mps2": (
            step.debug.forward_accel_propagation.forward_linear_accel_mps2
        ),
        "ctx_gnss_outage_active": step.debug.motion_context.gnss_outage_active,
        "ctx_static_candidate": step.debug.motion_context.static_candidate,
        "ctx_low_dynamic_tilt_candidate": step.debug.motion_context.low_dynamic_tilt_candidate,
        "ctx_high_dynamic_turn": step.debug.motion_context.high_dynamic_turn,
        "ctx_nhc_outage_initial_hold_active": (
            step.debug.motion_context.nhc_outage_initial_hold_active
        ),
        "ctx_gnss_outage_duration_s": step.debug.motion_context.gnss_outage_duration_s,
        "ctx_wheel_speed_mps": step.debug.motion_context.wheel_speed_mps,
        "ctx_effective_speed_mps": step.debug.motion_context.effective_speed_mps,
        "ctx_accel_abs_error_mps2": step.debug.motion_context.accel_abs_error_mps2,
        "ctx_longitudinal_accel_mps2": step.debug.motion_context.longitudinal_accel_mps2,
        "ctx_lateral_accel_mps2": step.debug.motion_context.lateral_accel_mps2,
        "ctx_vertical_accel_mps2": step.debug.motion_context.vertical_accel_mps2,
        "ctx_gyro_abs_radps": step.debug.motion_context.gyro_abs_radps,
        "ctx_yaw_rate_radps": step.debug.motion_context.yaw_rate_radps,
        "policy_allow_nhc": step.debug.policy_decision.allow_nhc,
        "policy_allow_tilt_leveling": step.debug.policy_decision.allow_tilt_leveling,
        "policy_nhc_lateral_noise_scale": step.debug.policy_decision.nhc_lateral_noise_scale,
        "policy_nhc_vertical_noise_scale": step.debug.policy_decision.nhc_vertical_noise_scale,
        "wheel_attempted": step.debug.wheel_speed.attempted,
        "wheel_accepted": step.debug.wheel_speed.accepted,
        "wheel_measured_mps": step.debug.wheel_speed.measured,
        "wheel_predicted_mps": step.debug.wheel_speed.predicted,
        "wheel_innovation_mps": step.debug.wheel_speed.innovation,
        "wheel_nis": step.debug.wheel_speed.nis,
        "wheel_gate": step.debug.wheel_speed.gate,
        "gnss_pos_attempted": step.debug.gnss_position.attempted,
        "gnss_pos_accepted": step.debug.gnss_position.accepted,
        "gnss_pos_measured_n": step.debug.gnss_position.measured.x,
        "gnss_pos_measured_e": step.debug.gnss_position.measured.y,
        "gnss_pos_measured_d": step.debug.gnss_position.measured.z,
        "gnss_pos_predicted_n": step.debug.gnss_position.predicted.x,
        "gnss_pos_predicted_e": step.debug.gnss_position.predicted.y,
        "gnss_pos_predicted_d": step.debug.gnss_position.predicted.z,
        "gnss_pos_innovation_n": step.debug.gnss_position.innovation.x,
        "gnss_pos_innovation_e": step.debug.gnss_position.innovation.y,
        "gnss_pos_innovation_d": step.debug.gnss_position.innovation.z,
        "gnss_pos_innovation_norm": gnss_pos_innovation_norm,
        "gnss_pos_nis": step.debug.gnss_position.nis,
        "gnss_pos_gate": step.debug.gnss_position.gate,
        "gnss_vel_attempted": step.debug.gnss_velocity.attempted,
        "gnss_vel_accepted": step.debug.gnss_velocity.accepted,
        "gnss_vel_measured_n": step.debug.gnss_velocity.measured.x,
        "gnss_vel_measured_e": step.debug.gnss_velocity.measured.y,
        "gnss_vel_measured_d": step.debug.gnss_velocity.measured.z,
        "gnss_vel_predicted_n": step.debug.gnss_velocity.predicted.x,
        "gnss_vel_predicted_e": step.debug.gnss_velocity.predicted.y,
        "gnss_vel_predicted_d": step.debug.gnss_velocity.predicted.z,
        "gnss_vel_innovation_n": step.debug.gnss_velocity.innovation.x,
        "gnss_vel_innovation_e": step.debug.gnss_velocity.innovation.y,
        "gnss_vel_innovation_d": step.debug.gnss_velocity.innovation.z,
        "gnss_vel_innovation_norm": gnss_vel_innovation_norm,
        "gnss_vel_nis": step.debug.gnss_velocity.nis,
        "gnss_vel_gate": step.debug.gnss_velocity.gate,
        "gnss_course_attempted": step.debug.gnss_course.attempted,
        "gnss_course_accepted": step.debug.gnss_course.accepted,
        "gnss_course_measured_rad": step.debug.gnss_course.measured,
        "gnss_course_predicted_rad": step.debug.gnss_course.predicted,
        "gnss_course_innovation_rad": step.debug.gnss_course.innovation,
        "gnss_course_nis": step.debug.gnss_course.nis,
        "gnss_course_gate": step.debug.gnss_course.gate,
        "nhc_attempted": step.debug.nhc_velocity.attempted,
        "nhc_accepted": step.debug.nhc_velocity.accepted,
        "nhc_measured_lateral": step.debug.nhc_velocity.measured.x,
        "nhc_measured_vertical": step.debug.nhc_velocity.measured.y,
        "nhc_predicted_lateral": step.debug.nhc_velocity.predicted.x,
        "nhc_predicted_vertical": step.debug.nhc_velocity.predicted.y,
        "nhc_innovation_lateral": step.debug.nhc_velocity.innovation.x,
        "nhc_innovation_vertical": step.debug.nhc_velocity.innovation.y,
        "nhc_nis": step.debug.nhc_velocity.nis,
        "nhc_gate": step.debug.nhc_velocity.gate,
        "static_vel_attempted": step.debug.static_zero_velocity.attempted,
        "static_vel_accepted": step.debug.static_zero_velocity.accepted,
        "static_vel_innovation_n": step.debug.static_zero_velocity.innovation.x,
        "static_vel_innovation_e": step.debug.static_zero_velocity.innovation.y,
        "static_vel_innovation_d": step.debug.static_zero_velocity.innovation.z,
        "static_vel_innovation_norm": static_vel_innovation_norm,
        "static_vel_nis": step.debug.static_zero_velocity.nis,
        "static_vel_gate": step.debug.static_zero_velocity.gate,
        "static_gyro_attempted": step.debug.static_gyro_bias.attempted,
        "static_gyro_accepted": step.debug.static_gyro_bias.accepted,
        "static_gyro_measured_x": step.debug.static_gyro_bias.measured.x,
        "static_gyro_measured_y": step.debug.static_gyro_bias.measured.y,
        "static_gyro_measured_z": step.debug.static_gyro_bias.measured.z,
        "static_gyro_predicted_x": step.debug.static_gyro_bias.predicted.x,
        "static_gyro_predicted_y": step.debug.static_gyro_bias.predicted.y,
        "static_gyro_predicted_z": step.debug.static_gyro_bias.predicted.z,
        "static_gyro_innovation_x": step.debug.static_gyro_bias.innovation.x,
        "static_gyro_innovation_y": step.debug.static_gyro_bias.innovation.y,
        "static_gyro_innovation_z": step.debug.static_gyro_bias.innovation.z,
        "static_gyro_nis": step.debug.static_gyro_bias.nis,
        "static_gyro_gate": step.debug.static_gyro_bias.gate,
        "static_tilt_attempted": step.debug.static_tilt.attempted,
        "static_tilt_accepted": step.debug.static_tilt.accepted,
        "static_tilt_measured_roll_rad": step.debug.static_tilt.measured.x,
        "static_tilt_measured_pitch_rad": step.debug.static_tilt.measured.y,
        "static_tilt_predicted_roll_rad": step.debug.static_tilt.predicted.x,
        "static_tilt_predicted_pitch_rad": step.debug.static_tilt.predicted.y,
        "static_tilt_innovation_roll_rad": step.debug.static_tilt.innovation.x,
        "static_tilt_innovation_pitch_rad": step.debug.static_tilt.innovation.y,
        "static_tilt_nis": step.debug.static_tilt.nis,
        "static_tilt_gate": step.debug.static_tilt.gate,
    }

    row.update(
        _flatten_measurement_dx("gnss_pos_dx", step.debug.gnss_position.correction_dx)
    )
    row.update(
        _flatten_measurement_dx("gnss_vel_dx", step.debug.gnss_velocity.correction_dx)
    )

    for cov_index, value in enumerate(step.debug.covariance_diag):
        row[f"cov_diag_{cov_index}"] = value

    return row


def find_attitude_anomaly_windows(
    dataframe: pd.DataFrame,
    *,
    roll_deg_threshold: float = 120.0,
    pitch_deg_threshold: float = 60.0,
    min_duration_s: float = 0.0,
    top_k: int = 5,
) -> list[AttitudeAnomalyWindow]:
    """从 DataFrame 中找出 roll / pitch 明显异常的连续时间窗。

    这不是在判定“真姿态错误”的绝对真值，
    而是在帮我们快速定位：
    1. 哪些时间段姿态解明显偏离普通车载工况
    2. 这些窗口里 tilt leveling 有没有频繁介入
    3. 后续该优先放大哪些局部图去排查
    """

    if dataframe.empty:
        return []

    roll_threshold_rad = math.radians(roll_deg_threshold)
    pitch_threshold_rad = math.radians(pitch_deg_threshold)
    anomaly_mask = (
        dataframe["roll_rad"].abs() >= roll_threshold_rad
    ) | (
        dataframe["pitch_rad"].abs() >= pitch_threshold_rad
    )

    windows: list[AttitudeAnomalyWindow] = []
    start_index: int | None = None

    for row_index, is_anomaly in enumerate(anomaly_mask.to_list()):
        if is_anomaly and start_index is None:
            start_index = row_index
        elif not is_anomaly and start_index is not None:
            window_df = dataframe.iloc[start_index:row_index]
            start_index = None
            if window_df.empty:
                continue

            duration_s = float(window_df["time_s"].iloc[-1] - window_df["time_s"].iloc[0])
            if duration_s < min_duration_s:
                continue

            windows.append(
                AttitudeAnomalyWindow(
                    start_time_s=float(window_df["time_s"].iloc[0]),
                    end_time_s=float(window_df["time_s"].iloc[-1]),
                    duration_s=duration_s,
                    max_abs_roll_deg=math.degrees(float(window_df["roll_rad"].abs().max())),
                    max_abs_pitch_deg=math.degrees(float(window_df["pitch_rad"].abs().max())),
                    tilt_candidate_count=int(window_df["tilt_candidate"].sum()),
                    tilt_applied_count=int(window_df["tilt_applied"].sum()),
                )
            )

    if start_index is not None:
        window_df = dataframe.iloc[start_index:]
        if not window_df.empty:
            duration_s = float(window_df["time_s"].iloc[-1] - window_df["time_s"].iloc[0])
            if duration_s >= min_duration_s:
                windows.append(
                    AttitudeAnomalyWindow(
                        start_time_s=float(window_df["time_s"].iloc[0]),
                        end_time_s=float(window_df["time_s"].iloc[-1]),
                        duration_s=duration_s,
                        max_abs_roll_deg=math.degrees(float(window_df["roll_rad"].abs().max())),
                        max_abs_pitch_deg=math.degrees(float(window_df["pitch_rad"].abs().max())),
                        tilt_candidate_count=int(window_df["tilt_candidate"].sum()),
                        tilt_applied_count=int(window_df["tilt_applied"].sum()),
                    )
                )

    windows.sort(key=lambda item: (item.max_abs_pitch_deg, item.max_abs_roll_deg, item.duration_s), reverse=True)
    return windows[:top_k]


def history_to_dataframe(
    history: cpp.ReplayHistory,
    *,
    show_progress: bool = False,
    progress_every_rows: int = 100_000,
    start_time_s: float | None = None,
    end_time_s: float | None = None,
) -> pd.DataFrame:
    """把 C++ 的 ReplayHistory 展平成 pandas DataFrame。

    设计原则：
    1. 每一行对应一次事件处理结果
    2. 先暴露最常用的状态、门控、创新、NIS、协方差对角线
    3. 列名尽量直接，便于 notebook 里快速筛选和画图
    """

    total_steps = len(history.steps)
    rows: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    base_timestamp_ms = history.steps[0].event_timestamp_ms if total_steps > 0 else 0

    for step_index, step in enumerate(history.steps, start=1):
        current_time_s = (step.event_timestamp_ms - base_timestamp_ms) * 1e-3
        if start_time_s is not None and current_time_s < start_time_s:
            continue
        if end_time_s is not None and current_time_s > end_time_s:
            continue

        rows.append(
            _step_to_row(
                step,
                event_index=step_index - 1,
                base_timestamp_ms=base_timestamp_ms,
            )
        )

        if show_progress and progress_every_rows > 0 and step_index % progress_every_rows == 0:
            elapsed_s = time.perf_counter() - start_time
            ratio = 100.0 if total_steps == 0 else step_index * 100.0 / total_steps
            print(
                f"[history_to_dataframe] 已处理 {step_index}/{total_steps} 行 "
                f"({ratio:.1f}%), elapsed={elapsed_s:.1f} s",
                flush=True,
            )

    dataframe = pd.DataFrame(rows)
    if show_progress:
        elapsed_s = time.perf_counter() - start_time
        print(
            f"[history_to_dataframe] DataFrame 构建完成，行数={len(dataframe)}, "
            f"elapsed={elapsed_s:.1f} s",
            flush=True,
        )
    return dataframe


def slice_dataframe_by_time(
    dataframe: pd.DataFrame,
    *,
    start_time_s: float,
    end_time_s: float,
) -> pd.DataFrame:
    """从已有 DataFrame 中裁出一个时间窗口。"""

    return dataframe[(dataframe["time_s"] >= start_time_s) & (dataframe["time_s"] <= end_time_s)].copy()


def _prepare_matplotlib_cache_dir() -> Path:
    """给 matplotlib 准备一个可写缓存目录。

    背景：
    1. 首次导入 matplotlib 时，它会扫描系统字体并写字体缓存
    2. 如果默认用户目录缓存不可写，或者字体缓存目录很慢，就容易看起来像“卡住”
    3. 这里默认把缓存放到项目里的 `.mpl-cache`，便于本地脚本稳定运行
    """

    if "MPLCONFIGDIR" in os.environ and os.environ["MPLCONFIGDIR"].strip():
        cache_dir = Path(os.environ["MPLCONFIGDIR"]).expanduser()
    else:
        cache_dir = Path.cwd() / ".mpl-cache"
        os.environ["MPLCONFIGDIR"] = str(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _configure_matplotlib_fonts():
    """为 matplotlib 选择一个可用的中文字体。

    目标：
    1. 保留图里的中文标题和标签
    2. 避免保存图片时出现大量 glyph missing 警告
    3. 优先使用当前 macOS 上常见、可读性较好的中文字体
    """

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
        # macOS 常见中文字体，优先放前面。
        "PingFang SC",
        "Hiragino Sans GB",
        "Songti SC",
        "STHeiti",
        "Heiti SC",
        "Arial Unicode MS",
        # 兼容其他机器上常见的中文字体。
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
    ]

    if "INS_FUSION_MPL_FONT" in os.environ and os.environ["INS_FUSION_MPL_FONT"].strip():
        preferred_candidates.insert(0, os.environ["INS_FUSION_MPL_FONT"].strip())

    available_font_names = {font.name for font in font_manager.fontManager.ttflist}

    selected_font = None
    for candidate in preferred_candidates:
        if candidate in available_font_names:
            selected_font = candidate
            break

    if selected_font is None:
        selected_font = "DejaVu Sans"

    _MATPLOTLIB_CJK_FONT_NAME = selected_font
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [selected_font, "DejaVu Sans"]

    # 中文字体配置后，顺手关闭 unicode minus 的兼容问题，
    # 避免部分字体下负号显示成方块或异常短横线。
    matplotlib.rcParams["axes.unicode_minus"] = False
    return selected_font


def plot_core_panels(dataframe: pd.DataFrame):
    """画第一批最常用的调试图。"""

    # 按需导入 matplotlib，避免“只是做数据整理”时也触发字体缓存构建。
    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    axes[0, 0].plot(dataframe["p_e"], dataframe["p_n"], linewidth=1.0)
    axes[0, 0].set_title("轨迹（E-N）")
    axes[0, 0].set_xlabel("East [m]")
    axes[0, 0].set_ylabel("North [m]")
    axes[0, 0].grid(True, alpha=0.3)

    attitude_axis = axes[0, 1]
    speed_axis = attitude_axis.twinx()
    attitude_axis.plot(dataframe["time_s"], dataframe["yaw_rad"], label="yaw", color="#1f77b4")
    attitude_axis.plot(
        dataframe["time_s"],
        dataframe["roll_rad"],
        label="roll",
        color="#2ca02c",
        alpha=0.8,
    )
    attitude_axis.plot(
        dataframe["time_s"],
        dataframe["pitch_rad"],
        label="pitch",
        color="#d62728",
        alpha=0.8,
    )
    speed_axis.plot(
        dataframe["time_s"],
        dataframe["forward_speed_mps"],
        label="forward speed",
        color="#ff7f0e",
    )
    attitude_axis.set_title("姿态角与前向速度")
    attitude_axis.set_xlabel("Time [s]")
    attitude_axis.set_ylabel("Angle [rad]")
    speed_axis.set_ylabel("Speed [m/s]")
    attitude_axis.grid(True, alpha=0.3)
    attitude_handles, attitude_labels = attitude_axis.get_legend_handles_labels()
    speed_handles, speed_labels = speed_axis.get_legend_handles_labels()
    attitude_axis.legend(
        attitude_handles + speed_handles,
        attitude_labels + speed_labels,
        loc="best",
    )

    axes[1, 0].plot(dataframe["time_s"], dataframe["wheel_innovation_mps"], label="wheel innovation")
    axes[1, 0].plot(dataframe["time_s"], dataframe["wheel_nis"], label="wheel NIS")
    axes[1, 0].plot(dataframe["time_s"], dataframe["wheel_gate"], label="wheel gate", linestyle="--")
    axes[1, 0].set_title("轮速创新与门控")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(dataframe["time_s"], dataframe["gnss_pos_innovation_norm"], label="GNSS pos innovation norm")
    axes[1, 1].plot(dataframe["time_s"], dataframe["gnss_pos_nis"], label="GNSS pos NIS")
    axes[1, 1].plot(dataframe["time_s"], dataframe["gnss_pos_gate"], label="GNSS pos gate", linestyle="--")
    axes[1, 1].plot(
        dataframe["time_s"],
        dataframe["static_detected"].astype(float),
        label="static flag",
        alpha=0.7,
    )
    axes[1, 1].set_title("GNSS 位置创新 / NIS / 静止标志")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    return figure


def plot_window_panels(
    dataframe: pd.DataFrame,
    *,
    start_time_s: float,
    end_time_s: float,
    title_prefix: str = "",
    marker_times_s: list[tuple[float, str, str]] | None = None,
):
    """画单个异常时间窗的局部诊断图。

    这张图的目标不是做全局总览，而是回答：
    1. 这一小段里 GNSS 量测到底来了没有
    2. 来了以后是被接受还是被拒绝
    3. 预测轨迹和 GNSS 量测之间到底差了多少
    4. wheel / static 在这一段里有没有正常工作
    """

    window_df = slice_dataframe_by_time(
        dataframe,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
    )
    if window_df.empty:
        raise ValueError(
            f"time window [{start_time_s}, {end_time_s}] does not contain any rows"
        )

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(16, 12), constrained_layout=True)
    title = f"{title_prefix} [{start_time_s:.1f}s, {end_time_s:.1f}s]".strip()
    figure.suptitle(title)

    # 1. 轨迹对比：
    # 蓝线是当前融合状态轨迹；
    # 绿点是成功接受的 GNSS 位置；
    # 红叉是尝试但被拒绝的 GNSS 位置。
    axes[0, 0].plot(window_df["p_e"], window_df["p_n"], label="fused state", linewidth=1.2)

    accepted_gnss = window_df[window_df["gnss_pos_accepted"]]
    rejected_gnss = window_df[
        window_df["gnss_pos_attempted"] & (~window_df["gnss_pos_accepted"])
    ]
    if not accepted_gnss.empty:
        axes[0, 0].scatter(
            accepted_gnss["gnss_pos_measured_e"],
            accepted_gnss["gnss_pos_measured_n"],
            s=18,
            c="#2ca02c",
            label="accepted GNSS",
        )
    if not rejected_gnss.empty:
        axes[0, 0].scatter(
            rejected_gnss["gnss_pos_measured_e"],
            rejected_gnss["gnss_pos_measured_n"],
            s=22,
            c="#d62728",
            marker="x",
            label="rejected GNSS",
        )
    axes[0, 0].set_title("局部轨迹与 GNSS 量测")
    axes[0, 0].set_xlabel("East [m]")
    axes[0, 0].set_ylabel("North [m]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # 2. yaw 和速度拆到左右两个 y 轴。
    # 左轴看角度，右轴看车体系速度，避免“弧度和米每秒混到一条轴上”太难读。
    unwrapped_yaw = np.unwrap(window_df["yaw_rad"].to_numpy())
    yaw_axis = axes[0, 1]
    speed_axis = yaw_axis.twinx()

    yaw_axis.plot(window_df["time_s"], unwrapped_yaw, label="yaw unwrap", color="#1f77b4")
    yaw_axis.plot(
        window_df["time_s"],
        window_df["roll_rad"],
        label="roll",
        color="#2ca02c",
        alpha=0.8,
    )
    yaw_axis.plot(
        window_df["time_s"],
        window_df["pitch_rad"],
        label="pitch",
        color="#d62728",
        alpha=0.8,
    )
    speed_axis.plot(
        window_df["time_s"],
        window_df["forward_speed_mps"],
        label="forward speed",
        color="#ff7f0e",
    )
    speed_axis.plot(
        window_df["time_s"],
        window_df["lateral_speed_mps"],
        label="lateral speed",
        color="#d62728",
        alpha=0.8,
    )
    speed_axis.plot(
        window_df["time_s"],
        window_df["vertical_speed_mps"],
        label="vertical speed",
        color="#9467bd",
        alpha=0.8,
    )

    course_points = window_df[window_df["gnss_course_attempted"]]
    if not course_points.empty:
        measured_course = np.unwrap(course_points["gnss_course_measured_rad"].to_numpy())
        yaw_axis.scatter(
            course_points["time_s"],
            measured_course,
            s=16,
            c="#2ca02c",
            label="gnss course",
        )
    yaw_axis.set_title("局部航向与车体系速度")
    yaw_axis.set_xlabel("Time [s]")
    yaw_axis.set_ylabel("Yaw [rad]")
    speed_axis.set_ylabel("Speed [m/s]")
    yaw_axis.grid(True, alpha=0.3)

    yaw_handles, yaw_labels = yaw_axis.get_legend_handles_labels()
    speed_handles, speed_labels = speed_axis.get_legend_handles_labels()
    yaw_axis.legend(yaw_handles + speed_handles, yaw_labels + speed_labels, loc="best")

    axes[1, 0].plot(
        window_df["time_s"],
        window_df["gnss_pos_innovation_norm"],
        label="GNSS pos innovation norm",
    )
    axes[1, 0].plot(window_df["time_s"], window_df["gnss_pos_nis"], label="GNSS pos NIS")
    axes[1, 0].plot(
        window_df["time_s"],
        window_df["gnss_pos_gate"],
        label="GNSS pos gate",
        linestyle="--",
    )
    axes[1, 0].set_title("GNSS 位置创新与门控")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(
        window_df["time_s"],
        window_df["gnss_vel_innovation_norm"],
        label="GNSS vel innovation norm",
    )
    axes[1, 1].plot(window_df["time_s"], window_df["gnss_vel_nis"], label="GNSS vel NIS")
    axes[1, 1].plot(window_df["time_s"], window_df["gnss_course_nis"], label="GNSS course NIS")
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["static_tilt_nis"],
        label="static tilt NIS",
        alpha=0.8,
    )
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["imu_body_accel_norm_mps2"],
        label="|accel_body|",
        alpha=0.7,
    )
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["gnss_vel_gate"],
        label="GNSS vel gate",
        linestyle="--",
    )
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["gnss_course_gate"],
        label="GNSS course gate",
        linestyle=":",
    )
    axes[1, 1].plot(
        window_df["time_s"],
        window_df["static_tilt_gate"],
        label="static tilt gate",
        linestyle="-.",
        alpha=0.8,
    )
    axes[1, 1].set_title("GNSS 速度创新与门控")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    axes[2, 0].plot(
        window_df["time_s"],
        window_df["wheel_innovation_mps"],
        label="wheel innovation",
    )
    axes[2, 0].plot(window_df["time_s"], window_df["wheel_nis"], label="wheel NIS")
    axes[2, 0].plot(window_df["time_s"], window_df["nhc_nis"], label="NHC NIS")
    axes[2, 0].plot(
        window_df["time_s"],
        window_df["wheel_gate"],
        label="wheel gate",
        linestyle="--",
    )
    axes[2, 0].plot(
        window_df["time_s"],
        window_df["nhc_gate"],
        label="NHC gate",
        linestyle=":",
    )
    axes[2, 0].set_title("轮速创新与门控")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()

    axes[2, 1].plot(
        window_df["time_s"],
        window_df["static_detected"].astype(float),
        label="static_detected",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["static_zero_applied"].astype(float),
        label="static_zero_applied",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["gnss_position_applied"].astype(float),
        label="gnss_position_applied",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["gnss_course_applied"].astype(float),
        label="gnss_course_applied",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["nhc_applied"].astype(float),
        label="nhc_applied",
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["tilt_candidate"].astype(float),
        label="tilt_candidate",
        alpha=0.8,
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["tilt_applied"].astype(float),
        label="tilt_applied",
        alpha=0.8,
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["static_tilt_accepted"].astype(float),
        label="static_tilt_accepted",
        alpha=0.8,
    )
    axes[2, 1].plot(
        window_df["time_s"],
        window_df["measurement_rejected"].astype(float),
        label="measurement_rejected",
        alpha=0.8,
    )
    axes[2, 1].set_title("模式与门控标志")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].set_ylim(-0.1, 1.2)
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()

    # 如果调用方给了关键时刻标记，就把这些时刻画到所有时间轴子图上。
    # 这样看局部窗口时，可以很直观地知道：
    # 1. 失锁是从哪一刻开始的
    # 2. 参考终点或重捕获点落在窗口里的什么位置
    if marker_times_s:
        time_axes = [
            yaw_axis,
            speed_axis,
            axes[1, 0],
            axes[1, 1],
            axes[2, 0],
            axes[2, 1],
        ]
        for marker_time_s, marker_label, marker_color in marker_times_s:
            for axis in time_axes:
                axis.axvline(
                    x=marker_time_s,
                    color=marker_color,
                    linestyle="--",
                    alpha=0.75,
                    linewidth=1.0,
                )

            yaw_axis.annotate(
                marker_label,
                xy=(marker_time_s, 1.01),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                color=marker_color,
                fontsize=9,
                weight="bold",
            )

    return figure
