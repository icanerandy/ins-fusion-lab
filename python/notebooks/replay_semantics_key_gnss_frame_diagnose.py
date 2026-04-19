"""导出语义敏感窗口里关键 GNSS 帧的逐帧诊断表。

目标：
1. 不再只看“哪几帧在放大 / 回收分叉”
2. 直接把这些关键 GNSS 帧的前一行状态、当前量测、创新、NIS、以及本帧状态跳变并排导出
3. 回答一个更具体的问题：
   - 这帧更像是 position 在主拉，还是 velocity 在主拉，还是两者一起推

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_semantics_key_gnss_frame_diagnose.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
MPL_CACHE_DIR = PROJECT_ROOT / ".mpl-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from replay_semantics_sensitive_case_pretrace import (  # noqa: E402
    CASE_REFERENCE_TIMESTAMP_MS,
    CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
    CASE_START_TIMESTAMP_MS,
    GNSS_JSON_LOG,
    IMU_LOG,
    WHEEL_SPEED_LOG,
    _build_config,
    _build_window_dataframe,
    _compute_local_max_abs_yaw_rate,
    _merge_variants,
)
from ins_fusion.analysis import run_log_files  # noqa: E402
from ins_fusion.stable_replay_config import describe_replay_config  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "semantics_key_gnss_frame_diagnose"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_PRE_S = 60.0
WINDOW_POST_S = 5.0
EXPAND_TOP_K = 4
SHRINK_TOP_K = 3
DX_COMPONENTS = (
    "pos_n",
    "pos_e",
    "vel_n",
    "vel_e",
    "theta_z",
    "yaw_mount",
    "lever_x",
    "lever_y",
)


def _wrap_angle_rad(angle_rad: float) -> float:
    while angle_rad > math.pi:
        angle_rad -= 2.0 * math.pi
    while angle_rad < -math.pi:
        angle_rad += 2.0 * math.pi
    return angle_rad


def _rad_to_deg(angle_rad: float) -> float:
    return math.degrees(angle_rad)


def _delta_norm_2d(dx: float, dy: float) -> float:
    return math.hypot(dx, dy)


def _build_merged_dataframe() -> tuple[pd.DataFrame, str, str, float]:
    devdev_config = _build_config(velocity_vehicle_reference=False)
    devveh_config = _build_config(velocity_vehicle_reference=True)
    devdev_config_summary = describe_replay_config(devdev_config)
    devveh_config_summary = describe_replay_config(devveh_config)

    print(f"[config] dev/dev: {devdev_config_summary}", flush=True)
    print(f"[config] dev/veh: {devveh_config_summary}", flush=True)

    print("[1/3] 回放 dev/dev ...", flush=True)
    devdev_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, devdev_config)
    devdev_base_timestamp_ms = devdev_history.steps[0].event_timestamp_ms
    print("[2/3] 回放 dev/veh ...", flush=True)
    devveh_history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, devveh_config)
    devveh_base_timestamp_ms = devveh_history.steps[0].event_timestamp_ms

    start_time_s = (CASE_START_TIMESTAMP_MS - devdev_base_timestamp_ms) * 1e-3
    devdev_df = _build_window_dataframe(
        devdev_history,
        start_timestamp_ms=CASE_START_TIMESTAMP_MS,
        reference_timestamp_ms=CASE_REFERENCE_TIMESTAMP_MS,
        reference_window_end_timestamp_ms=CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
        lookback_s=WINDOW_PRE_S,
        post_s=WINDOW_POST_S,
        history_base_timestamp_ms=devdev_base_timestamp_ms,
    )
    devveh_df = _build_window_dataframe(
        devveh_history,
        start_timestamp_ms=CASE_START_TIMESTAMP_MS,
        reference_timestamp_ms=CASE_REFERENCE_TIMESTAMP_MS,
        reference_window_end_timestamp_ms=CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS,
        lookback_s=WINDOW_PRE_S,
        post_s=WINDOW_POST_S,
        history_base_timestamp_ms=devveh_base_timestamp_ms,
    )
    merged_df = _merge_variants(devdev_df, devveh_df)
    merged_df["local_abs_yaw_rate_max_200ms_radps"] = _compute_local_max_abs_yaw_rate(
        merged_df,
        half_window_s=0.2,
    )
    return merged_df, devdev_config_summary, devveh_config_summary, start_time_s


def _pick_key_rows(merged_df: pd.DataFrame, *, start_time_s: float) -> pd.DataFrame:
    pre_df = merged_df[merged_df["time_s"] < start_time_s].copy()
    pre_gnss_df = pre_df[
        (pre_df["event_kind"] == "GNSS_POSITION") &
        pre_df["gnss_pos_attempted_devdev"]
    ].copy()
    pre_gnss_df["p_diff_step_delta_m"] = pre_gnss_df["p_diff_norm_m"].diff()
    pre_gnss_df["yaw_diff_step_delta_deg"] = pre_gnss_df["yaw_diff_deg"].diff()

    expand_df = (
        pre_gnss_df.sort_values("p_diff_step_delta_m", ascending=False)
        .head(EXPAND_TOP_K)
        .copy()
    )
    expand_df["frame_role"] = "expand"
    expand_df["frame_rank"] = range(1, len(expand_df) + 1)

    shrink_df = (
        pre_gnss_df.sort_values("p_diff_step_delta_m", ascending=True)
        .head(SHRINK_TOP_K)
        .copy()
    )
    shrink_df["frame_role"] = "shrink"
    shrink_df["frame_rank"] = range(1, len(shrink_df) + 1)

    key_df = pd.concat([expand_df, shrink_df], axis=0, ignore_index=False)
    key_df = key_df.sort_values("time_s").copy()
    return key_df


def _rough_driver_hint(row: pd.Series) -> str:
    avg_pos_dx_norm = 0.5 * (
        float(row["gnss_pos_dx_norm_devdev"]) + float(row["gnss_pos_dx_norm_devveh"])
    )
    avg_vel_dx_norm = 0.5 * (
        float(row["gnss_vel_dx_norm_devdev"]) + float(row["gnss_vel_dx_norm_devveh"])
    )
    if avg_pos_dx_norm > avg_vel_dx_norm * 1.5:
        return "按分步 dx 看，更像 position 更新在主拉"
    if avg_vel_dx_norm > avg_pos_dx_norm * 1.5:
        return "按分步 dx 看，更像 velocity 更新在主拉"
    return "按分步 dx 看，更像 position / velocity 一起在推"


def _collect_variant_state(
    current_row: pd.Series,
    prev_row: pd.Series,
    *,
    prefix: str,
) -> dict[str, float | int | str]:
    yaw_curr_rad = float(current_row[f"yaw_rad_{prefix}"])
    yaw_prev_rad = float(prev_row[f"yaw_rad_{prefix}"])

    p_jump_n = float(current_row[f"p_n_{prefix}"] - prev_row[f"p_n_{prefix}"])
    p_jump_e = float(current_row[f"p_e_{prefix}"] - prev_row[f"p_e_{prefix}"])
    v_jump_n = float(current_row[f"v_n_{prefix}"] - prev_row[f"v_n_{prefix}"])
    v_jump_e = float(current_row[f"v_e_{prefix}"] - prev_row[f"v_e_{prefix}"])
    vref_jump_n = float(current_row[f"v_ref_n_{prefix}"] - prev_row[f"v_ref_n_{prefix}"])
    vref_jump_e = float(current_row[f"v_ref_e_{prefix}"] - prev_row[f"v_ref_e_{prefix}"])
    lever_jump_x = float(
        current_row[f"lever_arm_x_state_m_{prefix}"] - prev_row[f"lever_arm_x_state_m_{prefix}"]
    )
    lever_jump_y = float(
        current_row[f"lever_arm_y_state_m_{prefix}"] - prev_row[f"lever_arm_y_state_m_{prefix}"]
    )

    return {
        f"{prefix}_prev_event_kind": str(prev_row["event_kind"]),
        f"{prefix}_prev_timestamp_ms": int(prev_row["timestamp_ms"]),
        f"{prefix}_prev_time_s": float(prev_row["time_s"]),
        f"{prefix}_prev_p_n_m": float(prev_row[f"p_n_{prefix}"]),
        f"{prefix}_prev_p_e_m": float(prev_row[f"p_e_{prefix}"]),
        f"{prefix}_prev_v_n_mps": float(prev_row[f"v_n_{prefix}"]),
        f"{prefix}_prev_v_e_mps": float(prev_row[f"v_e_{prefix}"]),
        f"{prefix}_prev_yaw_deg": _rad_to_deg(yaw_prev_rad),
        f"{prefix}_prev_vref_n_mps": float(prev_row[f"v_ref_n_{prefix}"]),
        f"{prefix}_prev_vref_e_mps": float(prev_row[f"v_ref_e_{prefix}"]),
        f"{prefix}_prev_lever_x_m": float(prev_row[f"lever_arm_x_state_m_{prefix}"]),
        f"{prefix}_prev_lever_y_m": float(prev_row[f"lever_arm_y_state_m_{prefix}"]),
        f"{prefix}_curr_p_n_m": float(current_row[f"p_n_{prefix}"]),
        f"{prefix}_curr_p_e_m": float(current_row[f"p_e_{prefix}"]),
        f"{prefix}_curr_v_n_mps": float(current_row[f"v_n_{prefix}"]),
        f"{prefix}_curr_v_e_mps": float(current_row[f"v_e_{prefix}"]),
        f"{prefix}_curr_yaw_deg": _rad_to_deg(yaw_curr_rad),
        f"{prefix}_curr_vref_n_mps": float(current_row[f"v_ref_n_{prefix}"]),
        f"{prefix}_curr_vref_e_mps": float(current_row[f"v_ref_e_{prefix}"]),
        f"{prefix}_curr_lever_x_m": float(current_row[f"lever_arm_x_state_m_{prefix}"]),
        f"{prefix}_curr_lever_y_m": float(current_row[f"lever_arm_y_state_m_{prefix}"]),
        f"{prefix}_yaw_mount_state_deg": float(current_row[f"yaw_mount_state_deg_{prefix}"]),
        f"{prefix}_p_jump_n_m": p_jump_n,
        f"{prefix}_p_jump_e_m": p_jump_e,
        f"{prefix}_p_jump_norm_m": _delta_norm_2d(p_jump_n, p_jump_e),
        f"{prefix}_v_jump_n_mps": v_jump_n,
        f"{prefix}_v_jump_e_mps": v_jump_e,
        f"{prefix}_v_jump_norm_mps": _delta_norm_2d(v_jump_n, v_jump_e),
        f"{prefix}_vref_jump_n_mps": vref_jump_n,
        f"{prefix}_vref_jump_e_mps": vref_jump_e,
        f"{prefix}_vref_jump_norm_mps": _delta_norm_2d(vref_jump_n, vref_jump_e),
        f"{prefix}_yaw_jump_deg": _rad_to_deg(_wrap_angle_rad(yaw_curr_rad - yaw_prev_rad)),
        f"{prefix}_lever_jump_x_m": lever_jump_x,
        f"{prefix}_lever_jump_y_m": lever_jump_y,
        f"{prefix}_note": str(current_row[f"note_{prefix}"]),
    }


def _collect_key_frame_records(merged_df: pd.DataFrame, key_df: pd.DataFrame) -> pd.DataFrame:
    merged_df = merged_df.reset_index(drop=True)
    records: list[dict[str, float | int | str]] = []

    for _, key_row in key_df.iterrows():
        current_matches = merged_df[
            (merged_df["timestamp_ms"] == key_row["timestamp_ms"]) &
            (merged_df["event_kind"] == key_row["event_kind"])
        ]
        if current_matches.empty:
            continue
        current_index = int(current_matches.index[0])
        if current_index == 0:
            continue

        current_row = merged_df.iloc[current_index]
        prev_row = merged_df.iloc[current_index - 1]

        record: dict[str, float | int | str] = {
            "frame_id": f"{key_row['frame_role']}_{int(key_row['frame_rank']):02d}",
            "frame_role": str(key_row["frame_role"]),
            "frame_rank": int(key_row["frame_rank"]),
            "timestamp_ms": int(current_row["timestamp_ms"]),
            "time_s": float(current_row["time_s"]),
            "event_kind": str(current_row["event_kind"]),
            "dt_prev_ms": int(current_row["timestamp_ms"] - prev_row["timestamp_ms"]),
            "local_abs_yaw_rate_max_200ms_radps": float(
                current_row["local_abs_yaw_rate_max_200ms_radps"]
            ),
            "p_diff_norm_m": float(current_row["p_diff_norm_m"]),
            "yaw_diff_deg": float(current_row["yaw_diff_deg"]),
            "vref_diff_norm_mps": float(current_row["vref_diff_norm_mps"]),
            "lever_x_gap_m": float(current_row["lever_x_gap_m"]),
            "lever_y_gap_m": float(current_row["lever_y_gap_m"]),
            "p_diff_step_delta_m": float(key_row["p_diff_step_delta_m"]),
            "yaw_diff_step_delta_deg": float(key_row["yaw_diff_step_delta_deg"]),
            "driver_hint": _rough_driver_hint(current_row),
            "course_participated": bool(
                current_row["gnss_course_accepted_devdev"] or
                current_row["gnss_course_accepted_devveh"]
            ),
        }

        for prefix in ("devdev", "devveh"):
            record.update(_collect_variant_state(current_row, prev_row, prefix=prefix))
            for channel in ("pos", "vel"):
                for axis in ("n", "e", "d"):
                    record[f"{prefix}_gnss_{channel}_measured_{axis}"] = float(
                        current_row[f"gnss_{channel}_measured_{axis}_{prefix}"]
                    )
                    record[f"{prefix}_gnss_{channel}_predicted_{axis}"] = float(
                        current_row[f"gnss_{channel}_predicted_{axis}_{prefix}"]
                    )
                    record[f"{prefix}_gnss_{channel}_innovation_{axis}"] = float(
                        current_row[f"gnss_{channel}_innovation_{axis}_{prefix}"]
                    )
                record[f"{prefix}_gnss_{channel}_innovation_norm"] = float(
                    current_row[f"gnss_{channel}_innovation_norm_{prefix}"]
                )
                record[f"{prefix}_gnss_{channel}_nis"] = float(
                    current_row[f"gnss_{channel}_nis_{prefix}"]
                )
                record[f"{prefix}_gnss_{channel}_gate"] = float(
                    current_row[f"gnss_{channel}_gate_{prefix}"]
                )
                record[f"{prefix}_gnss_{channel}_accepted"] = bool(
                    current_row[f"gnss_{channel}_accepted_{prefix}"]
                )
            for measurement_prefix in ("gnss_pos_dx", "gnss_vel_dx"):
                record[f"{prefix}_{measurement_prefix}_norm"] = float(
                    current_row[f"{measurement_prefix}_norm_{prefix}"]
                )
                for component in DX_COMPONENTS:
                    record[f"{prefix}_{measurement_prefix}_{component}"] = float(
                        current_row[f"{measurement_prefix}_{component}_{prefix}"]
                    )
            record[f"{prefix}_gnss_course_measured_deg"] = _rad_to_deg(
                float(current_row[f"gnss_course_measured_rad_{prefix}"])
            )
            record[f"{prefix}_gnss_course_predicted_deg"] = _rad_to_deg(
                float(current_row[f"gnss_course_predicted_rad_{prefix}"])
            )
            record[f"{prefix}_gnss_course_innovation_deg"] = _rad_to_deg(
                float(current_row[f"gnss_course_innovation_rad_{prefix}"])
            )
            record[f"{prefix}_gnss_course_nis"] = float(
                current_row[f"gnss_course_nis_{prefix}"]
            )
            record[f"{prefix}_gnss_course_gate"] = float(
                current_row[f"gnss_course_gate_{prefix}"]
            )
            record[f"{prefix}_gnss_course_accepted"] = bool(
                current_row[f"gnss_course_accepted_{prefix}"]
            )

        record["gnss_pos_predicted_delta_n_m"] = (
            record["devveh_gnss_pos_predicted_n"] - record["devdev_gnss_pos_predicted_n"]
        )
        record["gnss_pos_predicted_delta_e_m"] = (
            record["devveh_gnss_pos_predicted_e"] - record["devdev_gnss_pos_predicted_e"]
        )
        record["gnss_vel_predicted_delta_n_mps"] = (
            record["devveh_gnss_vel_predicted_n"] - record["devdev_gnss_vel_predicted_n"]
        )
        record["gnss_vel_predicted_delta_e_mps"] = (
            record["devveh_gnss_vel_predicted_e"] - record["devdev_gnss_vel_predicted_e"]
        )
        record["gnss_pos_innovation_norm_delta_m"] = (
            record["devveh_gnss_pos_innovation_norm"] - record["devdev_gnss_pos_innovation_norm"]
        )
        record["gnss_vel_innovation_norm_delta_mps"] = (
            record["devveh_gnss_vel_innovation_norm"] - record["devdev_gnss_vel_innovation_norm"]
        )
        record["gnss_pos_nis_delta"] = (
            record["devveh_gnss_pos_nis"] - record["devdev_gnss_pos_nis"]
        )
        record["gnss_vel_nis_delta"] = (
            record["devveh_gnss_vel_nis"] - record["devdev_gnss_vel_nis"]
        )
        records.append(record)

    return pd.DataFrame(records)


def _format_variant_block(record: pd.Series, *, prefix: str) -> list[str]:
    return [
        f"- {prefix}:",
        "  "
        f"prev={record[f'{prefix}_prev_event_kind']}@{record[f'{prefix}_prev_time_s']:.3f}s, "
        f"dt_prev_ms={record['dt_prev_ms']}, "
        f"note={record[f'{prefix}_note']}",
        "  "
        f"state pre->post: p=({record[f'{prefix}_prev_p_n_m']:.4f}, {record[f'{prefix}_prev_p_e_m']:.4f})"
        f" -> ({record[f'{prefix}_curr_p_n_m']:.4f}, {record[f'{prefix}_curr_p_e_m']:.4f}), "
        f"v=({record[f'{prefix}_prev_v_n_mps']:.4f}, {record[f'{prefix}_prev_v_e_mps']:.4f})"
        f" -> ({record[f'{prefix}_curr_v_n_mps']:.4f}, {record[f'{prefix}_curr_v_e_mps']:.4f}), "
        f"yaw={record[f'{prefix}_prev_yaw_deg']:.4f} -> {record[f'{prefix}_curr_yaw_deg']:.4f} deg",
        "  "
        f"state jump: p_jump=({record[f'{prefix}_p_jump_n_m']:.4f}, {record[f'{prefix}_p_jump_e_m']:.4f})"
        f" norm={record[f'{prefix}_p_jump_norm_m']:.4f} m, "
        f"v_jump=({record[f'{prefix}_v_jump_n_mps']:.4f}, {record[f'{prefix}_v_jump_e_mps']:.4f})"
        f" norm={record[f'{prefix}_v_jump_norm_mps']:.4f} m/s, "
        f"yaw_jump={record[f'{prefix}_yaw_jump_deg']:.4f} deg",
        "  "
        f"vref jump=({record[f'{prefix}_vref_jump_n_mps']:.4f}, {record[f'{prefix}_vref_jump_e_mps']:.4f})"
        f" norm={record[f'{prefix}_vref_jump_norm_mps']:.4f} m/s, "
        f"lever jump=({record[f'{prefix}_lever_jump_x_m']:.4f}, {record[f'{prefix}_lever_jump_y_m']:.4f}) m, "
        f"yaw_mount={record[f'{prefix}_yaw_mount_state_deg']:.4f} deg",
        "  "
        f"gnss pos dx: norm={record[f'{prefix}_gnss_pos_dx_norm']:.6f}, "
        f"dp=({record[f'{prefix}_gnss_pos_dx_pos_n']:.4f}, {record[f'{prefix}_gnss_pos_dx_pos_e']:.4f}), "
        f"dv=({record[f'{prefix}_gnss_pos_dx_vel_n']:.4f}, {record[f'{prefix}_gnss_pos_dx_vel_e']:.4f}), "
        f"dtheta_z={record[f'{prefix}_gnss_pos_dx_theta_z']:.6f}, "
        f"dyaw_mount={record[f'{prefix}_gnss_pos_dx_yaw_mount']:.6f}, "
        f"dlever=({record[f'{prefix}_gnss_pos_dx_lever_x']:.6f}, {record[f'{prefix}_gnss_pos_dx_lever_y']:.6f})",
        "  "
        f"gnss vel dx: norm={record[f'{prefix}_gnss_vel_dx_norm']:.6f}, "
        f"dp=({record[f'{prefix}_gnss_vel_dx_pos_n']:.4f}, {record[f'{prefix}_gnss_vel_dx_pos_e']:.4f}), "
        f"dv=({record[f'{prefix}_gnss_vel_dx_vel_n']:.4f}, {record[f'{prefix}_gnss_vel_dx_vel_e']:.4f}), "
        f"dtheta_z={record[f'{prefix}_gnss_vel_dx_theta_z']:.6f}, "
        f"dyaw_mount={record[f'{prefix}_gnss_vel_dx_yaw_mount']:.6f}, "
        f"dlever=({record[f'{prefix}_gnss_vel_dx_lever_x']:.6f}, {record[f'{prefix}_gnss_vel_dx_lever_y']:.6f})",
        "  "
        f"gnss pos: pred=({record[f'{prefix}_gnss_pos_predicted_n']:.4f}, {record[f'{prefix}_gnss_pos_predicted_e']:.4f}), "
        f"meas=({record[f'{prefix}_gnss_pos_measured_n']:.4f}, {record[f'{prefix}_gnss_pos_measured_e']:.4f}), "
        f"innov=({record[f'{prefix}_gnss_pos_innovation_n']:.4f}, {record[f'{prefix}_gnss_pos_innovation_e']:.4f})"
        f" norm={record[f'{prefix}_gnss_pos_innovation_norm']:.4f}, "
        f"NIS={record[f'{prefix}_gnss_pos_nis']:.6f}",
        "  "
        f"gnss vel: pred=({record[f'{prefix}_gnss_vel_predicted_n']:.4f}, {record[f'{prefix}_gnss_vel_predicted_e']:.4f}), "
        f"meas=({record[f'{prefix}_gnss_vel_measured_n']:.4f}, {record[f'{prefix}_gnss_vel_measured_e']:.4f}), "
        f"innov=({record[f'{prefix}_gnss_vel_innovation_n']:.4f}, {record[f'{prefix}_gnss_vel_innovation_e']:.4f})"
        f" norm={record[f'{prefix}_gnss_vel_innovation_norm']:.4f}, "
        f"NIS={record[f'{prefix}_gnss_vel_nis']:.6f}",
        "  "
        f"gnss course: pred={record[f'{prefix}_gnss_course_predicted_deg']:.4f} deg, "
        f"meas={record[f'{prefix}_gnss_course_measured_deg']:.4f} deg, "
        f"innov={record[f'{prefix}_gnss_course_innovation_deg']:.4f} deg, "
        f"NIS={record[f'{prefix}_gnss_course_nis']:.6f}, "
        f"accepted={int(bool(record[f'{prefix}_gnss_course_accepted']))}",
    ]


def _write_summary(
    key_records_df: pd.DataFrame,
    *,
    devdev_config_summary: str,
    devveh_config_summary: str,
    output_path: Path,
) -> None:
    lines: list[str] = [
        "=== 关键 GNSS 帧逐帧诊断摘要 ===",
        f"- start_timestamp_ms: {CASE_START_TIMESTAMP_MS}",
        f"- reference_timestamp_ms: {CASE_REFERENCE_TIMESTAMP_MS}",
        f"- reference_window_end_timestamp_ms: {CASE_REFERENCE_WINDOW_END_TIMESTAMP_MS}",
        f"- devdev_config: {devdev_config_summary}",
        f"- devveh_config: {devveh_config_summary}",
        f"- frame_count: {len(key_records_df)}",
        "",
        "=== 关键帧列表 ===",
    ]
    for _, record in key_records_df.iterrows():
        lines.append(
            "- "
            f"{record['frame_id']}: t={record['time_s']:.3f}s, "
            f"ts={int(record['timestamp_ms'])}, "
            f"role={record['frame_role']}, "
            f"local|yaw_rate|max={record['local_abs_yaw_rate_max_200ms_radps']:.4f}, "
            f"p_step_delta={record['p_diff_step_delta_m']:.4f}m, "
            f"yaw_step_delta={record['yaw_diff_step_delta_deg']:.4f}deg, "
            f"driver_hint={record['driver_hint']}"
        )

    lines.append("")
    lines.append("=== 逐帧剖面 ===")
    for _, record in key_records_df.iterrows():
        lines.append("")
        lines.append(
            f"[{record['frame_id']}] t={record['time_s']:.3f}s, ts={int(record['timestamp_ms'])}"
        )
        lines.append(
            "- "
            f"当前分叉: p_diff={record['p_diff_norm_m']:.4f}m, "
            f"yaw_diff={record['yaw_diff_deg']:.4f}deg, "
            f"vref_diff={record['vref_diff_norm_mps']:.4f}m/s, "
            f"lever_gap=({record['lever_x_gap_m']:.4f}, {record['lever_y_gap_m']:.4f})m"
        )
        lines.append(
            "- "
            f"跨语义预测差: pos_pred_delta=({record['gnss_pos_predicted_delta_n_m']:.4f}, "
            f"{record['gnss_pos_predicted_delta_e_m']:.4f})m, "
            f"vel_pred_delta=({record['gnss_vel_predicted_delta_n_mps']:.4f}, "
            f"{record['gnss_vel_predicted_delta_e_mps']:.4f})m/s"
        )
        lines.append(
            "- "
            f"跨语义创新差: pos_innov_norm_delta={record['gnss_pos_innovation_norm_delta_m']:.4f}m, "
            f"vel_innov_norm_delta={record['gnss_vel_innovation_norm_delta_mps']:.4f}m/s, "
            f"pos_nis_delta={record['gnss_pos_nis_delta']:.6f}, "
            f"vel_nis_delta={record['gnss_vel_nis_delta']:.6f}"
        )
        lines.append(
            "- "
            f"分步 dx 量级: pos_dx(dev/dev,dev/veh)=({record['devdev_gnss_pos_dx_norm']:.6f}, "
            f"{record['devveh_gnss_pos_dx_norm']:.6f}), "
            f"vel_dx(dev/dev,dev/veh)=({record['devdev_gnss_vel_dx_norm']:.6f}, "
            f"{record['devveh_gnss_vel_dx_norm']:.6f})"
        )
        lines.append(
            "- "
            f"course_participated={int(bool(record['course_participated']))}, "
            f"粗看结论={record['driver_hint']}"
        )
        lines.extend(_format_variant_block(record, prefix="devdev"))
        lines.extend(_format_variant_block(record, prefix="devveh"))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    total_start = time.perf_counter()
    merged_df, devdev_config_summary, devveh_config_summary, start_time_s = (
        _build_merged_dataframe()
    )
    key_df = _pick_key_rows(merged_df, start_time_s=start_time_s)
    key_records_df = _collect_key_frame_records(merged_df, key_df)

    csv_path = OUTPUT_DIR / "sensitive_case_key_gnss_frames.csv"
    summary_path = OUTPUT_DIR / "summary.txt"
    key_records_df.to_csv(csv_path, index=False)
    _write_summary(
        key_records_df,
        devdev_config_summary=devdev_config_summary,
        devveh_config_summary=devveh_config_summary,
        output_path=summary_path,
    )

    elapsed_s = time.perf_counter() - total_start
    print("=== key gnss frame diagnose ===", flush=True)
    print(f"- csv_path: {csv_path}", flush=True)
    print(f"- summary_path: {summary_path}", flush=True)
    print(f"- frame_count: {len(key_records_df)}", flush=True)
    print(f"- elapsed_s: {elapsed_s:.2f}", flush=True)


if __name__ == "__main__":
    main()
