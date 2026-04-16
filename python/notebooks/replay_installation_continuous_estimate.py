"""基于起步静止窗口估计连续安装角的离线脚本。

设计目标：
1. 适配“手机 / 平板用支架安装在车上”这种明显存在连续倾角的场景
2. 不再只搜 90 度正交安装关系
3. 先用静止重力方向估一个连续 tilt 外参
4. 再把估出来的外参直接喂回完整回放，快速验证是否比当前配置更合理

当前版本刻意只做“静止重力 + 固定外参”的连续估计，
还不去碰更难的动态 yaw 外参标定。
原因很务实：
1. 在当前 3D hold 主路径里，最紧迫的问题是 tilt 外参不准
2. 手机支架场景下，连续 pitch / roll 安装角往往比 yaw 更先出问题
3. 先把 tilt 拉回合理，再讨论更复杂的动态 yaw 标定更稳
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ins_fusion.analysis import run_log_files, summarize_history

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from replay_installation_search import (
    OUTPUT_DIR as SEARCH_OUTPUT_DIR,
    StaticWindowStats,
    format_static_window_report,
    generate_right_angle_candidates,
    load_initial_static_window,
    score_candidate_by_static_window,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "installation_continuous_estimate"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
YAW_SEARCH_PROGRESS_PATH = OUTPUT_DIR / "yaw_search_progress.txt"

WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


@dataclass
class ContinuousInstallationEstimate:
    coarse_roll_deg: float
    coarse_pitch_deg: float
    coarse_yaw_deg: float
    refined_roll_deg: float
    refined_pitch_deg: float
    refined_yaw_deg: float
    coarse_rotation: np.ndarray
    refined_rotation: np.ndarray
    coarse_mean_accel_vehicle_mps2: np.ndarray
    refined_mean_accel_vehicle_mps2: np.ndarray
    gravity_angle_deg: float
    horizontal_residual_mps2: float
    vertical_error_mps2: float


@dataclass
class ReplayEvaluation:
    name: str
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    enable_static_tilt: bool
    gnss_pos_accept_rate: float
    gnss_vel_accept_rate: float
    gnss_course_accept_rate: float
    wheel_accept_rate: float
    static_tilt_accept_rate: float
    gnss_reacquire_count: int
    max_abs_roll_deg: float
    max_abs_pitch_deg: float
    max_lateral_speed_mps: float
    max_vertical_speed_mps: float
    elapsed_s: float


@dataclass
class DynamicYawSearchResult:
    best_delta_yaw_deg: float
    coarse_evaluations: list[ReplayEvaluation]
    refine_evaluations: list[ReplayEvaluation]
    best_evaluation: ReplayEvaluation


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator * 100.0 / denominator


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("vector norm is too small")
    return vector / norm


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector.tolist()
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )


def _rotation_align_vector_to_target(
    source_vector: np.ndarray,
    target_vector: np.ndarray,
) -> np.ndarray:
    """返回把 source 旋到 target 的最小旋转矩阵。

    这里故意使用“最小旋转”：
    1. 它不会额外引入绕 target 轴的任意 yaw
    2. 很适合当前只想先修正连续 tilt 的需求
    """

    source_unit = _normalize_vector(source_vector)
    target_unit = _normalize_vector(target_vector)

    cross = np.cross(source_unit, target_unit)
    cross_norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(source_unit, target_unit), -1.0, 1.0))

    if cross_norm <= 1e-12:
        if dot > 0.0:
            return np.eye(3, dtype=float)

        # source 和 target 近似反向时，任选一个与 source 不平行的轴做 180 度旋转。
        helper = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(source_unit, helper))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=float)
        axis = _normalize_vector(np.cross(source_unit, helper))
        axis_skew = _skew(axis)
        return np.eye(3, dtype=float) + 2.0 * axis_skew @ axis_skew

    axis_skew = _skew(cross)
    return (
        np.eye(3, dtype=float) +
        axis_skew +
        axis_skew @ axis_skew * ((1.0 - dot) / (cross_norm * cross_norm))
    )


def _quaternion_from_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s

    quaternion = np.array([w, x, y, z], dtype=float)
    return quaternion / np.linalg.norm(quaternion)


def _rpy_deg_from_rotation_matrix(rotation: np.ndarray) -> tuple[float, float, float]:
    quaternion = _quaternion_from_rotation_matrix(rotation)
    w, x, y, z = quaternion.tolist()

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll_rad = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch_rad = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch_rad = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_rad = math.atan2(siny_cosp, cosy_cosp)

    return (
        math.degrees(roll_rad),
        math.degrees(pitch_rad),
        math.degrees(yaw_rad),
    )


def _format_vector(vector: np.ndarray) -> str:
    return ", ".join(f"{value:.3f}" for value in vector.tolist())


def _normalize_angle_deg(angle_deg: float) -> float:
    while angle_deg > 180.0:
        angle_deg -= 360.0
    while angle_deg <= -180.0:
        angle_deg += 360.0
    return angle_deg


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _rotation_matrix_z_deg(yaw_deg: float) -> np.ndarray:
    yaw_rad = math.radians(yaw_deg)
    cos_yaw = math.cos(yaw_rad)
    sin_yaw = math.sin(yaw_rad)
    return np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def estimate_continuous_installation_from_static_window(
    static_window: StaticWindowStats,
) -> ContinuousInstallationEstimate:
    coarse_candidates = generate_right_angle_candidates()
    coarse_scores = [
        score_candidate_by_static_window(candidate, static_window)
        for candidate in coarse_candidates
    ]
    coarse_scores.sort(key=lambda item: item.score)
    best_coarse = coarse_scores[0]

    target_accel_vehicle = np.array([0.0, 0.0, -static_window.accel_norm_mps2], dtype=float)
    tilt_refine_rotation = _rotation_align_vector_to_target(
        best_coarse.transformed_mean_accel_mps2,
        target_accel_vehicle,
    )
    refined_rotation = tilt_refine_rotation @ best_coarse.candidate.rotation
    refined_mean_accel_vehicle = refined_rotation @ static_window.mean_accel_mps2

    refined_norm = float(np.linalg.norm(refined_mean_accel_vehicle))
    target_direction = np.array([0.0, 0.0, -1.0], dtype=float)
    refined_direction = refined_mean_accel_vehicle / max(refined_norm, 1e-12)
    gravity_angle_deg = math.degrees(
        math.acos(float(np.clip(np.dot(refined_direction, target_direction), -1.0, 1.0)))
    )
    horizontal_residual_mps2 = float(np.linalg.norm(refined_mean_accel_vehicle[:2]))
    vertical_error_mps2 = abs(refined_mean_accel_vehicle[2] + static_window.accel_norm_mps2)

    refined_roll_deg, refined_pitch_deg, refined_yaw_deg = _rpy_deg_from_rotation_matrix(
        refined_rotation
    )

    return ContinuousInstallationEstimate(
        coarse_roll_deg=float(best_coarse.candidate.roll_deg),
        coarse_pitch_deg=float(best_coarse.candidate.pitch_deg),
        coarse_yaw_deg=float(best_coarse.candidate.yaw_deg),
        refined_roll_deg=refined_roll_deg,
        refined_pitch_deg=refined_pitch_deg,
        refined_yaw_deg=refined_yaw_deg,
        coarse_rotation=best_coarse.candidate.rotation,
        refined_rotation=refined_rotation,
        coarse_mean_accel_vehicle_mps2=best_coarse.transformed_mean_accel_mps2,
        refined_mean_accel_vehicle_mps2=refined_mean_accel_vehicle,
        gravity_angle_deg=gravity_angle_deg,
        horizontal_residual_mps2=horizontal_residual_mps2,
        vertical_error_mps2=vertical_error_mps2,
    )


def _build_replay_config(
    *,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    enable_static_tilt: bool,
):
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = False
    config.enable_nhc = False
    config.filter.enable_full_3d_nominal_attitude = True
    config.filter.enable_xy_gyro_tilt_propagation = False
    config.filter.enable_tilt_leveling = False
    config.filter.imu_to_vehicle_roll_rad = math.radians(roll_deg)
    config.filter.imu_to_vehicle_pitch_rad = math.radians(pitch_deg)
    config.filter.imu_to_vehicle_yaw_rad = math.radians(yaw_deg)
    config.filter.enable_static_tilt_update = enable_static_tilt
    return config


def evaluate_configuration(
    *,
    name: str,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    enable_static_tilt: bool,
) -> ReplayEvaluation:
    start_time = time.perf_counter()
    history = run_log_files(
        WHEEL_SPEED_LOG,
        IMU_LOG,
        GNSS_JSON_LOG,
        _build_replay_config(
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            enable_static_tilt=enable_static_tilt,
        ),
    )
    summary = summarize_history(history, top_k=3)
    elapsed_s = time.perf_counter() - start_time

    attempted = summary["attempted_counts"]
    accepted = summary["accepted_counts"]
    max_metrics = summary["max_metrics"]

    return ReplayEvaluation(
        name=name,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        enable_static_tilt=enable_static_tilt,
        gnss_pos_accept_rate=_safe_rate(accepted["gnss_pos"], attempted["gnss_pos"]),
        gnss_vel_accept_rate=_safe_rate(accepted["gnss_vel"], attempted["gnss_vel"]),
        gnss_course_accept_rate=_safe_rate(accepted["gnss_course"], attempted["gnss_course"]),
        wheel_accept_rate=_safe_rate(accepted["wheel"], attempted["wheel"]),
        static_tilt_accept_rate=_safe_rate(
            accepted["static_tilt"],
            attempted["static_tilt"],
        ),
        gnss_reacquire_count=int(summary["note_counters"]["gnss_reacquire_reset"]),
        max_abs_roll_deg=math.degrees(max_metrics["roll_abs_rad"]),
        max_abs_pitch_deg=math.degrees(max_metrics["pitch_abs_rad"]),
        max_lateral_speed_mps=max_metrics["lateral_speed_mps"],
        max_vertical_speed_mps=max_metrics["vertical_speed_mps"],
        elapsed_s=elapsed_s,
    )


def _replay_objective(evaluation: ReplayEvaluation) -> float:
    # 给动态 yaw 搜索用的离线排序指标。
    #
    # 思路：
    # 1. 量测能不能稳定接入仍然是主项
    # 2. GNSS 重捕获次数越少越好
    # 3. lateral / vertical 速度如果长期偏大，通常意味着 yaw 外参还不够对
    # 4. roll / pitch 极值保留轻惩罚，防止挑到姿态明显不合理的候选
    return (
        4.0 * evaluation.gnss_pos_accept_rate +
        2.0 * evaluation.gnss_vel_accept_rate +
        1.0 * evaluation.gnss_course_accept_rate +
        0.5 * evaluation.wheel_accept_rate -
        8.0 * evaluation.gnss_reacquire_count -
        0.50 * evaluation.max_lateral_speed_mps -
        0.70 * evaluation.max_vertical_speed_mps -
        0.05 * evaluation.max_abs_roll_deg -
        0.05 * evaluation.max_abs_pitch_deg
    )


def _format_evaluation_brief(evaluation: ReplayEvaluation) -> str:
    return (
        f"{evaluation.name}: "
        f"rpy=({evaluation.roll_deg:.2f}, {evaluation.pitch_deg:.2f}, {evaluation.yaw_deg:.2f}) deg, "
        f"score={_replay_objective(evaluation):.2f}, "
        f"gnss_pos={evaluation.gnss_pos_accept_rate:.2f}%, "
        f"gnss_vel={evaluation.gnss_vel_accept_rate:.2f}%, "
        f"gnss_course={evaluation.gnss_course_accept_rate:.2f}%, "
        f"wheel={evaluation.wheel_accept_rate:.2f}%, "
        f"reacquire={evaluation.gnss_reacquire_count}, "
        f"max|v_lat|={evaluation.max_lateral_speed_mps:.2f} m/s, "
        f"max|v_vert|={evaluation.max_vertical_speed_mps:.2f} m/s, "
        f"elapsed={evaluation.elapsed_s:.1f} s"
    )


def _write_yaw_search_progress(
    *,
    path: Path,
    coarse_evaluations: list[ReplayEvaluation],
    refine_evaluations: list[ReplayEvaluation],
) -> None:
    lines = [
        "=== 动态 yaw 搜索实时进度 ===",
        f"- coarse_done: {len(coarse_evaluations)}",
        f"- refine_done: {len(refine_evaluations)}",
        "",
        "Top coarse:",
    ]

    if coarse_evaluations:
        coarse_sorted = sorted(coarse_evaluations, key=_replay_objective, reverse=True)
        for item in coarse_sorted[:5]:
            lines.append(f"- {_format_evaluation_brief(item)}")
    else:
        lines.append("- 暂无 coarse 结果")

    lines.append("")
    lines.append("Top refine:")
    if refine_evaluations:
        refine_sorted = sorted(refine_evaluations, key=_replay_objective, reverse=True)
        for item in refine_sorted[:5]:
            lines.append(f"- {_format_evaluation_brief(item)}")
    else:
        lines.append("- 暂无 refine 结果")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_rotation(
    *,
    name: str,
    rotation: np.ndarray,
    enable_static_tilt: bool,
) -> ReplayEvaluation:
    roll_deg, pitch_deg, yaw_deg = _rpy_deg_from_rotation_matrix(rotation)
    return evaluate_configuration(
        name=name,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        enable_static_tilt=enable_static_tilt,
    )


def search_dynamic_yaw_offset(
    estimate: ContinuousInstallationEstimate,
    *,
    coarse_step_deg: float = 45.0,
    refine_half_window_deg: float = 20.0,
    refine_step_deg: float = 5.0,
    progress_output_path: Path | None = None,
) -> DynamicYawSearchResult:
    """固定住静态 tilt 外参后，搜索一个额外的 yaw 外参。

    这里没有继续走“用 gyro_z 和 GNSS course 直接对齐”的路线，
    因为对已经 tilt 对齐的安装矩阵来说，
    继续在车体 z 轴上做纯 yaw 旋转，并不会改变变换后的 z 轴角速度分量。
    因此当前采用更务实的工程策略：
    1. 固定静态连续 tilt 外参
    2. 对额外 yaw 外参做 1 维离线网格搜索
    3. 用完整回放里的 GNSS 接受率、重捕获次数和 lateral/vertical 速度排序
    """

    coarse_deltas_deg: list[float] = []
    coarse_value = -180.0
    while coarse_value < 180.0:
        coarse_deltas_deg.append(coarse_value)
        coarse_value += coarse_step_deg

    coarse_evaluations: list[ReplayEvaluation] = []
    total_coarse = len(coarse_deltas_deg)
    for index, delta_yaw_deg in enumerate(coarse_deltas_deg, start=1):
        print(
            f"[3/4][coarse {index}/{total_coarse}] 开始评估 delta_yaw={delta_yaw_deg:+.1f} deg",
            flush=True,
        )
        candidate_rotation = _rotation_matrix_z_deg(delta_yaw_deg) @ estimate.refined_rotation
        evaluation = _evaluate_rotation(
            name=f"yaw_search_coarse_{delta_yaw_deg:+.1f}deg",
            rotation=candidate_rotation,
            enable_static_tilt=False,
        )
        coarse_evaluations.append(evaluation)
        print(
            f"[3/4][coarse {index}/{total_coarse}] 完成: {_format_evaluation_brief(evaluation)}",
            flush=True,
        )
        if progress_output_path is not None:
            _write_yaw_search_progress(
                path=progress_output_path,
                coarse_evaluations=coarse_evaluations,
                refine_evaluations=[],
            )

    coarse_evaluations.sort(key=_replay_objective, reverse=True)
    best_coarse = coarse_evaluations[0]
    best_coarse_delta_yaw_deg = _normalize_angle_deg(
        best_coarse.yaw_deg - estimate.refined_yaw_deg
    )

    refine_deltas_deg: list[float] = []
    refine_value = best_coarse_delta_yaw_deg - refine_half_window_deg
    refine_end = best_coarse_delta_yaw_deg + refine_half_window_deg
    while refine_value <= refine_end + 1e-6:
        refine_deltas_deg.append(refine_value)
        refine_value += refine_step_deg

    refine_evaluations: list[ReplayEvaluation] = []
    total_refine = len(refine_deltas_deg)
    for index, delta_yaw_deg in enumerate(refine_deltas_deg, start=1):
        print(
            f"[3/4][refine {index}/{total_refine}] 开始评估 delta_yaw={delta_yaw_deg:+.1f} deg",
            flush=True,
        )
        candidate_rotation = _rotation_matrix_z_deg(delta_yaw_deg) @ estimate.refined_rotation
        evaluation = _evaluate_rotation(
            name=f"yaw_search_refine_{delta_yaw_deg:+.1f}deg",
            rotation=candidate_rotation,
            enable_static_tilt=False,
        )
        refine_evaluations.append(evaluation)
        print(
            f"[3/4][refine {index}/{total_refine}] 完成: {_format_evaluation_brief(evaluation)}",
            flush=True,
        )
        if progress_output_path is not None:
            _write_yaw_search_progress(
                path=progress_output_path,
                coarse_evaluations=coarse_evaluations,
                refine_evaluations=refine_evaluations,
            )

    refine_evaluations.sort(key=_replay_objective, reverse=True)
    best_refine = refine_evaluations[0]
    best_delta_yaw_deg = _normalize_angle_deg(best_refine.yaw_deg - estimate.refined_yaw_deg)

    return DynamicYawSearchResult(
        best_delta_yaw_deg=best_delta_yaw_deg,
        coarse_evaluations=coarse_evaluations,
        refine_evaluations=refine_evaluations,
        best_evaluation=best_refine,
    )


def format_installation_estimate_report(
    estimate: ContinuousInstallationEstimate,
) -> str:
    return (
        "=== 连续安装角估计 ===\n"
        f"- coarse_rpy_deg: ({estimate.coarse_roll_deg:.2f}, "
        f"{estimate.coarse_pitch_deg:.2f}, {estimate.coarse_yaw_deg:.2f})\n"
        f"- coarse_mean_accel_vehicle_mps2: [{_format_vector(estimate.coarse_mean_accel_vehicle_mps2)}]\n"
        f"- refined_rpy_deg: ({estimate.refined_roll_deg:.2f}, "
        f"{estimate.refined_pitch_deg:.2f}, {estimate.refined_yaw_deg:.2f})\n"
        f"- refined_mean_accel_vehicle_mps2: [{_format_vector(estimate.refined_mean_accel_vehicle_mps2)}]\n"
        f"- refined_gravity_angle_deg: {estimate.gravity_angle_deg:.3f}\n"
        f"- refined_horizontal_residual_mps2: {estimate.horizontal_residual_mps2:.3f}\n"
        f"- refined_vertical_error_mps2: {estimate.vertical_error_mps2:.3f}"
    )


def format_evaluation_report(evaluations: list[ReplayEvaluation]) -> str:
    lines = ["=== 回放对比 ==="]
    for item in evaluations:
        lines.append(
            f"- {item.name}: "
            f"rpy=({item.roll_deg:.2f}, {item.pitch_deg:.2f}, {item.yaw_deg:.2f}) deg, "
            f"static_tilt={item.enable_static_tilt}, "
            f"gnss_pos={item.gnss_pos_accept_rate:.2f}%, "
            f"gnss_vel={item.gnss_vel_accept_rate:.2f}%, "
            f"gnss_course={item.gnss_course_accept_rate:.2f}%, "
            f"wheel={item.wheel_accept_rate:.2f}%, "
            f"static_tilt_accept={item.static_tilt_accept_rate:.2f}%, "
            f"reacquire={item.gnss_reacquire_count}, "
            f"max|roll|={item.max_abs_roll_deg:.1f} deg, "
            f"max|pitch|={item.max_abs_pitch_deg:.1f} deg, "
            f"max|v_lat|={item.max_lateral_speed_mps:.2f} m/s, "
            f"max|v_vert|={item.max_vertical_speed_mps:.2f} m/s, "
            f"elapsed={item.elapsed_s:.1f} s"
        )
    return "\n".join(lines)


def format_dynamic_yaw_search_report(
    estimate: ContinuousInstallationEstimate,
    search_result: DynamicYawSearchResult,
) -> str:
    lines = [
        "=== 动态 yaw 外参搜索 ===",
        f"- base_refined_rpy_deg: ({estimate.refined_roll_deg:.2f}, "
        f"{estimate.refined_pitch_deg:.2f}, {estimate.refined_yaw_deg:.2f})",
        f"- best_delta_yaw_deg: {search_result.best_delta_yaw_deg:.2f}",
        f"- best_total_rpy_deg: ({search_result.best_evaluation.roll_deg:.2f}, "
        f"{search_result.best_evaluation.pitch_deg:.2f}, "
        f"{search_result.best_evaluation.yaw_deg:.2f})",
        f"- best_objective_score: {_replay_objective(search_result.best_evaluation):.2f}",
        "",
        "Top coarse candidates:",
    ]
    for item in search_result.coarse_evaluations[:5]:
        lines.append(
            f"- {item.name}: rpy=({item.roll_deg:.2f}, {item.pitch_deg:.2f}, {item.yaw_deg:.2f}) deg, "
            f"score={_replay_objective(item):.2f}, "
            f"gnss_pos={item.gnss_pos_accept_rate:.2f}%, "
            f"gnss_vel={item.gnss_vel_accept_rate:.2f}%, "
            f"gnss_course={item.gnss_course_accept_rate:.2f}%, "
            f"reacquire={item.gnss_reacquire_count}, "
            f"max|v_lat|={item.max_lateral_speed_mps:.2f}, "
            f"max|v_vert|={item.max_vertical_speed_mps:.2f}"
        )
    lines.append("")
    lines.append("Top refine candidates:")
    for item in search_result.refine_evaluations[:5]:
        lines.append(
            f"- {item.name}: rpy=({item.roll_deg:.2f}, {item.pitch_deg:.2f}, {item.yaw_deg:.2f}) deg, "
            f"score={_replay_objective(item):.2f}, "
            f"gnss_pos={item.gnss_pos_accept_rate:.2f}%, "
            f"gnss_vel={item.gnss_vel_accept_rate:.2f}%, "
            f"gnss_course={item.gnss_course_accept_rate:.2f}%, "
            f"reacquire={item.gnss_reacquire_count}, "
            f"max|v_lat|={item.max_lateral_speed_mps:.2f}, "
            f"max|v_vert|={item.max_vertical_speed_mps:.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    if YAW_SEARCH_PROGRESS_PATH.exists():
        YAW_SEARCH_PROGRESS_PATH.unlink()

    print("[1/4] 读取起步静止窗口...", flush=True)
    static_window = load_initial_static_window(WHEEL_SPEED_LOG, IMU_LOG)
    static_report = format_static_window_report(static_window)
    print(static_report, flush=True)

    print("[2/4] 估计连续安装角...", flush=True)
    estimate = estimate_continuous_installation_from_static_window(static_window)
    estimate_report = format_installation_estimate_report(estimate)
    print(estimate_report, flush=True)

    print("[3/4] 搜索动态 yaw 外参...", flush=True)
    coarse_step_deg = _env_float("INS_FUSION_YAW_SEARCH_COARSE_STEP_DEG", 45.0)
    refine_half_window_deg = _env_float("INS_FUSION_YAW_SEARCH_REFINE_HALF_WINDOW_DEG", 20.0)
    refine_step_deg = _env_float("INS_FUSION_YAW_SEARCH_REFINE_STEP_DEG", 5.0)
    print(
        "[3/4] 搜索参数: "
        f"coarse_step={coarse_step_deg:.1f} deg, "
        f"refine_half_window={refine_half_window_deg:.1f} deg, "
        f"refine_step={refine_step_deg:.1f} deg",
        flush=True,
    )
    yaw_search_result = search_dynamic_yaw_offset(
        estimate,
        coarse_step_deg=coarse_step_deg,
        refine_half_window_deg=refine_half_window_deg,
        refine_step_deg=refine_step_deg,
        progress_output_path=YAW_SEARCH_PROGRESS_PATH,
    )
    yaw_search_report = format_dynamic_yaw_search_report(estimate, yaw_search_result)
    print(yaw_search_report, flush=True)

    print("[4/4] 回放验证当前映射、连续 tilt 和动态 yaw 外参...", flush=True)
    evaluations = [
        evaluate_configuration(
            name="current_mapping_no_static_tilt",
            roll_deg=0.0,
            pitch_deg=90.0,
            yaw_deg=90.0,
            enable_static_tilt=False,
        ),
        evaluate_configuration(
            name="current_mapping_with_static_tilt",
            roll_deg=0.0,
            pitch_deg=90.0,
            yaw_deg=90.0,
            enable_static_tilt=True,
        ),
        evaluate_configuration(
            name="continuous_estimate_no_static_tilt",
            roll_deg=estimate.refined_roll_deg,
            pitch_deg=estimate.refined_pitch_deg,
            yaw_deg=estimate.refined_yaw_deg,
            enable_static_tilt=False,
        ),
        evaluate_configuration(
            name="continuous_estimate_with_static_tilt",
            roll_deg=estimate.refined_roll_deg,
            pitch_deg=estimate.refined_pitch_deg,
            yaw_deg=estimate.refined_yaw_deg,
            enable_static_tilt=True,
        ),
        evaluate_configuration(
            name="continuous_tilt_dynamic_yaw_no_static_tilt",
            roll_deg=yaw_search_result.best_evaluation.roll_deg,
            pitch_deg=yaw_search_result.best_evaluation.pitch_deg,
            yaw_deg=yaw_search_result.best_evaluation.yaw_deg,
            enable_static_tilt=False,
        ),
        evaluate_configuration(
            name="continuous_tilt_dynamic_yaw_with_static_tilt",
            roll_deg=yaw_search_result.best_evaluation.roll_deg,
            pitch_deg=yaw_search_result.best_evaluation.pitch_deg,
            yaw_deg=yaw_search_result.best_evaluation.yaw_deg,
            enable_static_tilt=True,
        ),
    ]
    evaluation_report = format_evaluation_report(evaluations)
    print(evaluation_report, flush=True)

    output_path = OUTPUT_DIR / "continuous_estimate_report.txt"
    output_path.write_text(
        "\n\n".join(
            [
                static_report,
                estimate_report,
                yaw_search_report,
                evaluation_report,
            ]
        ) + "\n",
        encoding="utf-8",
    )
    print(f"已保存: {output_path}", flush=True)
    print(f"离散搜索产物目录: {SEARCH_OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
