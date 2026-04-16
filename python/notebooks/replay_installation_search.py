"""IMU 到车体系离散安装映射粗搜索脚本。

设计目标：
1. 不再手工猜 roll/pitch/yaw 的 90 度组合
2. 先利用起步静止窗口里的重力方向做“tilt 粗筛”
3. 再对少量候选跑完整日志回放，用真实接受率和重捕获次数排序

当前实现特意只搜“正交安装”的 24 个右手系候选。
这很适合大多数车载工程里“IMU 模块基本正着装，只是轴向对不上”的情况。
如果后续发现最优候选仍明显不够好，再继续做小角度精调更合理。
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ins_fusion.analysis import run_log_files, summarize_history


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "installation_search"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


@dataclass(frozen=True)
class RotationCandidate:
    roll_deg: int
    pitch_deg: int
    yaw_deg: int
    rotation: np.ndarray
    mapping_text: str


@dataclass
class StaticWindowStats:
    start_timestamp_ms: int
    end_timestamp_ms: int
    sample_count: int
    mean_accel_mps2: np.ndarray
    mean_gyro_radps: np.ndarray
    accel_norm_mps2: float


@dataclass
class CandidateStaticScore:
    candidate: RotationCandidate
    transformed_mean_accel_mps2: np.ndarray
    gravity_angle_deg: float
    horizontal_residual_mps2: float
    vertical_error_mps2: float
    score: float


@dataclass
class CandidateReplayScore:
    candidate: RotationCandidate
    static_score: CandidateStaticScore
    wheel_accept_rate: float
    gnss_pos_accept_rate: float
    gnss_vel_accept_rate: float
    gnss_course_accept_rate: float
    gnss_reacquire_count: int
    max_abs_roll_deg: float
    max_abs_pitch_deg: float
    max_lateral_speed_mps: float
    max_vertical_speed_mps: float
    score: float
    elapsed_s: float


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator * 100.0 / denominator


def _quaternion_from_rpy_deg(roll_deg: int, pitch_deg: int, yaw_deg: int) -> np.ndarray:
    roll_rad = math.radians(roll_deg)
    pitch_rad = math.radians(pitch_deg)
    yaw_rad = math.radians(yaw_deg)

    half_roll = 0.5 * roll_rad
    half_pitch = 0.5 * pitch_rad
    half_yaw = 0.5 * yaw_rad

    cr = math.cos(half_roll)
    sr = math.sin(half_roll)
    cp = math.cos(half_pitch)
    sp = math.sin(half_pitch)
    cy = math.cos(half_yaw)
    sy = math.sin(half_yaw)

    quat = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=float,
    )
    return quat / np.linalg.norm(quat)


def _rotation_matrix_from_quaternion(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.tolist()
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    return np.array(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=float,
    )


def _mapping_text_from_rotation(rotation: np.ndarray) -> str:
    axis_names = ["x", "y", "z"]
    rounded = np.rint(rotation).astype(int)
    mapping_parts = []
    for vehicle_axis_index, vehicle_axis_name in enumerate(axis_names):
        imu_axis_index = int(np.argmax(np.abs(rounded[vehicle_axis_index])))
        sign = "+" if rounded[vehicle_axis_index, imu_axis_index] >= 0 else "-"
        mapping_parts.append(f"{vehicle_axis_name}_veh={sign}{axis_names[imu_axis_index]}_imu")
    return ", ".join(mapping_parts)


def generate_right_angle_candidates() -> list[RotationCandidate]:
    unique_candidates: dict[tuple[int, ...], RotationCandidate] = {}
    for roll_deg, pitch_deg, yaw_deg in itertools.product((0, 90, 180, 270), repeat=3):
        quaternion = _quaternion_from_rpy_deg(roll_deg, pitch_deg, yaw_deg)
        rotation = _rotation_matrix_from_quaternion(quaternion)
        rounded = np.rint(rotation).astype(int)
        key = tuple(int(value) for value in rounded.reshape(-1))

        if abs(round(float(np.linalg.det(rotation)))) != 1:
            continue
        if key in unique_candidates:
            continue

        unique_candidates[key] = RotationCandidate(
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            rotation=rotation,
            mapping_text=_mapping_text_from_rotation(rotation),
        )
    return list(unique_candidates.values())


def load_initial_static_window(
    wheel_speed_log: Path,
    imu_log: Path,
    *,
    moving_speed_threshold_mps: float = 0.2,
    max_window_duration_s: float = 3.0,
    fallback_imu_samples: int = 100,
) -> StaticWindowStats:
    first_wheel_timestamp_ms: int | None = None
    static_end_timestamp_ms: int | None = None

    with wheel_speed_log.open("r", encoding="utf-8") as wheel_file:
        for line in wheel_file:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue

            timestamp_ms = int(parts[1])
            speed_mps = float(parts[2]) / 3.6
            if first_wheel_timestamp_ms is None:
                first_wheel_timestamp_ms = timestamp_ms
            if speed_mps > moving_speed_threshold_mps:
                break
            static_end_timestamp_ms = timestamp_ms

    if first_wheel_timestamp_ms is None:
        raise RuntimeError("wheel speed log is empty or invalid")

    if static_end_timestamp_ms is None:
        static_end_timestamp_ms = first_wheel_timestamp_ms + int(max_window_duration_s * 1000.0)
    else:
        static_end_timestamp_ms = min(
            static_end_timestamp_ms,
            first_wheel_timestamp_ms + int(max_window_duration_s * 1000.0),
        )

    accel_samples: list[np.ndarray] = []
    gyro_samples: list[np.ndarray] = []

    with imu_log.open("r", encoding="utf-8") as imu_file:
        for line in imu_file:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue

            timestamp_ms = int(parts[4])
            if timestamp_ms < first_wheel_timestamp_ms:
                continue
            if timestamp_ms > static_end_timestamp_ms:
                break

            gyro_samples.append(
                np.array(
                    [float(parts[1]), float(parts[2]), float(parts[3])],
                    dtype=float,
                )
            )
            accel_samples.append(
                np.array(
                    [float(parts[5]), float(parts[6]), float(parts[7])],
                    dtype=float,
                )
            )

    if not accel_samples:
        with imu_log.open("r", encoding="utf-8") as imu_file:
            for line in imu_file:
                parts = line.strip().split(",")
                if len(parts) < 8:
                    continue

                gyro_samples.append(
                    np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])],
                        dtype=float,
                    )
                )
                accel_samples.append(
                    np.array(
                        [float(parts[5]), float(parts[6]), float(parts[7])],
                        dtype=float,
                    )
                )
                if len(accel_samples) >= fallback_imu_samples:
                    break

        static_end_timestamp_ms = first_wheel_timestamp_ms

    mean_accel_mps2 = np.mean(np.stack(accel_samples, axis=0), axis=0)
    mean_gyro_radps = np.mean(np.stack(gyro_samples, axis=0), axis=0)
    accel_norm_mps2 = float(np.linalg.norm(mean_accel_mps2))

    return StaticWindowStats(
        start_timestamp_ms=first_wheel_timestamp_ms,
        end_timestamp_ms=static_end_timestamp_ms,
        sample_count=len(accel_samples),
        mean_accel_mps2=mean_accel_mps2,
        mean_gyro_radps=mean_gyro_radps,
        accel_norm_mps2=accel_norm_mps2,
    )


def score_candidate_by_static_window(
    candidate: RotationCandidate,
    static_window: StaticWindowStats,
) -> CandidateStaticScore:
    transformed_mean_accel_mps2 = candidate.rotation @ static_window.mean_accel_mps2
    accel_norm = float(np.linalg.norm(transformed_mean_accel_mps2))

    if accel_norm <= 1e-6:
        gravity_angle_deg = 180.0
    else:
        target_direction = np.array([0.0, 0.0, -1.0], dtype=float)
        candidate_direction = transformed_mean_accel_mps2 / accel_norm
        cos_angle = float(np.clip(np.dot(candidate_direction, target_direction), -1.0, 1.0))
        gravity_angle_deg = math.degrees(math.acos(cos_angle))

    horizontal_residual_mps2 = float(np.linalg.norm(transformed_mean_accel_mps2[:2]))
    vertical_error_mps2 = abs(transformed_mean_accel_mps2[2] + static_window.accel_norm_mps2)

    # 这里把“重力方向角误差”作为主项，再加少量水平/竖直残差。
    # 原因：
    # 1. 起步静止窗口里最可靠的信息就是 gravity 主轴落在哪
    # 2. yaw 在静止阶段本来就不可观，所以不应该试图在这一阶段把 yaw 也定死
    score = gravity_angle_deg + 0.1 * horizontal_residual_mps2 + 0.1 * vertical_error_mps2

    return CandidateStaticScore(
        candidate=candidate,
        transformed_mean_accel_mps2=transformed_mean_accel_mps2,
        gravity_angle_deg=gravity_angle_deg,
        horizontal_residual_mps2=horizontal_residual_mps2,
        vertical_error_mps2=vertical_error_mps2,
        score=score,
    )


def build_full3d_config(candidate: RotationCandidate):
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = False
    config.enable_nhc = False
    config.filter.enable_full_3d_nominal_attitude = True
    config.filter.imu_to_vehicle_roll_rad = math.radians(candidate.roll_deg)
    config.filter.imu_to_vehicle_pitch_rad = math.radians(candidate.pitch_deg)
    config.filter.imu_to_vehicle_yaw_rad = math.radians(candidate.yaw_deg)
    return config


def replay_score_from_summary(
    candidate: RotationCandidate,
    static_score: CandidateStaticScore,
    summary: dict,
    elapsed_s: float,
) -> CandidateReplayScore:
    attempted = summary["attempted_counts"]
    accepted = summary["accepted_counts"]
    max_metrics = summary["max_metrics"]

    wheel_accept_rate = _safe_rate(accepted["wheel"], attempted["wheel"])
    gnss_pos_accept_rate = _safe_rate(accepted["gnss_pos"], attempted["gnss_pos"])
    gnss_vel_accept_rate = _safe_rate(accepted["gnss_vel"], attempted["gnss_vel"])
    gnss_course_accept_rate = _safe_rate(accepted["gnss_course"], attempted["gnss_course"])
    gnss_reacquire_count = int(summary["note_counters"]["gnss_reacquire_reset"])
    max_abs_roll_deg = math.degrees(max_metrics["roll_abs_rad"])
    max_abs_pitch_deg = math.degrees(max_metrics["pitch_abs_rad"])
    max_lateral_speed_mps = max_metrics["lateral_speed_mps"]
    max_vertical_speed_mps = max_metrics["vertical_speed_mps"]

    # 排序分数以“GNSS 真正接得进去”为主。
    # 惩罚项主要用于挡掉那些虽然某一项接受率还行，但姿态已经明显翻掉的候选。
    score = (
        4.0 * gnss_pos_accept_rate +
        2.0 * gnss_vel_accept_rate +
        1.0 * gnss_course_accept_rate -
        8.0 * gnss_reacquire_count -
        0.8 * max_vertical_speed_mps -
        0.05 * max_abs_roll_deg -
        0.05 * max_abs_pitch_deg
    )

    return CandidateReplayScore(
        candidate=candidate,
        static_score=static_score,
        wheel_accept_rate=wheel_accept_rate,
        gnss_pos_accept_rate=gnss_pos_accept_rate,
        gnss_vel_accept_rate=gnss_vel_accept_rate,
        gnss_course_accept_rate=gnss_course_accept_rate,
        gnss_reacquire_count=gnss_reacquire_count,
        max_abs_roll_deg=max_abs_roll_deg,
        max_abs_pitch_deg=max_abs_pitch_deg,
        max_lateral_speed_mps=max_lateral_speed_mps,
        max_vertical_speed_mps=max_vertical_speed_mps,
        score=score,
        elapsed_s=elapsed_s,
    )


def format_static_window_report(static_window: StaticWindowStats) -> str:
    mean_accel_text = ", ".join(f"{value:.3f}" for value in static_window.mean_accel_mps2.tolist())
    mean_gyro_text = ", ".join(f"{value:.4f}" for value in static_window.mean_gyro_radps.tolist())
    return (
        "=== 初始静止窗口 ===\n"
        f"- start_timestamp_ms: {static_window.start_timestamp_ms}\n"
        f"- end_timestamp_ms: {static_window.end_timestamp_ms}\n"
        f"- sample_count: {static_window.sample_count}\n"
        f"- mean_accel_mps2: [{mean_accel_text}]\n"
        f"- accel_norm_mps2: {static_window.accel_norm_mps2:.3f}\n"
        f"- mean_gyro_radps: [{mean_gyro_text}]"
    )


def format_static_candidates_report(candidates: list[CandidateStaticScore]) -> str:
    lines = ["=== 静止重力粗筛 Top 候选 ==="]
    for index, item in enumerate(candidates, start=1):
        accel_text = ", ".join(f"{value:.3f}" for value in item.transformed_mean_accel_mps2.tolist())
        lines.append(
            f"{index}. rpy=({item.candidate.roll_deg},{item.candidate.pitch_deg},{item.candidate.yaw_deg}) deg, "
            f"mapping={item.candidate.mapping_text}, "
            f"gravity_angle={item.gravity_angle_deg:.2f} deg, "
            f"horizontal_residual={item.horizontal_residual_mps2:.3f}, "
            f"vertical_error={item.vertical_error_mps2:.3f}, "
            f"score={item.score:.3f}, "
            f"mean_accel_vehicle=[{accel_text}]"
        )
    return "\n".join(lines)


def format_replay_results_report(results: list[CandidateReplayScore]) -> str:
    lines = ["=== 完整回放排序 ==="]
    for index, item in enumerate(results, start=1):
        lines.append(
            f"{index}. score={item.score:.2f}, "
            f"rpy=({item.candidate.roll_deg},{item.candidate.pitch_deg},{item.candidate.yaw_deg}) deg, "
            f"mapping={item.candidate.mapping_text}, "
            f"gnss_pos={item.gnss_pos_accept_rate:.2f}%, "
            f"gnss_vel={item.gnss_vel_accept_rate:.2f}%, "
            f"gnss_course={item.gnss_course_accept_rate:.2f}%, "
            f"wheel={item.wheel_accept_rate:.2f}%, "
            f"reacquire={item.gnss_reacquire_count}, "
            f"max|roll|={item.max_abs_roll_deg:.1f} deg, "
            f"max|pitch|={item.max_abs_pitch_deg:.1f} deg, "
            f"max|v_lat|={item.max_lateral_speed_mps:.2f} m/s, "
            f"max|v_vert|={item.max_vertical_speed_mps:.2f} m/s, "
            f"static_gravity_angle={item.static_score.gravity_angle_deg:.2f} deg, "
            f"elapsed={item.elapsed_s:.1f} s"
        )
    return "\n".join(lines)


def run_baseline_summary() -> str:
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = False

    start_time = time.perf_counter()
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    summary = summarize_history(history, top_k=1)
    elapsed_s = time.perf_counter() - start_time

    attempted = summary["attempted_counts"]
    accepted = summary["accepted_counts"]
    max_metrics = summary["max_metrics"]
    return (
        "=== yaw-only 基线 ===\n"
        f"- gnss_pos_accept_rate: {_safe_rate(accepted['gnss_pos'], attempted['gnss_pos']):.2f}%\n"
        f"- gnss_vel_accept_rate: {_safe_rate(accepted['gnss_vel'], attempted['gnss_vel']):.2f}%\n"
        f"- gnss_course_accept_rate: {_safe_rate(accepted['gnss_course'], attempted['gnss_course']):.2f}%\n"
        f"- wheel_accept_rate: {_safe_rate(accepted['wheel'], attempted['wheel']):.2f}%\n"
        f"- gnss_reacquire_count: {summary['note_counters']['gnss_reacquire_reset']}\n"
        f"- max_abs_roll_deg: {math.degrees(max_metrics['roll_abs_rad']):.1f}\n"
        f"- max_abs_pitch_deg: {math.degrees(max_metrics['pitch_abs_rad']):.1f}\n"
        f"- max_vertical_speed_mps: {max_metrics['vertical_speed_mps']:.2f}\n"
        f"- elapsed_s: {elapsed_s:.1f}"
    )


def main() -> None:
    static_top_k = 8

    print("[1/4] 读取初始静止窗口...", flush=True)
    static_window = load_initial_static_window(WHEEL_SPEED_LOG, IMU_LOG)
    static_report = format_static_window_report(static_window)
    print(static_report, flush=True)

    print("[2/4] 枚举离散安装候选并做静止粗筛...", flush=True)
    candidates = generate_right_angle_candidates()
    static_scores = [
        score_candidate_by_static_window(candidate, static_window)
        for candidate in candidates
    ]
    static_scores.sort(key=lambda item: item.score)
    top_static_candidates = static_scores[:static_top_k]
    static_candidates_report = format_static_candidates_report(top_static_candidates)
    print(static_candidates_report, flush=True)

    print("[3/4] 运行 yaw-only 基线摘要...", flush=True)
    baseline_report = run_baseline_summary()
    print(baseline_report, flush=True)

    print("[4/4] 对粗筛候选跑完整回放...", flush=True)
    replay_results: list[CandidateReplayScore] = []
    for index, static_score in enumerate(top_static_candidates, start=1):
        candidate = static_score.candidate
        print(
            f"  - [{index}/{len(top_static_candidates)}] "
            f"rpy=({candidate.roll_deg},{candidate.pitch_deg},{candidate.yaw_deg}) deg, "
            f"{candidate.mapping_text}",
            flush=True,
        )
        start_time = time.perf_counter()
        history = run_log_files(
            WHEEL_SPEED_LOG,
            IMU_LOG,
            GNSS_JSON_LOG,
            build_full3d_config(candidate),
        )
        summary = summarize_history(history, top_k=1)
        replay_results.append(
            replay_score_from_summary(
                candidate=candidate,
                static_score=static_score,
                summary=summary,
                elapsed_s=time.perf_counter() - start_time,
            )
        )

    replay_results.sort(key=lambda item: item.score, reverse=True)
    replay_report = format_replay_results_report(replay_results)
    print(replay_report, flush=True)

    output_path = OUTPUT_DIR / "search_report.txt"
    output_path.write_text(
        "\n\n".join(
            [
                static_report,
                static_candidates_report,
                baseline_report,
                replay_report,
            ]
        ) + "\n",
        encoding="utf-8",
    )
    print(f"已保存: {output_path}", flush=True)


if __name__ == "__main__":
    main()
