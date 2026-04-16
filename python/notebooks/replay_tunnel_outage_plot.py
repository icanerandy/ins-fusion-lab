"""长 GNSS 失锁段 / 疑似隧道段 预测轨迹可视化脚本。

设计目标：
1. 自动从原始 GNSS useful 序列里找出一段“长时间 GNSS 无效、且车速较高”的窗口
2. 用当前最稳的组合导航配置，回放这段窗口内的预测轨迹
3. 在图上同时标出：
   - 进入失锁段前最后一个稳定 GNSS 点
   - 失锁期间的预测轨迹
   - 恢复边缘第一帧 GNSS 点
   - 第一段相对稳定恢复 GNSS 的起点
4. 直接给出“预测出口点”和不同出口参考点之间的距离

这里刻意把“恢复边缘第一帧”和“第一段稳定恢复”同时保留。
原因是当前真实日志已经表明：
1. 第一帧 useful=true 的 GNSS，未必就是真的稳定恢复
2. 如果只拿那一帧当出口真值，容易把边缘抖动误当成算法误差
3. 因此更稳妥的做法是同时报告两种距离，便于人工判断
"""

from __future__ import annotations

import json
import math
import os
import traceback
from dataclasses import dataclass
from pathlib import Path

# 这个脚本只负责离线落图，不需要 GUI 后端。
# 强制切到 Agg，可以避开本地环境里偶发的图形后端问题。
os.environ.setdefault("MPLBACKEND", "Agg")

from ins_fusion.analysis import (
    _configure_matplotlib_fonts,
    _prepare_matplotlib_cache_dir,
    run_log_files,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "tunnel_outage_plot"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


def _env_flag(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    return float(raw_value)


@dataclass
class RawGnssFix:
    line_number: int
    timestamp_ms: int
    useful: bool
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    speed_kmh: float
    course_deg: float
    hdop: float
    vdop: float
    satellites_used: int
    position_state: int
    north_m: float = 0.0
    east_m: float = 0.0
    down_m: float = 0.0


@dataclass
class GnssRun:
    useful: bool
    start_index: int
    end_index: int
    count: int
    start_ts: int
    end_ts: int
    duration_s: float
    avg_speed_kmh: float
    avg_hdop: float
    min_satellites: int
    max_satellites: int


@dataclass
class TunnelOutageSegment:
    entry_fix: RawGnssFix
    outage_run: GnssRun
    edge_recovery_fix: RawGnssFix
    stable_recovery_fix: RawGnssFix
    stable_recovery_run: GnssRun


def _parse_prefixed_json_line(line: str) -> dict | None:
    start = line.find("{")
    if start < 0:
        return None
    return json.loads(line[start:])


def load_raw_gnss_fixes(file_path: Path) -> list[RawGnssFix]:
    fixes: list[RawGnssFix] = []

    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        json_obj = _parse_prefixed_json_line(line)
        if json_obj is None:
            continue

        fixes.append(
            RawGnssFix(
                line_number=line_number,
                timestamp_ms=int(json_obj["j"]),
                useful=bool(json_obj["x"]),
                latitude_deg=float(json_obj.get("k", 0.0)),
                longitude_deg=float(json_obj.get("m", 0.0)),
                altitude_m=float(json_obj.get("o", 0.0)),
                speed_kmh=float(json_obj.get("w", 0.0)),
                course_deg=float(json_obj.get("v", 0.0)),
                hdop=float(json_obj.get("q", 0.0)),
                vdop=float(json_obj.get("r", 0.0)),
                satellites_used=int(json_obj.get("t", 0)),
                position_state=int(json_obj.get("positionState", 0)),
            )
        )

    if not fixes:
        raise RuntimeError("GNSS JSON 日志为空或解析失败")

    return fixes


def project_useful_fixes_to_local(fixes: list[RawGnssFix]) -> None:
    """按 C++ LocalFrameProjector 的口径，把 useful fix 投影到局部平面。"""

    earth_radius_m = 6378137.0
    ref_fix = next((fix for fix in fixes if fix.useful), None)
    if ref_fix is None:
        raise RuntimeError("找不到 useful=true 的 GNSS 初始参考点")

    ref_lat_rad = math.radians(ref_fix.latitude_deg)
    ref_lon_deg = ref_fix.longitude_deg
    ref_alt_m = ref_fix.altitude_m

    for fix in fixes:
        if not fix.useful:
            continue

        d_lat_rad = math.radians(fix.latitude_deg - ref_fix.latitude_deg)
        d_lon_rad = math.radians(fix.longitude_deg - ref_lon_deg)
        fix.north_m = d_lat_rad * earth_radius_m
        fix.east_m = d_lon_rad * earth_radius_m * math.cos(ref_lat_rad)
        fix.down_m = -(fix.altitude_m - ref_alt_m)


def build_gnss_runs(fixes: list[RawGnssFix]) -> list[GnssRun]:
    runs: list[GnssRun] = []
    start_index = 0

    while start_index < len(fixes):
        useful = fixes[start_index].useful
        end_index = start_index + 1
        while end_index < len(fixes) and fixes[end_index].useful == useful:
            end_index += 1

        run_fixes = fixes[start_index:end_index]
        duration_s = 0.0
        if len(run_fixes) > 1:
            duration_s = (run_fixes[-1].timestamp_ms - run_fixes[0].timestamp_ms) * 1e-3

        runs.append(
            GnssRun(
                useful=useful,
                start_index=start_index,
                end_index=end_index - 1,
                count=len(run_fixes),
                start_ts=run_fixes[0].timestamp_ms,
                end_ts=run_fixes[-1].timestamp_ms,
                duration_s=duration_s,
                avg_speed_kmh=sum(fix.speed_kmh for fix in run_fixes) / len(run_fixes),
                avg_hdop=sum(fix.hdop for fix in run_fixes) / len(run_fixes),
                min_satellites=min(fix.satellites_used for fix in run_fixes),
                max_satellites=max(fix.satellites_used for fix in run_fixes),
            )
        )

        start_index = end_index

    return runs


def select_tunnel_outage_segment(fixes: list[RawGnssFix], runs: list[GnssRun]) -> TunnelOutageSegment:
    """选择一段最像“高速行驶中长时间 GNSS 失锁”的窗口。"""

    candidate_runs: list[tuple[int, GnssRun]] = []
    for run_index, run in enumerate(runs):
        if run.useful:
            continue
        if run.avg_speed_kmh < 60.0:
            continue
        candidate_runs.append((run_index, run))

    if not candidate_runs:
        raise RuntimeError("找不到高速行驶中的长时间 useful=false GNSS 窗口")

    outage_run_index, outage_run = max(
        candidate_runs,
        key=lambda item: (item[1].duration_s, item[1].count),
    )

    if outage_run_index <= 0:
        raise RuntimeError("长失锁段前没有 useful=true 参考段")

    entry_fix = fixes[runs[outage_run_index - 1].end_index]

    # 恢复边缘第一帧： useful=false 长段后紧接着的第一条 useful=true。
    if outage_run_index + 1 >= len(runs) or not runs[outage_run_index + 1].useful:
        raise RuntimeError("长失锁段后没有 useful=true 恢复帧")
    edge_recovery_run = runs[outage_run_index + 1]
    edge_recovery_fix = fixes[edge_recovery_run.start_index]

    # 稳定恢复：从后往前找第一段“至少 3 帧 useful=true，且平均 HDOP 不太差”的段。
    stable_recovery_run = None
    for run in runs[outage_run_index + 1:]:
        if not run.useful:
            continue
        if run.count >= 3 and run.avg_hdop <= 3.0:
            stable_recovery_run = run
            break

    if stable_recovery_run is None:
        # 如果找不到更稳的段，退化成恢复边缘点所在段。
        stable_recovery_run = edge_recovery_run

    stable_recovery_fix = fixes[stable_recovery_run.start_index]

    return TunnelOutageSegment(
        entry_fix=entry_fix,
        outage_run=outage_run,
        edge_recovery_fix=edge_recovery_fix,
        stable_recovery_fix=stable_recovery_fix,
        stable_recovery_run=stable_recovery_run,
    )


def build_replay_config():
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = False
    config.enable_nhc = _env_flag("INS_FUSION_ENABLE_NHC", True)

    # 这张长失锁图应该尽量复用当前主链配置，
    # 否则图里看到的只是“旧基线能力”，不能代表现阶段真实效果。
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


def _distance_m(east_a: float, north_a: float, east_b: float, north_b: float) -> float:
    return math.hypot(east_a - east_b, north_a - north_b)


def generate_tunnel_plot() -> tuple[Path, Path]:
    fixes = load_raw_gnss_fixes(GNSS_JSON_LOG)
    project_useful_fixes_to_local(fixes)
    runs = build_gnss_runs(fixes)
    segment = select_tunnel_outage_segment(fixes, runs)

    print("[1/4] 解析原始 GNSS 并识别长失锁段...", flush=True)
    print(
        f"      入口 ts={segment.entry_fix.timestamp_ms}, "
        f"失锁持续 {segment.outage_run.duration_s:.1f} s, "
        f"边缘恢复 ts={segment.edge_recovery_fix.timestamp_ms}, "
        f"稳定恢复 ts={segment.stable_recovery_fix.timestamp_ms}",
        flush=True,
    )

    replay_config = build_replay_config()

    print("[2/4] 回放当前稳定配置...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, replay_config)
    steps = history.steps

    print("[3/4] 提取失锁段预测轨迹...", flush=True)
    edge_gnss_step_index = None
    for step_index, step in enumerate(steps):
        if (
            step.event_timestamp_ms == segment.edge_recovery_fix.timestamp_ms and
            step.event_kind.name == "GNSS_POSITION"
        ):
            edge_gnss_step_index = step_index
            break

    if edge_gnss_step_index is None:
        raise RuntimeError("找不到恢复边缘 GNSS 事件对应的回放行")

    predicted_exit_step_index = edge_gnss_step_index - 1
    if predicted_exit_step_index < 0:
        raise RuntimeError("找不到恢复边缘 GNSS 之前的预测状态行")
    predicted_exit_step = steps[predicted_exit_step_index]

    segment_points_e: list[float] = []
    segment_points_n: list[float] = []
    segment_points_time_s: list[float] = []
    for step_index, step in enumerate(steps):
        if step_index > predicted_exit_step_index:
            break
        if step.event_timestamp_ms < segment.entry_fix.timestamp_ms:
            continue

        segment_points_e.append(step.state.position_ned_m.y)
        segment_points_n.append(step.state.position_ned_m.x)
        segment_points_time_s.append(
            (step.event_timestamp_ms - segment.entry_fix.timestamp_ms) * 1e-3
        )

    if not segment_points_e:
        raise RuntimeError("隧道预测轨迹窗口为空")

    entry_e = segment.entry_fix.east_m
    entry_n = segment.entry_fix.north_m
    edge_e = segment.edge_recovery_fix.east_m
    edge_n = segment.edge_recovery_fix.north_m
    stable_e = segment.stable_recovery_fix.east_m
    stable_n = segment.stable_recovery_fix.north_m
    pred_exit_e = float(predicted_exit_step.state.position_ned_m.y)
    pred_exit_n = float(predicted_exit_step.state.position_ned_m.x)

    distance_to_edge_m = _distance_m(pred_exit_e, pred_exit_n, edge_e, edge_n)
    distance_to_stable_m = _distance_m(pred_exit_e, pred_exit_n, stable_e, stable_n)
    edge_to_stable_m = _distance_m(edge_e, edge_n, stable_e, stable_n)

    context_useful_fixes = [
        fix for fix in fixes
        if fix.useful and segment.entry_fix.timestamp_ms - 30_000 <= fix.timestamp_ms <= segment.stable_recovery_fix.timestamp_ms + 15_000
    ]

    # 出口局部放大时，左图只看“预测轨迹最后一小段”，
    # 右图只看“出口附近 GNSS 点簇”。
    #
    # 这样做的原因很实际：
    # 当前这段长失锁里，预测出口点和恢复后的 GNSS 相差已经有 4 km 量级。
    # 如果强行把它们塞进同一张局部放大图，尺度会被拉得很怪，反而看不出细节。
    prediction_tail_points: list[tuple[float, float]] = []
    for east_m, north_m, time_s in zip(segment_points_e, segment_points_n, segment_points_time_s):
        if time_s >= max(0.0, segment_points_time_s[-1] - 20.0):
            prediction_tail_points.append((east_m, north_m))

    exit_cluster_fixes = [
        fix for fix in fixes
        if fix.useful and segment.edge_recovery_fix.timestamp_ms - 5_000 <= fix.timestamp_ms <= segment.stable_recovery_fix.timestamp_ms + 8_000
    ]

    _prepare_matplotlib_cache_dir()
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    print("[4/4] 画图并写摘要...", flush=True)
    figure, axes = plt.subplots(2, 1, figsize=(12, 12), constrained_layout=True)

    track_ax = axes[0]
    if context_useful_fixes:
        track_ax.plot(
            [fix.east_m for fix in context_useful_fixes],
            [fix.north_m for fix in context_useful_fixes],
            color="#bdbdbd",
            linewidth=1.0,
            alpha=0.8,
            label="useful GNSS context",
        )

    track_ax.plot(
        segment_points_e,
        segment_points_n,
        color="#ff7f0e",
        linewidth=2.0,
        label="失锁段预测轨迹",
    )
    track_ax.scatter(entry_e, entry_n, c="#2ca02c", s=90, marker="o", label="入口前最后稳定 GNSS")
    track_ax.scatter(pred_exit_e, pred_exit_n, c="#1f77b4", s=100, marker="s", label="出口前最后预测点")
    track_ax.scatter(edge_e, edge_n, c="#d62728", s=120, marker="x", label="恢复边缘第一帧 GNSS")
    track_ax.scatter(stable_e, stable_n, c="#9467bd", s=100, marker="D", label="第一段稳定恢复 GNSS")

    track_ax.plot(
        [pred_exit_e, edge_e],
        [pred_exit_n, edge_n],
        linestyle="--",
        color="#d62728",
        alpha=0.7,
    )
    track_ax.plot(
        [pred_exit_e, stable_e],
        [pred_exit_n, stable_n],
        linestyle="--",
        color="#9467bd",
        alpha=0.7,
    )

    track_ax.annotate(
        f"{distance_to_edge_m:.1f} m",
        xy=((pred_exit_e + edge_e) * 0.5, (pred_exit_n + edge_n) * 0.5),
        xytext=(8, 8),
        textcoords="offset points",
        color="#d62728",
        fontsize=10,
        weight="bold",
    )
    track_ax.annotate(
        f"{distance_to_stable_m:.1f} m",
        xy=((pred_exit_e + stable_e) * 0.5, (pred_exit_n + stable_n) * 0.5),
        xytext=(8, -16),
        textcoords="offset points",
        color="#9467bd",
        fontsize=10,
        weight="bold",
    )

    track_ax.set_title("长 GNSS 失锁段预测轨迹与出口参考点")
    track_ax.set_xlabel("East [m]")
    track_ax.set_ylabel("North [m]")
    track_ax.grid(True, alpha=0.3)
    track_ax.axis("equal")
    track_ax.legend(loc="best")

    time_ax = axes[1]
    raw_gnss_times_s = [
        (fix.timestamp_ms - segment.entry_fix.timestamp_ms) * 1e-3
        for fix in fixes
        if segment.entry_fix.timestamp_ms - 5_000 <= fix.timestamp_ms <= segment.stable_recovery_fix.timestamp_ms + 5_000
    ]
    raw_gnss_useful = [
        1.0 if fix.useful else 0.0
        for fix in fixes
        if segment.entry_fix.timestamp_ms - 5_000 <= fix.timestamp_ms <= segment.stable_recovery_fix.timestamp_ms + 5_000
    ]
    raw_gnss_speed = [
        fix.speed_kmh
        for fix in fixes
        if segment.entry_fix.timestamp_ms - 5_000 <= fix.timestamp_ms <= segment.stable_recovery_fix.timestamp_ms + 5_000
    ]

    time_ax.step(raw_gnss_times_s, raw_gnss_useful, where="post", color="#2ca02c", label="GNSS useful")
    speed_ax = time_ax.twinx()
    speed_ax.plot(raw_gnss_times_s, raw_gnss_speed, color="#1f77b4", alpha=0.7, label="GNSS speed [km/h]")

    entry_time_s = 0.0
    edge_time_s = (segment.edge_recovery_fix.timestamp_ms - segment.entry_fix.timestamp_ms) * 1e-3
    stable_time_s = (segment.stable_recovery_fix.timestamp_ms - segment.entry_fix.timestamp_ms) * 1e-3

    for x_value, color, label in [
        (entry_time_s, "#2ca02c", "入口"),
        (edge_time_s, "#d62728", "边缘恢复"),
        (stable_time_s, "#9467bd", "稳定恢复"),
    ]:
        time_ax.axvline(x=x_value, color=color, linestyle="--", alpha=0.8)
        time_ax.annotate(
            label,
            xy=(x_value, 1.02),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            color=color,
            fontsize=10,
        )

    time_ax.set_title("原始 GNSS useful 状态与速度时间轴")
    time_ax.set_xlabel("Time Since Entry [s]")
    time_ax.set_ylabel("GNSS useful")
    speed_ax.set_ylabel("GNSS speed [km/h]")
    time_ax.set_ylim(-0.05, 1.15)
    time_ax.grid(True, alpha=0.3)

    time_handles, time_labels = time_ax.get_legend_handles_labels()
    speed_handles, speed_labels = speed_ax.get_legend_handles_labels()
    time_ax.legend(time_handles + speed_handles, time_labels + speed_labels, loc="best")

    image_path = OUTPUT_DIR / "tunnel_outage_prediction.png"
    figure.savefig(image_path, dpi=150)
    plt.close(figure)

    zoom_figure, zoom_axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)

    pred_zoom_ax = zoom_axes[0]
    if prediction_tail_points:
        pred_zoom_ax.plot(
            [item[0] for item in prediction_tail_points],
            [item[1] for item in prediction_tail_points],
            color="#ff7f0e",
            linewidth=2.0,
            label="出口前最后 20 s 预测轨迹",
        )
        pred_zoom_ax.scatter(
            prediction_tail_points[0][0],
            prediction_tail_points[0][1],
            c="#7f7f7f",
            s=60,
            marker="o",
            label="局部窗口起点",
        )
    pred_zoom_ax.scatter(
        pred_exit_e,
        pred_exit_n,
        c="#1f77b4",
        s=100,
        marker="s",
        label="出口前最后预测点",
    )
    pred_zoom_ax.set_title("出口前预测轨迹局部放大")
    pred_zoom_ax.set_xlabel("East [m]")
    pred_zoom_ax.set_ylabel("North [m]")
    pred_zoom_ax.grid(True, alpha=0.3)
    pred_zoom_ax.axis("equal")
    pred_zoom_ax.legend(loc="best")

    exit_zoom_ax = zoom_axes[1]
    if exit_cluster_fixes:
        exit_zoom_ax.plot(
            [fix.east_m for fix in exit_cluster_fixes],
            [fix.north_m for fix in exit_cluster_fixes],
            color="#bdbdbd",
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label="出口附近 useful GNSS",
        )
    exit_zoom_ax.scatter(
        edge_e,
        edge_n,
        c="#d62728",
        s=120,
        marker="x",
        label="边缘恢复第一帧",
    )
    exit_zoom_ax.scatter(
        stable_e,
        stable_n,
        c="#9467bd",
        s=100,
        marker="D",
        label="稳定恢复起点",
    )
    exit_zoom_ax.plot(
        [edge_e, stable_e],
        [edge_n, stable_n],
        linestyle="--",
        color="#9467bd",
        alpha=0.8,
    )
    exit_zoom_ax.annotate(
        f"{edge_to_stable_m:.1f} m",
        xy=((edge_e + stable_e) * 0.5, (edge_n + stable_n) * 0.5),
        xytext=(8, 8),
        textcoords="offset points",
        color="#9467bd",
        fontsize=10,
        weight="bold",
    )
    exit_zoom_ax.set_title("出口 GNSS 恢复点簇局部放大")
    exit_zoom_ax.set_xlabel("East [m]")
    exit_zoom_ax.set_ylabel("North [m]")
    exit_zoom_ax.grid(True, alpha=0.3)
    exit_zoom_ax.axis("equal")
    exit_zoom_ax.legend(loc="best")

    zoom_figure.suptitle(
        "出口局部放大：预测轨迹末段 与 GNSS 恢复点簇",
        fontsize=13,
    )
    zoom_image_path = OUTPUT_DIR / "tunnel_outage_exit_zoom.png"
    zoom_figure.savefig(zoom_image_path, dpi=150)
    plt.close(zoom_figure)

    report_lines = [
        "=== 长 GNSS 失锁段 / 疑似隧道段摘要 ===",
        f"- nhc_enabled: {replay_config.enable_nhc}",
        f"- gnss_course_yaw_only_enabled: {replay_config.filter.enable_gnss_course_yaw_only_update}",
        f"- nhc_outage_aware: {replay_config.filter.enable_nhc_outage_aware_gate}",
        f"- nhc_relax_lateral_when_gnss_available: {replay_config.filter.enable_nhc_relax_lateral_when_gnss_available}",
        f"- nhc_lateral_noise_scale_when_gnss_available: {replay_config.filter.nhc_lateral_noise_scale_when_gnss_available:.3f}",
        f"- lever_arm_m: ({replay_config.filter.vehicle_ref_to_imu_x_m:.3f}, {replay_config.filter.vehicle_ref_to_imu_y_m:.3f}, {replay_config.filter.vehicle_ref_to_imu_z_m:.3f})",
        f"- entry_timestamp_ms: {segment.entry_fix.timestamp_ms}",
        f"- outage_start_timestamp_ms: {segment.outage_run.start_ts}",
        f"- outage_end_timestamp_ms: {segment.outage_run.end_ts}",
        f"- outage_duration_s: {segment.outage_run.duration_s:.3f}",
        f"- outage_avg_speed_kmh: {segment.outage_run.avg_speed_kmh:.3f}",
        f"- edge_recovery_timestamp_ms: {segment.edge_recovery_fix.timestamp_ms}",
        f"- edge_recovery_hdop: {segment.edge_recovery_fix.hdop:.3f}",
        f"- edge_recovery_satellites: {segment.edge_recovery_fix.satellites_used}",
        f"- stable_recovery_timestamp_ms: {segment.stable_recovery_fix.timestamp_ms}",
        f"- stable_recovery_run_count: {segment.stable_recovery_run.count}",
        f"- stable_recovery_avg_hdop: {segment.stable_recovery_run.avg_hdop:.3f}",
        f"- predicted_exit_timestamp_ms: {predicted_exit_step.event_timestamp_ms}",
        f"- predicted_exit_to_edge_recovery_m: {distance_to_edge_m:.3f}",
        f"- predicted_exit_to_stable_recovery_m: {distance_to_stable_m:.3f}",
        f"- edge_to_stable_recovery_m: {edge_to_stable_m:.3f}",
        f"- predicted_exit_position_ne_m: ({pred_exit_n:.3f}, {pred_exit_e:.3f})",
        f"- edge_recovery_position_ne_m: ({edge_n:.3f}, {edge_e:.3f})",
        f"- stable_recovery_position_ne_m: ({stable_n:.3f}, {stable_e:.3f})",
        f"- image_path: {image_path}",
        f"- zoom_image_path: {zoom_image_path}",
    ]

    report_path = OUTPUT_DIR / "tunnel_outage_summary.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return image_path, report_path


def main() -> None:
    try:
        image_path, report_path = generate_tunnel_plot()
        print(f"已保存图片: {image_path}", flush=True)
        print(f"已保存摘要: {report_path}", flush=True)
    except Exception as error:  # pragma: no cover - 调试脚本优先保留完整 traceback
        print(f"脚本失败: {error}", flush=True)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
