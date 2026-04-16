"""固定安装角配置的摘要对比脚本。

目标：
1. 保留当前稳定的 yaw-only 基线
2. 快速比较 full-3d + 不同安装角配置的接受率与姿态极值
3. 先输出数值摘要，不默认生成大图，避免一次分析太重

使用方式：
PYTHONPATH=build_py/bindings:python MPLCONFIGDIR=$PWD/.mpl-cache MPLBACKEND=Agg \
  .venv/bin/python python/notebooks/replay_installation_compare.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from ins_fusion.analysis import run_log_files, summarize_history


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "installation_compare"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")


def build_config(
    *,
    enable_full_3d: bool,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
):
    import ins_fusion_cpp as cpp

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = True
    config.progress_every_events = 100_000
    config.filter.enable_full_3d_nominal_attitude = enable_full_3d
    config.filter.imu_to_vehicle_roll_rad = math.radians(roll_deg)
    config.filter.imu_to_vehicle_pitch_rad = math.radians(pitch_deg)
    config.filter.imu_to_vehicle_yaw_rad = math.radians(yaw_deg)
    return config


def format_accept_rate(summary: dict, key: str) -> str:
    attempted = summary["attempted_counts"][key]
    accepted = summary["accepted_counts"][key]
    if attempted <= 0:
        return "0/0 (0.00%)"
    return f"{accepted}/{attempted} ({accepted * 100.0 / attempted:.2f}%)"


def run_case(name: str, config) -> tuple[dict, str]:
    start_time = time.perf_counter()
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)
    summary = summarize_history(history, show_progress=True, progress_every_rows=100_000, top_k=3)
    elapsed_s = time.perf_counter() - start_time

    max_metrics = summary["max_metrics"]
    line = (
        f"{name}: "
        f"wheel={format_accept_rate(summary, 'wheel')}, "
        f"gnss_pos={format_accept_rate(summary, 'gnss_pos')}, "
        f"gnss_vel={format_accept_rate(summary, 'gnss_vel')}, "
        f"gnss_course={format_accept_rate(summary, 'gnss_course')}, "
        f"reacquire={summary['note_counters']['gnss_reacquire_reset']}, "
        f"max|roll|={math.degrees(max_metrics['roll_abs_rad']):.1f}deg, "
        f"max|pitch|={math.degrees(max_metrics['pitch_abs_rad']):.1f}deg, "
        f"max|v_lat|={max_metrics['lateral_speed_mps']:.2f}m/s, "
        f"max|v_vert|={max_metrics['vertical_speed_mps']:.2f}m/s, "
        f"elapsed={elapsed_s:.1f}s"
    )
    return summary, line


def main() -> None:
    # 这里先给最基础的三组：
    # 1. 稳定基线：yaw-only
    # 2. full-3d + identity：验证“不补安装角”会不会继续退化
    # 3. full-3d + 一个示例候选角：给后续手工扫参留模板
    #
    # 如果你已经通过前几秒静止数据大致判断出 IMU 方向，
    # 直接在这里继续加候选项即可。
    cases = [
        ("baseline_yaw_only", build_config(enable_full_3d=False)),
        ("full3d_identity", build_config(enable_full_3d=True)),
        ("full3d_example_pitch_neg90", build_config(enable_full_3d=True, pitch_deg=-90.0)),
    ]

    result_lines = []
    for name, config in cases:
        print(f"\n=== 运行 {name} ===", flush=True)
        summary, line = run_case(name, config)
        print(line, flush=True)
        result_lines.append(line)

        # 每个 case 额外记录一下 longest GNSS reject run，方便看是否明显失锁。
        reject_run = summary["longest_gnss_pos_reject_run"]
        result_lines.append(
            "  "
            f"longest_gnss_reject={reject_run['count']} "
            f"[{reject_run['start_time_s']:.1f}s, {reject_run['end_time_s']:.1f}s]"
        )

    output_path = OUTPUT_DIR / "compare_summary.txt"
    output_path.write_text("\n".join(result_lines) + "\n", encoding="utf-8")
    print(f"\n已保存: {output_path}", flush=True)


if __name__ == "__main__":
    main()
