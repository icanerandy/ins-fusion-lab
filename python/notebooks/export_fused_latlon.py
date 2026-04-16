"""导出融合后的经纬度轨迹。

输出格式按用户当前需求固定为：
lat,lon
lat,lon
...

设计选择：
1. 不直接输出每一条 ReplayStep，因为同一时间戳可能有 IMU / wheel / GNSS 多个事件
2. 对每个时间戳，只保留“该时刻最后一个融合状态”
3. 这样既避免重复点，也能保留这一时刻完成更新后的最终状态
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import ins_fusion_cpp as cpp
from ins_fusion.analysis import run_log_files
from ins_fusion.stable_replay_config import build_stable_replay_config, describe_replay_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WHEEL_SPEED_LOG = Path("/Users/icaner/Downloads/log/J2E_carspeed.txt")
IMU_LOG = Path("/Users/icaner/Downloads/log/J2E_engineGyroAccelInfo.txt")
GNSS_JSON_LOG = Path("/Users/icaner/Downloads/log/J2E_gnssInfoJson.txt")

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "fused_latlon_export"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "fused_latlon.txt"
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"

EARTH_RADIUS_M = 6378137.0


def _find_reference_fix(dataset: cpp.ReplayDataset):
    for fix in dataset.gnss_fixes:
        if fix.useful:
            return fix
    raise RuntimeError("找不到 useful=true 的 GNSS 参考点，无法反算经纬度")


def _ned_to_latlon(
    north_m: float,
    east_m: float,
    *,
    ref_lat_deg: float,
    ref_lon_deg: float,
) -> tuple[float, float]:
    ref_lat_rad = math.radians(ref_lat_deg)
    lat_deg = ref_lat_deg + math.degrees(north_m / EARTH_RADIUS_M)
    lon_deg = ref_lon_deg + math.degrees(east_m / (EARTH_RADIUS_M * math.cos(ref_lat_rad)))
    return lat_deg, lon_deg


def _iter_last_step_per_timestamp(history: cpp.ReplayHistory):
    last_step = None
    for step in history.steps:
        if last_step is None:
            last_step = step
            continue

        if step.event_timestamp_ms != last_step.event_timestamp_ms:
            yield last_step

        last_step = step

    if last_step is not None:
        yield last_step


def main() -> None:
    total_start = time.perf_counter()
    config = build_stable_replay_config(enable_progress_log=False)
    print(f"[config] {describe_replay_config(config)}", flush=True)

    print("[1/3] 加载数据集，获取经纬度参考点...", flush=True)
    dataset = cpp.load_replay_dataset(
        str(WHEEL_SPEED_LOG),
        str(IMU_LOG),
        str(GNSS_JSON_LOG),
        True,
    )
    ref_fix = _find_reference_fix(dataset)

    print("[2/3] 回放当前稳定配置...", flush=True)
    history = run_log_files(WHEEL_SPEED_LOG, IMU_LOG, GNSS_JSON_LOG, config)

    print("[3/3] 导出融合后的 lat,lon 文件...", flush=True)
    line_count = 0
    first_timestamp_ms = None
    last_timestamp_ms = None
    first_lat = 0.0
    first_lon = 0.0
    last_lat = 0.0
    last_lon = 0.0

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for step in _iter_last_step_per_timestamp(history):
            lat_deg, lon_deg = _ned_to_latlon(
                step.state.position_ned_m.x,
                step.state.position_ned_m.y,
                ref_lat_deg=ref_fix.latitude_deg,
                ref_lon_deg=ref_fix.longitude_deg,
            )
            output_file.write(f"{lat_deg:.9f},{lon_deg:.9f}\n")

            if line_count == 0:
                first_timestamp_ms = step.event_timestamp_ms
                first_lat = lat_deg
                first_lon = lon_deg

            last_timestamp_ms = step.event_timestamp_ms
            last_lat = lat_deg
            last_lon = lon_deg
            line_count += 1

    summary_lines = [
        "=== 融合轨迹导出摘要 ===",
        f"- config: {describe_replay_config(config)}",
        f"- output_path: {OUTPUT_PATH}",
        f"- point_count: {line_count}",
        f"- reference_lat_deg: {ref_fix.latitude_deg:.9f}",
        f"- reference_lon_deg: {ref_fix.longitude_deg:.9f}",
        f"- first_timestamp_ms: {first_timestamp_ms}",
        f"- last_timestamp_ms: {last_timestamp_ms}",
        f"- first_latlon: {first_lat:.9f},{first_lon:.9f}",
        f"- last_latlon: {last_lat:.9f},{last_lon:.9f}",
        f"- total_elapsed_s: {time.perf_counter() - total_start:.1f}",
    ]
    summary_text = "\n".join(summary_lines) + "\n"
    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")

    print(summary_text, flush=True)
    print(f"已保存导出文件: {OUTPUT_PATH}", flush=True)
    print(f"已保存摘要: {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
