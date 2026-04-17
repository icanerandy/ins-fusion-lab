"""基于导出包的 Streamlit 本地查看器。"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "replay_bundle_export"


def _read_summary(summary_path: Path) -> dict[str, str]:
    if not summary_path.exists():
        return {}

    summary: dict[str, str] = {}
    for raw_line in summary_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        if ": " not in line:
            continue
        key, value = line[2:].split(": ", 1)
        summary[key.strip()] = value.strip()
    return summary


def _safe_read_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def _metric_columns() -> dict[str, list[str]]:
    return {
        "轨迹 / 速度": [
            "time_s",
            "p_n",
            "p_e",
            "p_d",
            "yaw_rad",
            "forward_speed_mps",
            "lateral_speed_mps",
            "vertical_speed_mps",
        ],
        "GNSS 创新": [
            "time_s",
            "gnss_pos_innovation_norm",
            "gnss_pos_nis",
            "gnss_vel_innovation_norm",
            "gnss_vel_nis",
            "gnss_course_innovation_rad",
            "gnss_course_nis",
        ],
        "工况 / 策略": [
            "time_s",
            "ctx_gnss_outage_active",
            "ctx_static_candidate",
            "ctx_low_dynamic_tilt_candidate",
            "ctx_high_dynamic_turn",
            "policy_allow_nhc",
            "policy_allow_tilt_leveling",
            "policy_nhc_lateral_noise_scale",
            "policy_nhc_vertical_noise_scale",
        ],
    }


def _show_image_if_exists(image_path: Path, *, caption: str) -> None:
    if image_path.exists():
        st.image(str(image_path), caption=caption, use_container_width=True)
    else:
        st.info(f"未找到图片: {image_path.name}")


def main() -> None:
    st.set_page_config(page_title="Replay Bundle Viewer", layout="wide")
    st.title("Replay Bundle Viewer")

    default_dir = os.environ.get(
        "INS_FUSION_REPLAY_BUNDLE_DIR",
        str(DEFAULT_BUNDLE_DIR),
    )
    bundle_dir_text = st.sidebar.text_input("导出目录", value=default_dir)
    bundle_dir = Path(bundle_dir_text).expanduser()

    summary_path = bundle_dir / "summary.txt"
    fused_csv_path = bundle_dir / "fused_replay_dedup.csv"
    latlon_csv_path = bundle_dir / "fused_latlon.csv"

    summary = _read_summary(summary_path)
    fused_df = _safe_read_csv(fused_csv_path)
    latlon_df = _safe_read_csv(latlon_csv_path)

    st.sidebar.markdown("### 文件状态")
    st.sidebar.write(f"`summary.txt`: {'OK' if summary_path.exists() else 'missing'}")
    st.sidebar.write(f"`fused_replay_dedup.csv`: {'OK' if fused_csv_path.exists() else 'missing'}")
    st.sidebar.write(f"`fused_latlon.csv`: {'OK' if latlon_csv_path.exists() else 'missing'}")

    if not summary and fused_df.empty:
        st.error(f"导出目录无有效结果: {bundle_dir}")
        st.stop()

    st.subheader("摘要")
    if summary:
        metric_keys = [
            "dedup_row_count",
            "gnss_position_accept_count",
            "gnss_position_reject_count",
            "gnss_velocity_accept_count",
            "gnss_course_accept_count",
            "nhc_apply_count",
            "static_apply_count",
            "measurement_rejected_count",
            "total_elapsed_s",
        ]
        metric_columns = st.columns(3)
        for index, key in enumerate(metric_keys):
            if key not in summary:
                continue
            with metric_columns[index % 3]:
                st.metric(key, summary[key])

        with st.expander("完整摘要文本", expanded=False):
            st.text(summary_path.read_text(encoding="utf-8") if summary_path.exists() else "")
    else:
        st.info("未找到 summary.txt，仅展示 CSV 和图片")

    st.subheader("数据预览")
    if not fused_df.empty:
        st.write(f"去重后行数: {len(fused_df)}")

        category = st.selectbox(
            "预览列组",
            list(_metric_columns().keys()),
            index=0,
        )
        selected_columns = [
            column for column in _metric_columns()[category]
            if column in fused_df.columns
        ]
        st.dataframe(fused_df[selected_columns].head(200), use_container_width=True)

        st.subheader("快速曲线")
        available_numeric_columns = [
            column for column in [
                "p_n",
                "p_e",
                "yaw_rad",
                "forward_speed_mps",
                "lateral_speed_mps",
                "vertical_speed_mps",
                "gnss_pos_innovation_norm",
                "gnss_pos_nis",
                "gnss_vel_innovation_norm",
                "gnss_vel_nis",
                "wheel_nis",
                "nhc_nis",
            ]
            if column in fused_df.columns
        ]
        selected_plot_columns = st.multiselect(
            "选择要画的列",
            available_numeric_columns,
            default=available_numeric_columns[:3],
        )
        if selected_plot_columns:
            plot_df = fused_df[["time_s", *selected_plot_columns]].set_index("time_s")
            st.line_chart(plot_df, use_container_width=True)

    if not latlon_df.empty:
        with st.expander("lat/lon 预览", expanded=False):
            st.dataframe(latlon_df.head(200), use_container_width=True)

    st.subheader("基础图")
    image_columns = st.columns(2)
    with image_columns[0]:
        _show_image_if_exists(
            bundle_dir / "trajectory_overview.png",
            caption="trajectory_overview",
        )
        _show_image_if_exists(
            bundle_dir / "innovation_overview.png",
            caption="innovation_overview",
        )
    with image_columns[1]:
        _show_image_if_exists(
            bundle_dir / "heading_speed_overview.png",
            caption="heading_speed_overview",
        )
        _show_image_if_exists(
            bundle_dir / "mode_policy_overview.png",
            caption="mode_policy_overview",
        )


if __name__ == "__main__":
    main()
