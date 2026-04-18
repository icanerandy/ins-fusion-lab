"""当前离线验证常用的稳定回放配置。

这一层的目的很简单：
1. 把“现在主链默认跑哪套参数”集中到一个地方
2. 让不同 notebook / 脚本尽量少复制一大段配置代码
3. 需要临时扫参时，仍然允许用环境变量覆盖
"""

from __future__ import annotations

import math
import os

import ins_fusion_cpp as cpp


def env_flag(name: str, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    return float(raw_value)


def build_stable_replay_config(
    *,
    enable_progress_log: bool = False,
    progress_every_events: int = 50_000,
) -> cpp.ReplayRunnerConfig:
    """构建当前离线调试使用的稳定配置。

    这里的默认值对齐的是我们最近几轮已经验证过的工作点：
    - 3D nominal propagation
    - GNSS course 只做 yaw-only 伪航向更新
    - NHC 开启，但带 outage-aware / GNSS 在线放松策略
    - 不开启 tilt leveling / static tilt 这类仍在单独收敛的附加项
    """

    config = cpp.ReplayRunnerConfig()
    config.enable_progress_log = enable_progress_log
    config.progress_every_events = progress_every_events
    config.enable_nhc = env_flag("INS_FUSION_ENABLE_NHC", True)

    filter_config = config.filter
    filter_config.enable_full_3d_nominal_attitude = env_flag(
        "INS_FUSION_ENABLE_FULL_3D",
        True,
    )
    filter_config.enable_xy_gyro_tilt_propagation = env_flag(
        "INS_FUSION_ENABLE_XY_GYRO_TILT_PROPAGATION",
        False,
    )
    filter_config.enable_tilt_leveling = env_flag(
        "INS_FUSION_ENABLE_TILT_LEVELING",
        False,
    )
    filter_config.enable_forward_accel_propagation = env_flag(
        "INS_FUSION_ENABLE_FORWARD_ACCEL_PROPAGATION",
        filter_config.enable_forward_accel_propagation,
    )
    filter_config.forward_accel_propagation_max_wheel_age_s = env_float(
        "INS_FUSION_FORWARD_ACCEL_PROPAGATION_MAX_WHEEL_AGE_S",
        filter_config.forward_accel_propagation_max_wheel_age_s,
    )
    filter_config.forward_accel_propagation_min_speed_mps = env_float(
        "INS_FUSION_FORWARD_ACCEL_PROPAGATION_MIN_SPEED_MPS",
        filter_config.forward_accel_propagation_min_speed_mps,
    )
    filter_config.forward_accel_propagation_max_abs_accel_mps2 = env_float(
        "INS_FUSION_FORWARD_ACCEL_PROPAGATION_MAX_ABS_ACCEL_MPS2",
        filter_config.forward_accel_propagation_max_abs_accel_mps2,
    )
    filter_config.enable_static_tilt_update = env_flag(
        "INS_FUSION_ENABLE_STATIC_TILT_UPDATE",
        False,
    )
    filter_config.enable_static_gyro_bias_blend = env_flag(
        "INS_FUSION_ENABLE_STATIC_GYRO_BIAS_BLEND",
        False,
    )
    filter_config.enable_gnss_course_yaw_only_update = env_flag(
        "INS_FUSION_ENABLE_GNSS_COURSE_YAW_ONLY",
        True,
    )
    filter_config.wheel_reject_speed_mps = env_float(
        "INS_FUSION_WHEEL_REJECT_SPEED_MPS",
        filter_config.wheel_reject_speed_mps,
    )
    filter_config.enable_gnss_position_alignment_assist = env_flag(
        "INS_FUSION_ENABLE_GNSS_POSITION_ALIGNMENT_ASSIST",
        filter_config.enable_gnss_position_alignment_assist,
    )
    filter_config.gnss_position_alignment_innovation_threshold_m = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_INNOVATION_THRESHOLD_M",
        filter_config.gnss_position_alignment_innovation_threshold_m,
    )
    filter_config.gnss_position_alignment_velocity_nis_threshold = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_VELOCITY_NIS_THRESHOLD",
        filter_config.gnss_position_alignment_velocity_nis_threshold,
    )
    filter_config.gnss_position_alignment_course_nis_threshold = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_COURSE_NIS_THRESHOLD",
        filter_config.gnss_position_alignment_course_nis_threshold,
    )
    filter_config.gnss_position_alignment_min_consecutive_fixes = int(
        env_float(
            "INS_FUSION_GNSS_POSITION_ALIGNMENT_MIN_CONSECUTIVE_FIXES",
            float(filter_config.gnss_position_alignment_min_consecutive_fixes),
        )
    )
    filter_config.gnss_position_alignment_position_std_scale = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_POSITION_STD_SCALE",
        filter_config.gnss_position_alignment_position_std_scale,
    )
    filter_config.gnss_position_alignment_max_hdop = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_MAX_HDOP",
        filter_config.gnss_position_alignment_max_hdop,
    )
    filter_config.gnss_position_alignment_min_satellites = int(
        env_float(
            "INS_FUSION_GNSS_POSITION_ALIGNMENT_MIN_SATELLITES",
            float(filter_config.gnss_position_alignment_min_satellites),
        )
    )
    filter_config.enable_gnss_position_alignment_assist_without_course = env_flag(
        "INS_FUSION_ENABLE_GNSS_POSITION_ALIGNMENT_ASSIST_WITHOUT_COURSE",
        filter_config.enable_gnss_position_alignment_assist_without_course,
    )
    filter_config.gnss_position_alignment_without_course_min_speed_mps = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_WITHOUT_COURSE_MIN_SPEED_MPS",
        filter_config.gnss_position_alignment_without_course_min_speed_mps,
    )
    filter_config.gnss_position_alignment_without_course_max_speed_mps = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_WITHOUT_COURSE_MAX_SPEED_MPS",
        filter_config.gnss_position_alignment_without_course_max_speed_mps,
    )
    filter_config.gnss_position_alignment_without_course_min_consecutive_fixes = int(
        env_float(
            "INS_FUSION_GNSS_POSITION_ALIGNMENT_WITHOUT_COURSE_MIN_CONSECUTIVE_FIXES",
            float(filter_config.gnss_position_alignment_without_course_min_consecutive_fixes),
        )
    )
    filter_config.gnss_position_alignment_without_course_position_std_scale = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_WITHOUT_COURSE_POSITION_STD_SCALE",
        filter_config.gnss_position_alignment_without_course_position_std_scale,
    )
    filter_config.enable_gnss_position_alignment_assist_near_static = env_flag(
        "INS_FUSION_ENABLE_GNSS_POSITION_ALIGNMENT_ASSIST_NEAR_STATIC",
        filter_config.enable_gnss_position_alignment_assist_near_static,
    )
    filter_config.gnss_position_alignment_near_static_max_speed_mps = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_NEAR_STATIC_MAX_SPEED_MPS",
        filter_config.gnss_position_alignment_near_static_max_speed_mps,
    )
    filter_config.gnss_position_alignment_near_static_min_consecutive_fixes = int(
        env_float(
            "INS_FUSION_GNSS_POSITION_ALIGNMENT_NEAR_STATIC_MIN_CONSECUTIVE_FIXES",
            float(filter_config.gnss_position_alignment_near_static_min_consecutive_fixes),
        )
    )
    filter_config.gnss_position_alignment_near_static_position_std_scale = env_float(
        "INS_FUSION_GNSS_POSITION_ALIGNMENT_NEAR_STATIC_POSITION_STD_SCALE",
        filter_config.gnss_position_alignment_near_static_position_std_scale,
    )
    filter_config.enable_gnss_outage_entry_yaw_prelock = env_flag(
        "INS_FUSION_ENABLE_GNSS_OUTAGE_ENTRY_YAW_PRELOCK",
        filter_config.enable_gnss_outage_entry_yaw_prelock,
    )
    filter_config.gnss_outage_entry_yaw_prelock_min_consecutive_fixes = int(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MIN_CONSECUTIVE_FIXES",
            float(filter_config.gnss_outage_entry_yaw_prelock_min_consecutive_fixes),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_max_age_s = env_float(
        "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MAX_AGE_S",
        filter_config.gnss_outage_entry_yaw_prelock_max_age_s,
    )
    filter_config.gnss_outage_entry_yaw_prelock_std_rad = math.radians(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_STD_DEG",
            math.degrees(filter_config.gnss_outage_entry_yaw_prelock_std_rad),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_max_yaw_rate_radps = env_float(
        "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MAX_YAW_RATE_RADPS",
        filter_config.gnss_outage_entry_yaw_prelock_max_yaw_rate_radps,
    )
    filter_config.gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2 = env_float(
        "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MAX_LATERAL_ACCEL_MPS2",
        filter_config.gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2,
    )
    filter_config.gnss_outage_entry_yaw_prelock_max_course_delta_rad = math.radians(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MAX_COURSE_DELTA_DEG",
            math.degrees(filter_config.gnss_outage_entry_yaw_prelock_max_course_delta_rad),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_max_course_innovation_rad = math.radians(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_MAX_COURSE_INNOVATION_DEG",
            math.degrees(filter_config.gnss_outage_entry_yaw_prelock_max_course_innovation_rad),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad = math.radians(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_HARD_LOCK_MAX_YAW_ERROR_DEG",
            math.degrees(filter_config.gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad = math.radians(
        env_float(
            "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_BLEND_MAX_YAW_ERROR_DEG",
            math.degrees(filter_config.gnss_outage_entry_yaw_prelock_blend_max_yaw_error_rad),
        )
    )
    filter_config.gnss_outage_entry_yaw_prelock_blend_alpha = env_float(
        "INS_FUSION_GNSS_OUTAGE_ENTRY_YAW_PRELOCK_BLEND_ALPHA",
        filter_config.gnss_outage_entry_yaw_prelock_blend_alpha,
    )

    # 这组三轴安装角来自当前这套日志上的已知稳定工作点。
    filter_config.imu_to_vehicle_roll_rad = math.radians(
        env_float("INS_FUSION_IMU_TO_VEHICLE_ROLL_DEG", 179.87)
    )
    filter_config.imu_to_vehicle_pitch_rad = math.radians(
        env_float("INS_FUSION_IMU_TO_VEHICLE_PITCH_DEG", -24.82)
    )
    filter_config.imu_to_vehicle_yaw_rad = math.radians(
        env_float("INS_FUSION_IMU_TO_VEHICLE_YAW_DEG", -179.97)
    )
    filter_config.enable_yaw_mount_residual_state = env_flag(
        "INS_FUSION_ENABLE_YAW_MOUNT_RESIDUAL_STATE",
        filter_config.enable_yaw_mount_residual_state,
    )
    filter_config.initial_yaw_mount_residual_std_rad = math.radians(
        env_float(
            "INS_FUSION_INITIAL_YAW_MOUNT_RESIDUAL_STD_DEG",
            math.degrees(filter_config.initial_yaw_mount_residual_std_rad),
        )
    )
    filter_config.process_yaw_mount_residual_std_rad = math.radians(
        env_float(
            "INS_FUSION_PROCESS_YAW_MOUNT_RESIDUAL_STD_DEG",
            math.degrees(filter_config.process_yaw_mount_residual_std_rad),
        )
    )
    filter_config.max_abs_yaw_mount_residual_rad = math.radians(
        env_float(
            "INS_FUSION_MAX_ABS_YAW_MOUNT_RESIDUAL_DEG",
            math.degrees(filter_config.max_abs_yaw_mount_residual_rad),
        )
    )
    filter_config.preserve_yaw_mount_residual_on_gnss_reacquire_reset = env_flag(
        "INS_FUSION_PRESERVE_YAW_MOUNT_RESIDUAL_ON_REACQ_RESET",
        filter_config.preserve_yaw_mount_residual_on_gnss_reacquire_reset,
    )

    filter_config.enable_vehicle_reference_lever_arm_compensation = env_flag(
        "INS_FUSION_ENABLE_LEVER_ARM_COMPENSATION",
        filter_config.enable_vehicle_reference_lever_arm_compensation,
    )
    filter_config.vehicle_ref_to_imu_x_m = env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_X_M",
        filter_config.vehicle_ref_to_imu_x_m,
    )
    filter_config.vehicle_ref_to_imu_y_m = env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Y_M",
        filter_config.vehicle_ref_to_imu_y_m,
    )
    filter_config.vehicle_ref_to_imu_z_m = env_float(
        "INS_FUSION_VEHICLE_REF_TO_IMU_Z_M",
        filter_config.vehicle_ref_to_imu_z_m,
    )

    filter_config.enable_nhc_outage_aware_gate = env_flag(
        "INS_FUSION_ENABLE_NHC_OUTAGE_AWARE",
        filter_config.enable_nhc_outage_aware_gate,
    )
    filter_config.enable_nhc_relax_lateral_when_gnss_available = env_flag(
        "INS_FUSION_ENABLE_NHC_RELAX_LATERAL_WHEN_GNSS_AVAILABLE",
        filter_config.enable_nhc_relax_lateral_when_gnss_available,
    )
    filter_config.nhc_lateral_noise_scale_when_gnss_available = env_float(
        "INS_FUSION_NHC_LATERAL_NOISE_SCALE_WHEN_GNSS_AVAILABLE",
        filter_config.nhc_lateral_noise_scale_when_gnss_available,
    )
    filter_config.nhc_outage_initial_hold_s = env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_HOLD_S",
        filter_config.nhc_outage_initial_hold_s,
    )
    filter_config.nhc_outage_noise_ramp_s = env_float(
        "INS_FUSION_NHC_OUTAGE_NOISE_RAMP_S",
        filter_config.nhc_outage_noise_ramp_s,
    )
    filter_config.nhc_outage_initial_noise_scale = env_float(
        "INS_FUSION_NHC_OUTAGE_INITIAL_NOISE_SCALE",
        filter_config.nhc_outage_initial_noise_scale,
    )

    # 这些参数目前默认不启用，但保留环境变量入口，便于局部实验。
    filter_config.tilt_leveling_accel_abs_error_mps2 = env_float(
        "INS_FUSION_TILT_LEVELING_ACCEL_ABS_ERROR_MPS2",
        filter_config.tilt_leveling_accel_abs_error_mps2,
    )
    filter_config.tilt_leveling_longitudinal_accel_threshold_mps2 = env_float(
        "INS_FUSION_TILT_LEVELING_LONGITUDINAL_ACCEL_THRESHOLD_MPS2",
        filter_config.tilt_leveling_longitudinal_accel_threshold_mps2,
    )
    filter_config.tilt_leveling_lateral_accel_threshold_mps2 = env_float(
        "INS_FUSION_TILT_LEVELING_LATERAL_ACCEL_THRESHOLD_MPS2",
        filter_config.tilt_leveling_lateral_accel_threshold_mps2,
    )
    filter_config.tilt_leveling_gyro_abs_threshold_radps = env_float(
        "INS_FUSION_TILT_LEVELING_GYRO_ABS_THRESHOLD_RADPS",
        filter_config.tilt_leveling_gyro_abs_threshold_radps,
    )
    filter_config.tilt_leveling_time_constant_s = env_float(
        "INS_FUSION_TILT_LEVELING_TIME_CONSTANT_S",
        filter_config.tilt_leveling_time_constant_s,
    )
    filter_config.tilt_leveling_std_rad = math.radians(
        env_float(
            "INS_FUSION_TILT_LEVELING_STD_DEG",
            math.degrees(filter_config.tilt_leveling_std_rad),
        )
    )
    filter_config.tilt_leveling_nis_gate = env_float(
        "INS_FUSION_TILT_LEVELING_NIS_GATE",
        filter_config.tilt_leveling_nis_gate,
    )
    filter_config.enable_tilt_leveling_only_when_gnss_available = env_flag(
        "INS_FUSION_ENABLE_TILT_LEVELING_ONLY_WHEN_GNSS_AVAILABLE",
        filter_config.enable_tilt_leveling_only_when_gnss_available,
    )
    filter_config.static_gyro_bias_blend_alpha = env_float(
        "INS_FUSION_STATIC_GYRO_BIAS_BLEND_ALPHA",
        filter_config.static_gyro_bias_blend_alpha,
    )
    filter_config.static_tilt_std_rad = math.radians(
        env_float(
            "INS_FUSION_STATIC_TILT_STD_DEG",
            math.degrees(filter_config.static_tilt_std_rad),
        )
    )
    filter_config.static_tilt_nis_gate = env_float(
        "INS_FUSION_STATIC_TILT_NIS_GATE",
        filter_config.static_tilt_nis_gate,
    )
    filter_config.enable_static_tilt_hard_reset = env_flag(
        "INS_FUSION_ENABLE_STATIC_TILT_HARD_RESET",
        filter_config.enable_static_tilt_hard_reset,
    )
    filter_config.enable_gnss_recovery_confidence_release = env_flag(
        "INS_FUSION_ENABLE_GNSS_RECOVERY_CONFIDENCE_RELEASE",
        filter_config.enable_gnss_recovery_confidence_release,
    )
    filter_config.gnss_recovery_confidence_position_nis_threshold = env_float(
        "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_POSITION_NIS_THRESHOLD",
        filter_config.gnss_recovery_confidence_position_nis_threshold,
    )
    filter_config.gnss_recovery_confidence_velocity_nis_threshold = env_float(
        "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_VELOCITY_NIS_THRESHOLD",
        filter_config.gnss_recovery_confidence_velocity_nis_threshold,
    )
    filter_config.gnss_recovery_confidence_course_nis_threshold = env_float(
        "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_COURSE_NIS_THRESHOLD",
        filter_config.gnss_recovery_confidence_course_nis_threshold,
    )
    filter_config.gnss_recovery_confidence_max_hdop = env_float(
        "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_MAX_HDOP",
        filter_config.gnss_recovery_confidence_max_hdop,
    )
    filter_config.gnss_recovery_confidence_min_satellites = int(
        env_float(
            "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_MIN_SATELLITES",
            float(filter_config.gnss_recovery_confidence_min_satellites),
        )
    )
    filter_config.gnss_recovery_confidence_release_velocity_min_score = int(
        env_float(
            "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_RELEASE_VELOCITY_MIN_SCORE",
            float(filter_config.gnss_recovery_confidence_release_velocity_min_score),
        )
    )
    filter_config.gnss_recovery_confidence_release_course_min_score = int(
        env_float(
            "INS_FUSION_GNSS_RECOVERY_CONFIDENCE_RELEASE_COURSE_MIN_SCORE",
            float(filter_config.gnss_recovery_confidence_release_course_min_score),
        )
    )

    return config


def build_stable_realtime_fusion_config() -> cpp.RealtimeFusionConfig:
    """构建当前离线稳定主线对应的实时融合配置。"""

    replay_config = build_stable_replay_config(enable_progress_log=False)
    config = cpp.RealtimeFusionConfig()
    config.filter = replay_config.filter
    config.enable_gnss_position_update = replay_config.enable_gnss_position_update
    config.enable_wheel_speed_update = replay_config.enable_wheel_speed_update
    config.enable_nhc = replay_config.enable_nhc
    config.enable_static_constraint = replay_config.enable_static_constraint
    return config


def describe_replay_config(config: cpp.ReplayRunnerConfig) -> str:
    """输出一行适合终端打印的配置摘要。"""

    return (
        "full3d="
        f"{config.filter.enable_full_3d_nominal_attitude}, "
        f"xy_gyro_tilt={config.filter.enable_xy_gyro_tilt_propagation}, "
        f"nhc={config.enable_nhc}, "
        f"tilt={config.filter.enable_tilt_leveling}, "
        f"static_tilt={config.filter.enable_static_tilt_update}, "
        f"static_bias_blend={config.filter.enable_static_gyro_bias_blend}, "
        f"yaw_only_course={config.filter.enable_gnss_course_yaw_only_update}, "
        f"yaw_mount_state={config.filter.enable_yaw_mount_residual_state}, "
        f"wheel_reject_speed_mps={config.filter.wheel_reject_speed_mps:.2f}, "
        "imu_to_vehicle_deg="
        f"({math.degrees(config.filter.imu_to_vehicle_roll_rad):.2f}, "
        f"{math.degrees(config.filter.imu_to_vehicle_pitch_rad):.2f}, "
        f"{math.degrees(config.filter.imu_to_vehicle_yaw_rad):.2f}), "
        "lever_arm_m="
        f"({config.filter.vehicle_ref_to_imu_x_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_y_m:.2f}, "
        f"{config.filter.vehicle_ref_to_imu_z_m:.2f}), "
        "nhc_relax_lat_scale="
        f"{config.filter.nhc_lateral_noise_scale_when_gnss_available:.1f}"
    )
