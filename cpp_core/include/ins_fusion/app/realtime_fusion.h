#pragma once

#include "ins_fusion/nav/vehicle_eskf_3d.h"

namespace ins_fusion::app {

struct RealtimeFusionConfig {
    nav::VehicleEskf3DConfig filter{};
    bool enable_gnss_position_update{true};
    bool enable_wheel_speed_update{true};
    bool enable_nhc{true};
    bool enable_static_constraint{true};

    // 是否启用“安装角 yaw 小残差在线估计”的第一阶段实验逻辑，默认 false。
    //
    // 当前阶段只做：
    // 1. 在线估计一个很小的 yaw 残差参数
    // 2. 通过 RealtimeFusion 输出给上层
    // 3. 暂时不把它直接反馈回主滤波器
    //
    // 这样做的原因很务实：
    // - 先验证它是否稳定、是否真的有信息量
    // - 再决定要不要把它耦回主链
    bool enable_yaw_mount_residual_estimator{false};

    // 参与在线估计所需的最低车速，默认 8 m/s。
    double yaw_mount_residual_estimator_min_speed_mps{8.0};

    // 参与在线估计所允许的最大绝对 yaw rate，默认 0.03 rad/s。
    double yaw_mount_residual_estimator_max_abs_yaw_rate_radps{0.03};

    // 参与在线估计所允许的最大绝对横向加速度，默认 0.30 m/s^2。
    double yaw_mount_residual_estimator_max_abs_lateral_accel_mps2{0.30};

    // 参与在线估计所允许的最大绝对 course 创新，默认 5 deg。
    double yaw_mount_residual_estimator_max_abs_course_innovation_rad{
        5.0 * 3.14159265358979323846 / 180.0
    };

    // wheel 与 GNSS speed 的最大允许差值，默认 1.5 m/s。
    double yaw_mount_residual_estimator_max_speed_diff_mps{1.5};

    // 更新系数，默认 0.05。
    double yaw_mount_residual_estimator_alpha{0.05};

    // 认为残差估计“开始可信”所需的最少连续命中数，默认 5。
    int yaw_mount_residual_estimator_min_consecutive_hits{5};

    // 允许的最大绝对残差估计值，默认 10 deg。
    double yaw_mount_residual_estimator_max_abs_estimate_rad{
        10.0 * 3.14159265358979323846 / 180.0
    };

    // 是否启用“yaw 安装角小残差 -> yaw 参考慢反馈”，默认 false。
    //
    // 这里特意不直接把这条量反馈到主滤波器连续传播里，
    // 而是只拿它去修两个离散参考节点：
    // 1. GNSS outage 入口 pre-lock
    // 2. GNSS re-acquisition reset 的 yaw 参考
    //
    // 大白话：
    // - 先让它轻轻修关键入口
    // - 不让它每一帧都去拽主 yaw
    //
    // 额外约定：
    // - 如果底层 filter 已经启用了显式 yaw_mount_state
    // - 那么这条 legacy feedback 会自动失效
    // - 避免同一条慢偏差被状态和外层反馈双重修正
    bool enable_yaw_mount_residual_feedback{false};

    // 把残差估计映射成“参考 yaw 修正量”时的比例系数，默认 0.5。
    //
    // 当前阶段故意只用半量，原因很务实：
    // - 这条信号还在观察期
    // - 它里面可能混着安装角、小漂移和剩余模型误差
    // - 因此先做保守慢反馈，而不是全量硬补
    double yaw_mount_residual_feedback_scale{0.5};

    // 慢反馈自身的一阶低通更新系数，默认 0.20。
    // 数值越小，反馈变化越慢、越保守。
    double yaw_mount_residual_feedback_alpha{0.20};

    // 慢反馈允许的最大绝对值，默认 3 deg。
    // 目的不是描述真实外参上限，而是给当前这条实验反馈加保险丝。
    double yaw_mount_residual_feedback_max_abs_rad{
        3.0 * 3.14159265358979323846 / 180.0
    };

    // 慢反馈允许保持有效的最大年龄，默认 60 s。
    //
    // 这条量本质上是“慢变量”，所以允许跨短中断继续沿用；
    // 但也不希望无限期拿一条很久以前的估计去硬补。
    double yaw_mount_residual_feedback_max_age_s{60.0};
};

class RealtimeFusion {
public:
    explicit RealtimeFusion(RealtimeFusionConfig config = {});

    void Reset();

    core::FusionOutput ProcessImu(const core::ImuSample& imu_sample);
    core::FusionOutput ProcessWheelSpeed(const core::WheelSpeedSample& wheel_sample);
    core::FusionOutput ProcessGnss(const core::LocalGnssMeasurement& gnss);

    void SetGnssAvailability(bool available, std::int64_t timestamp_ms);

    [[nodiscard]] core::NavSolution current_solution() const;
    [[nodiscard]] core::FusionModeStatus current_mode() const;
    [[nodiscard]] const nav::VehicleEskf3D& filter() const;

private:
    void RefreshYawMountResidualFeedback(std::int64_t timestamp_ms);
    void UpdateYawMountResidualFeedback(std::int64_t timestamp_ms);
    void PushYawMountResidualFeedbackToFilter();
    [[nodiscard]] core::FusionOutput BuildOutput(
        core::FusionInputKind input_kind,
        const core::ReplayStepResult& step_result
    ) const;

    RealtimeFusionConfig config_{};
    nav::VehicleEskf3D filter_{};
    core::WheelSpeedSample latest_wheel_sample_{};
    bool has_latest_wheel_sample_{false};
    core::FusionOutput last_output_{};
    core::MotionContextDebug last_motion_context_{};
    bool has_last_motion_context_{false};
    double yaw_mount_residual_estimate_rad_{0.0};
    int yaw_mount_residual_consecutive_hits_{0};
    bool yaw_mount_feedback_active_{false};
    double yaw_mount_feedback_rad_{0.0};
    std::int64_t yaw_mount_feedback_timestamp_ms_{0};
};

}  // namespace ins_fusion::app
