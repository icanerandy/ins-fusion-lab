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
};

}  // namespace ins_fusion::app
