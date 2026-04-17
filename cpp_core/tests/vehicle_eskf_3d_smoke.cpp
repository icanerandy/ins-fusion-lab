#include "ins_fusion/nav/vehicle_eskf_3d.h"
#include "ins_fusion/app/realtime_fusion.h"
#include "ins_fusion/app/short_outage_evaluator.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr double kPi = 3.14159265358979323846;

ins_fusion::core::Quaternion QuaternionFromRollPitchYaw(
    double roll_rad,
    double pitch_rad,
    double yaw_rad
) {
    const double half_roll = 0.5 * roll_rad;
    const double half_pitch = 0.5 * pitch_rad;
    const double half_yaw = 0.5 * yaw_rad;

    const double cr = std::cos(half_roll);
    const double sr = std::sin(half_roll);
    const double cp = std::cos(half_pitch);
    const double sp = std::sin(half_pitch);
    const double cy = std::cos(half_yaw);
    const double sy = std::sin(half_yaw);

    return ins_fusion::core::Quaternion{
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    };
}

double NormalizeAngle(double angle_rad) {
    while (angle_rad > kPi) {
        angle_rad -= 2.0 * kPi;
    }
    while (angle_rad < -kPi) {
        angle_rad += 2.0 * kPi;
    }
    return angle_rad;
}

double RollFromQuaternion(const ins_fusion::core::Quaternion& q) {
    const double sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
    const double cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
    return std::atan2(sinr_cosp, cosr_cosp);
}

double PitchFromQuaternion(const ins_fusion::core::Quaternion& q) {
    const double sinp = 2.0 * (q.w * q.y - q.z * q.x);
    if (std::abs(sinp) >= 1.0) {
        return std::copysign(kPi / 2.0, sinp);
    }
    return std::asin(sinp);
}

double YawFromQuaternion(const ins_fusion::core::Quaternion& q) {
    const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny_cosp, cosy_cosp);
}

ins_fusion::core::Vector3 RotateBodyVelocityToNav(
    const ins_fusion::core::Quaternion& q_nb,
    const ins_fusion::core::Vector3& body_velocity_mps
) {
    // 这个 helper 的作用只有一个：
    // 给 smoke test 生成一组“姿态和速度彼此自洽”的初值。
    //
    // 如果测试里随手填一个导航系速度，再配一个带 roll/pitch 的姿态，
    // 旋回车体系后就可能凭空出现很大的侧向/竖向速度，
    // 让 NHC 在门控阶段直接拒绝，导致测不到真正想测的逻辑。
    //
    // 这里按和主代码一致的 quaternion 约定，
    // 把车体系速度旋到导航系，确保测试初始条件是物理自洽的。
    const double ww = q_nb.w * q_nb.w;
    const double xx = q_nb.x * q_nb.x;
    const double yy = q_nb.y * q_nb.y;
    const double zz = q_nb.z * q_nb.z;
    const double wx = q_nb.w * q_nb.x;
    const double wy = q_nb.w * q_nb.y;
    const double wz = q_nb.w * q_nb.z;
    const double xy = q_nb.x * q_nb.y;
    const double xz = q_nb.x * q_nb.z;
    const double yz = q_nb.y * q_nb.z;

    const double c00 = ww + xx - yy - zz;
    const double c01 = 2.0 * (xy - wz);
    const double c02 = 2.0 * (xz + wy);
    const double c10 = 2.0 * (xy + wz);
    const double c11 = ww - xx + yy - zz;
    const double c12 = 2.0 * (yz - wx);
    const double c20 = 2.0 * (xz - wy);
    const double c21 = 2.0 * (yz + wx);
    const double c22 = ww - xx - yy + zz;

    return ins_fusion::core::Vector3{
        c00 * body_velocity_mps.x + c01 * body_velocity_mps.y + c02 * body_velocity_mps.z,
        c10 * body_velocity_mps.x + c11 * body_velocity_mps.y + c12 * body_velocity_mps.z,
        c20 * body_velocity_mps.x + c21 * body_velocity_mps.y + c22 * body_velocity_mps.z,
    };
}

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void TestStaticTiltUpdateReducesTiltError() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_static_tilt_update = true;
    config.enable_static_tilt_hard_reset = false;
    config.enable_tilt_leveling = false;
    config.initial_attitude_std_rad = 15.0 * kPi / 180.0;
    config.static_tilt_std_rad = 2.5 * kPi / 180.0;

    VehicleEskf3D filter{config};

    constexpr double initial_roll_rad = 12.0 * kPi / 180.0;
    constexpr double initial_pitch_rad = -7.0 * kPi / 180.0;
    constexpr double initial_yaw_rad = 18.0 * kPi / 180.0;

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.q_nb = QuaternionFromRollPitchYaw(
        initial_roll_rad,
        initial_pitch_rad,
        initial_yaw_rad
    );
    filter.Initialize(state);

    ImuSample imu{};
    imu.timestamp_ms = 1000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.gravity_mps2};

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 0.0;

    const auto result = filter.UpdateStaticConstraint(imu, wheel);
    const double updated_roll_rad = RollFromQuaternion(result.state.q_nb);
    const double updated_pitch_rad = PitchFromQuaternion(result.state.q_nb);

    Require(result.debug.static_tilt.attempted, "static tilt update should be attempted");
    Require(result.debug.static_tilt.accepted, "static tilt update should be accepted");
    Require(
        std::abs(updated_roll_rad) < std::abs(initial_roll_rad),
        "static tilt update should reduce roll error"
    );
    Require(
        std::abs(updated_pitch_rad) < std::abs(initial_pitch_rad),
        "static tilt update should reduce pitch error"
    );
}

void TestStaticTiltHardResetPreservesYaw() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_static_tilt_update = false;
    config.enable_static_tilt_hard_reset = true;
    config.enable_tilt_leveling = false;

    VehicleEskf3D filter{config};

    constexpr double initial_roll_rad = -9.0 * kPi / 180.0;
    constexpr double initial_pitch_rad = 6.0 * kPi / 180.0;
    constexpr double initial_yaw_rad = -32.0 * kPi / 180.0;

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.q_nb = QuaternionFromRollPitchYaw(
        initial_roll_rad,
        initial_pitch_rad,
        initial_yaw_rad
    );
    filter.Initialize(state);

    ImuSample imu{};
    imu.timestamp_ms = 1000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.gravity_mps2};

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 0.0;

    const auto result = filter.UpdateStaticConstraint(imu, wheel);
    const double updated_roll_rad = RollFromQuaternion(result.state.q_nb);
    const double updated_pitch_rad = PitchFromQuaternion(result.state.q_nb);
    const double updated_yaw_rad = YawFromQuaternion(result.state.q_nb);

    Require(
        std::abs(updated_roll_rad) < 1.0 * kPi / 180.0,
        "static tilt hard reset should bring roll close to level"
    );
    Require(
        std::abs(updated_pitch_rad) < 1.0 * kPi / 180.0,
        "static tilt hard reset should bring pitch close to level"
    );
    Require(
        std::abs(NormalizeAngle(updated_yaw_rad - initial_yaw_rad)) < 1e-6,
        "static tilt hard reset should preserve yaw"
    );
}

void TestStaticGravityUpdateUsesAccelBiasToReduceFalseTilt() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    const auto run_filter = [](double initial_ba_std_mps2, double process_ba_std_mps2) {
        VehicleEskf3DConfig config{};
        config.enable_full_3d_nominal_attitude = true;
        config.enable_static_tilt_update = true;
        config.enable_static_tilt_hard_reset = false;
        config.enable_tilt_leveling = false;
        config.initial_attitude_std_rad = 8.0 * kPi / 180.0;
        config.initial_ba_std_mps2 = initial_ba_std_mps2;
        config.process_ba_std_mps2 = process_ba_std_mps2;
        config.static_tilt_std_rad = 2.0 * kPi / 180.0;

        VehicleEskf3D filter{config};

        NominalState3D state{};
        state.initialized = true;
        state.timestamp_ms = 0;
        state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
        filter.Initialize(state);

        ImuSample imu{};
        imu.valid = true;
        imu.gyro_radps = Vector3{0.0, 0.0, 0.0};

        // 这里故意放一个放大过的静止 accel 偏置。
        //
        // 目的不是模拟“最真实的常见值”，
        // 而是让 smoke test 更容易分辨：
        // - 允许 accel bias 参与估计
        // - 和“把 accel bias 几乎冻结住”
        // 这两条链路到底有没有行为差异。
        imu.accel_mps2 = Vector3{0.8, -0.5, -config.gravity_mps2};

        WheelSpeedSample wheel{};
        wheel.valid = true;
        wheel.speed_mps = 0.0;

        ins_fusion::core::ReplayStepResult result{};
        for (int step = 1; step <= 20; ++step) {
            imu.timestamp_ms = step * 1000;
            wheel.timestamp_ms = imu.timestamp_ms;
            result = filter.UpdateStaticConstraint(imu, wheel);
        }
        return result;
    };

    const auto flexible_bias_result = run_filter(0.30, 0.01);
    const auto frozen_bias_result = run_filter(1e-6, 1e-6);

    const double flexible_roll_rad = RollFromQuaternion(flexible_bias_result.state.q_nb);
    const double flexible_pitch_rad = PitchFromQuaternion(flexible_bias_result.state.q_nb);
    const double frozen_roll_rad = RollFromQuaternion(frozen_bias_result.state.q_nb);
    const double frozen_pitch_rad = PitchFromQuaternion(frozen_bias_result.state.q_nb);

    const double flexible_tilt_norm_rad =
        std::hypot(flexible_roll_rad, flexible_pitch_rad);
    const double frozen_tilt_norm_rad =
        std::hypot(frozen_roll_rad, frozen_pitch_rad);

    Require(
        flexible_bias_result.debug.static_tilt.attempted,
        "static gravity update should be attempted when accel bias is free"
    );
    Require(
        flexible_bias_result.debug.static_tilt.accepted,
        "static gravity update should be accepted when accel bias is free"
    );
    Require(
        std::abs(flexible_bias_result.state.accel_bias_mps2.x) > 0.02,
        "static gravity update should let accel bias state absorb part of x-axis error"
    );
    Require(
        std::abs(flexible_bias_result.state.accel_bias_mps2.y) > 0.01,
        "static gravity update should let accel bias state absorb part of y-axis error"
    );
    Require(
        flexible_tilt_norm_rad < frozen_tilt_norm_rad,
        "free accel bias should reduce the false static tilt compared with frozen accel bias"
    );
}

void TestTiltLevelingKalmanUpdateReducesLowDynamicTiltError() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = true;
    config.enable_static_tilt_update = false;
    config.enable_xy_gyro_tilt_propagation = false;
    config.initial_attitude_std_rad = 12.0 * kPi / 180.0;
    config.tilt_leveling_accel_abs_error_mps2 = 0.10;
    config.tilt_leveling_gyro_abs_threshold_radps = 0.02;
    config.tilt_leveling_time_constant_s = 0.2;
    config.tilt_leveling_std_rad = 2.0 * kPi / 180.0;

    VehicleEskf3D filter{config};

    constexpr double initial_roll_rad = 10.0 * kPi / 180.0;
    constexpr double initial_pitch_rad = -6.0 * kPi / 180.0;
    constexpr double initial_yaw_rad = 20.0 * kPi / 180.0;

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.q_nb = QuaternionFromRollPitchYaw(
        initial_roll_rad,
        initial_pitch_rad,
        initial_yaw_rad
    );
    filter.Initialize(state);

    ImuSample imu{};
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.gravity_mps2};

    ins_fusion::core::ReplayStepResult result{};
    for (int step = 1; step <= 50; ++step) {
        imu.timestamp_ms = step * 20;
        result = filter.Predict(imu);
    }

    const double updated_roll_rad = RollFromQuaternion(result.state.q_nb);
    const double updated_pitch_rad = PitchFromQuaternion(result.state.q_nb);

    Require(result.debug.tilt_leveling.candidate, "tilt leveling should enter low-dynamic candidate state");
    Require(result.debug.tilt_leveling.applied, "tilt leveling should apply gravity Kalman update");
    Require(
        std::abs(updated_roll_rad) < std::abs(initial_roll_rad),
        "tilt leveling Kalman update should reduce roll error"
    );
    Require(
        std::abs(updated_pitch_rad) < std::abs(initial_pitch_rad),
        "tilt leveling Kalman update should reduce pitch error"
    );
}

void TestTiltLevelingSkipsDuringGnssOutage() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = true;
    config.enable_static_tilt_update = false;
    config.enable_tilt_leveling_only_when_gnss_available = true;
    config.tilt_leveling_accel_abs_error_mps2 = 0.10;
    config.tilt_leveling_longitudinal_accel_threshold_mps2 = 0.10;
    config.tilt_leveling_lateral_accel_threshold_mps2 = 0.10;
    config.tilt_leveling_gyro_abs_threshold_radps = 0.02;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.q_nb = QuaternionFromRollPitchYaw(8.0 * kPi / 180.0, 0.0, 0.0);
    filter.Initialize(state);
    filter.SetGnssAvailability(false, 0);

    ImuSample imu{};
    imu.timestamp_ms = 20;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.gravity_mps2};

    const auto result = filter.Predict(imu);
    Require(
        !result.debug.tilt_leveling.candidate,
        "tilt leveling should not enter candidate state during GNSS outage"
    );
    Require(
        result.debug.motion_context.gnss_outage_active,
        "motion context should report that GNSS outage is active"
    );
    Require(
        !result.debug.policy_decision.allow_tilt_leveling,
        "measurement policy should block tilt leveling during GNSS outage"
    );
    Require(
        !result.debug.tilt_leveling.applied,
        "tilt leveling should not apply during GNSS outage"
    );
}

void TestTiltLevelingRejectsHighForwardAcceleration() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = true;
    config.enable_static_tilt_update = false;
    config.enable_tilt_leveling_only_when_gnss_available = false;
    config.tilt_leveling_accel_abs_error_mps2 = 0.20;
    config.tilt_leveling_longitudinal_accel_threshold_mps2 = 0.10;
    config.tilt_leveling_lateral_accel_threshold_mps2 = 0.10;
    config.tilt_leveling_gyro_abs_threshold_radps = 0.02;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.q_nb = QuaternionFromRollPitchYaw(8.0 * kPi / 180.0, 0.0, 0.0);
    filter.Initialize(state);

    ImuSample imu{};
    imu.timestamp_ms = 20;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.30, 0.0, -config.gravity_mps2};

    const auto result = filter.Predict(imu);
    Require(
        !result.debug.tilt_leveling.candidate,
        "tilt leveling should reject high forward acceleration as fake low-dynamic motion"
    );
    Require(
        !result.debug.motion_context.low_dynamic_tilt_candidate,
        "motion context should classify high forward acceleration as non-low-dynamic"
    );
    Require(
        !result.debug.policy_decision.allow_tilt_leveling,
        "measurement policy should block tilt leveling under high forward acceleration"
    );
    Require(
        !result.debug.tilt_leveling.applied,
        "tilt leveling should not apply under high forward acceleration"
    );
}

void TestForwardAccelPropagationIntegratesForwardSpeedBetweenWheelUpdates() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_forward_accel_propagation = true;
    config.forward_accel_propagation_max_wheel_age_s = 0.5;
    config.forward_accel_propagation_min_speed_mps = 1.0;
    config.forward_accel_propagation_max_abs_accel_mps2 = 3.0;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 1000;
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 10.0;
    const auto wheel_result = filter.UpdateWheelSpeed(wheel);

    ImuSample imu{};
    imu.timestamp_ms = 1100;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{1.0, 0.0, -config.gravity_mps2};

    const auto result = filter.Predict(imu);
    Require(
        result.debug.forward_accel_propagation.candidate,
        "forward accel propagation should become a candidate with fresh wheel and valid accel"
    );
    Require(
        result.debug.forward_accel_propagation.applied,
        "forward accel propagation should be applied in this smoke test"
    );
    Require(
        std::abs(
            (result.debug.current_forward_speed_mps - wheel_result.debug.current_forward_speed_mps) -
            0.1
        ) < 0.05,
        "forward accel propagation should add about 0.1 m/s over 0.1 s at 1 m/s^2"
    );
}

void TestForwardAccelPropagationSkipsWhenWheelIsStale() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_forward_accel_propagation = true;
    config.forward_accel_propagation_max_wheel_age_s = 0.2;
    config.forward_accel_propagation_min_speed_mps = 1.0;
    config.forward_accel_propagation_max_abs_accel_mps2 = 3.0;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 1000;
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 10.0;
    const auto wheel_result = filter.UpdateWheelSpeed(wheel);

    ImuSample imu{};
    imu.timestamp_ms = 2000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{1.0, 0.0, -config.gravity_mps2};

    const auto result = filter.Predict(imu);
    Require(
        !result.debug.forward_accel_propagation.applied,
        "forward accel propagation should not apply when wheel is stale"
    );
    Require(
        std::abs(
            result.debug.current_forward_speed_mps -
            wheel_result.debug.current_forward_speed_mps
        ) < 1e-6,
        "forward speed should stay at the last wheel-updated value when forward accel propagation is blocked"
    );
}

void TestRealtimeFusionHappyPathProducesUnifiedOutput() {
    using ins_fusion::app::RealtimeFusion;
    using ins_fusion::app::RealtimeFusionConfig;
    using ins_fusion::core::FusionInputKind;
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;

    RealtimeFusionConfig config{};
    config.enable_nhc = true;
    config.enable_static_constraint = true;
    config.filter.enable_full_3d_nominal_attitude = true;
    config.filter.enable_tilt_leveling = false;
    config.filter.enable_static_tilt_update = false;

    RealtimeFusion fusion{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 1000;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = Vector3{5.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 12;

    const auto gnss_output = fusion.ProcessGnss(init_fix);
    Require(
        gnss_output.input_kind == FusionInputKind::kGnssPosition,
        "realtime fusion GNSS path should tag output as GNSS input"
    );
    Require(
        gnss_output.solution.initialized,
        "realtime fusion should initialize solution from the first GNSS fix"
    );

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1020;
    wheel.valid = true;
    wheel.speed_mps = 5.0;
    const auto wheel_output = fusion.ProcessWheelSpeed(wheel);
    Require(
        wheel_output.input_kind == FusionInputKind::kWheelSpeed,
        "realtime fusion wheel path should tag output as wheel input"
    );

    ImuSample imu{};
    imu.timestamp_ms = 1040;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.filter.gravity_mps2};
    const auto imu_output = fusion.ProcessImu(imu);

    Require(
        imu_output.input_kind == FusionInputKind::kImu,
        "realtime fusion IMU path should tag output as IMU input"
    );
    Require(
        imu_output.flags.imu_propagated,
        "realtime fusion IMU path should propagate IMU state"
    );
    Require(
        imu_output.solution.timestamp_ms == imu.timestamp_ms,
        "realtime fusion solution timestamp should track the latest processed IMU sample"
    );
    Require(
        imu_output.mode.allow_nhc == imu_output.debug.policy_decision.allow_nhc,
        "realtime fusion mode output should stay consistent with internal policy decision"
    );
    Require(
        fusion.current_solution().timestamp_ms == imu.timestamp_ms,
        "realtime fusion should expose the last solution snapshot"
    );
}

void TestRealtimeFusionYawMountResidualEstimatorUpdates() {
    using ins_fusion::app::RealtimeFusion;
    using ins_fusion::app::RealtimeFusionConfig;
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;

    RealtimeFusionConfig config{};
    config.enable_nhc = true;
    config.enable_static_constraint = true;
    config.filter.enable_full_3d_nominal_attitude = true;
    config.filter.enable_tilt_leveling = false;
    config.filter.enable_static_tilt_update = false;
    config.enable_yaw_mount_residual_estimator = true;
    config.yaw_mount_residual_estimator_min_speed_mps = 5.0;
    config.yaw_mount_residual_estimator_max_abs_yaw_rate_radps = 0.10;
    config.yaw_mount_residual_estimator_max_abs_lateral_accel_mps2 = 1.0;
    config.yaw_mount_residual_estimator_max_abs_course_innovation_rad = 10.0 * kPi / 180.0;
    config.yaw_mount_residual_estimator_max_speed_diff_mps = 1.0;
    config.yaw_mount_residual_estimator_alpha = 1.0;
    config.yaw_mount_residual_estimator_min_consecutive_hits = 1;
    config.yaw_mount_residual_estimator_max_abs_estimate_rad = 10.0 * kPi / 180.0;

    RealtimeFusion fusion{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 1000;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 12;
    fusion.ProcessGnss(init_fix);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1020;
    wheel.valid = true;
    wheel.speed_mps = 10.0;
    fusion.ProcessWheelSpeed(wheel);

    ImuSample imu{};
    imu.timestamp_ms = 2000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.10};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.filter.gravity_mps2};
    fusion.ProcessImu(imu);

    LocalGnssMeasurement second_fix = init_fix;
    second_fix.timestamp_ms = 2200;
    second_fix.position_ned_m = Vector3{12.0, 0.0, 0.0};
    const auto gnss_output = fusion.ProcessGnss(second_fix);

    Require(
        gnss_output.debug.gnss_course.accepted,
        "yaw residual estimator smoke test requires accepted GNSS course update"
    );
    Require(
        gnss_output.mode.yaw_mount_residual_candidate,
        "realtime fusion yaw mount residual estimator should mark candidate when gate passes"
    );
    Require(
        gnss_output.mode.yaw_mount_residual_valid,
        "realtime fusion yaw mount residual estimator should become valid after configured hit count"
    );
    Require(
        std::abs(gnss_output.mode.yaw_mount_residual_estimate_rad) > 1e-4,
        "realtime fusion yaw mount residual estimator should output a non-zero estimate"
    );
}

void TestGnssRecoveryWarmupSkipsEdgeFixes() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_gnss_recovery_warmup = true;
    config.gnss_recovery_good_fix_count_threshold = 2;
    config.gnss_recovery_max_hdop = 3.0;
    config.gnss_recovery_min_satellites = 7;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{0.0, 0.0, 0.0};
    filter.Initialize(state);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1000;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;

    const auto invalid_result = filter.UpdateGnssPosition(invalid_fix);
    Require(
        invalid_result.note.find("unusable fix") != std::string::npos,
        "invalid gnss should be skipped as unusable"
    );

    LocalGnssMeasurement weak_edge_fix{};
    weak_edge_fix.timestamp_ms = 2000;
    weak_edge_fix.useful = true;
    weak_edge_fix.has_position = true;
    weak_edge_fix.position_ned_m = Vector3{1.0, 0.0, 0.0};
    weak_edge_fix.hdop = 5.0;
    weak_edge_fix.satellites_used = 6;

    const auto weak_edge_result = filter.UpdateGnssPosition(weak_edge_fix);
    Require(
        !weak_edge_result.debug.gnss_position.attempted,
        "weak recovery edge fix should not enter gnss position update"
    );
    Require(
        weak_edge_result.note.find("recovery warmup") != std::string::npos,
        "weak recovery edge fix should be marked as recovery warmup"
    );

    LocalGnssMeasurement first_good_fix{};
    first_good_fix.timestamp_ms = 3000;
    first_good_fix.useful = true;
    first_good_fix.has_position = true;
    first_good_fix.position_ned_m = Vector3{1.2, 0.0, 0.0};
    first_good_fix.hdop = 1.0;
    first_good_fix.satellites_used = 10;

    const auto first_good_result = filter.UpdateGnssPosition(first_good_fix);
    Require(
        !first_good_result.debug.gnss_position.attempted,
        "the first stable fix after outage should still stay in warmup"
    );
    Require(
        first_good_result.note.find("recovery warmup") != std::string::npos,
        "the first stable fix after outage should still report recovery warmup"
    );

    LocalGnssMeasurement second_good_fix = first_good_fix;
    second_good_fix.timestamp_ms = 4000;
    second_good_fix.position_ned_m = Vector3{1.4, 0.0, 0.0};

    const auto second_good_result = filter.UpdateGnssPosition(second_good_fix);
    Require(
        second_good_result.debug.gnss_position.attempted,
        "the second stable fix after outage should enter gnss position update"
    );
    Require(
        second_good_result.debug.gnss_position.accepted,
        "the second stable fix after outage should be accepted in this smoke test"
    );
}

void TestGnssRecoverySoftStartHoldsVelocityAndCourse() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_gnss_recovery_warmup = true;
    config.gnss_recovery_good_fix_count_threshold = 2;
    config.gnss_recovery_max_hdop = 3.0;
    config.gnss_recovery_min_satellites = 7;
    config.enable_gnss_recovery_soft_start = true;
    config.gnss_recovery_first_fix_position_std_scale = 3.0;
    config.gnss_recovery_velocity_hold_fix_count = 1;
    config.gnss_recovery_course_hold_fix_count = 1;
    config.enable_gnss_recovery_confidence_release = false;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.gnss_course_update_speed_mps = 5.0;
    config.gnss_course_max_hdop = 2.0;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = ins_fusion::core::Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 10;

    const auto init_result = filter.UpdateGnssPosition(init_fix);
    Require(init_result.flags.gnss_position_applied, "initial gnss fix should initialize filter");

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1000;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    filter.UpdateGnssPosition(invalid_fix);

    LocalGnssMeasurement first_good_fix = init_fix;
    first_good_fix.timestamp_ms = 2000;
    first_good_fix.position_ned_m = ins_fusion::core::Vector3{2.0, 0.0, 0.0};

    const auto first_good_result = filter.UpdateGnssPosition(first_good_fix);
    Require(
        !first_good_result.debug.gnss_position.attempted,
        "the first stable recovery fix should still stay in warmup"
    );

    LocalGnssMeasurement second_good_fix = init_fix;
    second_good_fix.timestamp_ms = 3000;
    second_good_fix.position_ned_m = ins_fusion::core::Vector3{30.0, 0.0, 0.0};

    const auto second_good_result = filter.UpdateGnssPosition(second_good_fix);
    Require(
        second_good_result.debug.gnss_position.attempted &&
            second_good_result.debug.gnss_position.accepted,
        "the first accepted recovery fix should apply gnss position"
    );
    Require(
        !second_good_result.debug.gnss_velocity.attempted,
        "the first accepted recovery fix should hold gnss velocity"
    );
    Require(
        !second_good_result.debug.gnss_course.attempted,
        "the first accepted recovery fix should hold gnss course"
    );
    Require(
        second_good_result.note.find("recovery soft-start") != std::string::npos,
        "the first accepted recovery fix should be marked as recovery soft-start"
    );

    LocalGnssMeasurement third_good_fix = init_fix;
    third_good_fix.timestamp_ms = 4000;
    third_good_fix.position_ned_m = ins_fusion::core::Vector3{32.0, 0.0, 0.0};

    const auto third_good_result = filter.UpdateGnssPosition(third_good_fix);
    Require(
        third_good_result.debug.gnss_velocity.attempted,
        "the second accepted recovery fix should release gnss velocity"
    );
    Require(
        third_good_result.debug.gnss_course.attempted,
        "the second accepted recovery fix should release gnss course"
    );
}

void TestGnssRecoverySoftStartReleasesVelocityAndCourseForLowPositionNis() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_gnss_recovery_warmup = true;
    config.gnss_recovery_good_fix_count_threshold = 2;
    config.gnss_recovery_max_hdop = 3.0;
    config.gnss_recovery_min_satellites = 7;
    config.enable_gnss_recovery_soft_start = true;
    config.gnss_recovery_first_fix_position_std_scale = 3.0;
    config.gnss_recovery_velocity_hold_fix_count = 1;
    config.gnss_recovery_course_hold_fix_count = 1;
    config.gnss_recovery_release_velocity_course_position_nis_threshold = 4.0;
    config.enable_gnss_recovery_confidence_release = false;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.gnss_course_update_speed_mps = 5.0;
    config.gnss_course_max_hdop = 2.0;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = ins_fusion::core::Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 10;
    filter.UpdateGnssPosition(init_fix);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1000;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    filter.UpdateGnssPosition(invalid_fix);

    LocalGnssMeasurement warmup_fix = init_fix;
    warmup_fix.timestamp_ms = 2000;
    warmup_fix.position_ned_m = ins_fusion::core::Vector3{2.0, 0.0, 0.0};
    filter.UpdateGnssPosition(warmup_fix);

    LocalGnssMeasurement low_nis_fix = init_fix;
    low_nis_fix.timestamp_ms = 3000;
    low_nis_fix.position_ned_m = ins_fusion::core::Vector3{4.0, 0.0, 0.0};

    const auto low_nis_result = filter.UpdateGnssPosition(low_nis_fix);
    Require(
        low_nis_result.debug.gnss_position.accepted,
        "the first accepted recovery fix should pass position update"
    );
    Require(
        low_nis_result.debug.gnss_velocity.attempted,
        "a low-NIS recovery fix should release gnss velocity immediately"
    );
    Require(
        low_nis_result.debug.gnss_course.attempted,
        "a low-NIS recovery fix should release gnss course immediately"
    );
    Require(
        low_nis_result.note.find("release gnss velocity/course") != std::string::npos,
        "the note should explain that velocity/course were released by low position NIS"
    );
}

void TestGnssRecoverySoftStartDoesNotLoosenPositionGate() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_gnss_recovery_warmup = true;
    config.gnss_recovery_good_fix_count_threshold = 2;
    config.gnss_recovery_max_hdop = 3.0;
    config.gnss_recovery_min_satellites = 7;
    config.enable_gnss_recovery_soft_start = true;
    config.gnss_recovery_first_fix_position_std_scale = 3.0;
    config.enable_gnss_recovery_confidence_release = false;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = ins_fusion::core::Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 10;
    filter.UpdateGnssPosition(init_fix);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1000;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    filter.UpdateGnssPosition(invalid_fix);

    LocalGnssMeasurement warmup_fix = init_fix;
    warmup_fix.timestamp_ms = 2000;
    warmup_fix.position_ned_m = ins_fusion::core::Vector3{2.0, 0.0, 0.0};
    filter.UpdateGnssPosition(warmup_fix);

    // 这个点故意做得很离谱：
    // - 如果软启动把“放大后的 R”同时用于门控，
    //   它就可能被错误地放进来
    // - 正确逻辑应该是：门控仍按正常 GNSS 噪声判断，所以它必须被拒绝
    LocalGnssMeasurement bad_recovery_fix = init_fix;
    bad_recovery_fix.timestamp_ms = 3000;
    bad_recovery_fix.position_ned_m = ins_fusion::core::Vector3{1000.0, 0.0, 0.0};

    const auto bad_recovery_result = filter.UpdateGnssPosition(bad_recovery_fix);
    Require(
        bad_recovery_result.debug.gnss_position.attempted,
        "the first accepted recovery fix should still attempt gnss position update"
    );
    Require(
        !bad_recovery_result.debug.gnss_position.accepted,
        "recovery soft-start must not let a clearly bad position fix bypass NIS gate"
    );
    Require(
        bad_recovery_result.note.find("NIS gate failed") != std::string::npos,
        "a clearly bad recovery position fix should be rejected by NIS gate"
    );
}

void TestGnssPositionAlignmentAssistStrengthensLargeConsistentOffsetCorrection() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    const auto run_filter = [](bool enable_alignment_assist) {
        VehicleEskf3DConfig config{};
        config.enable_gnss_recovery_warmup = false;
        config.enable_gnss_recovery_soft_start = false;
        config.enable_gnss_reacquisition = false;
        config.enable_tilt_leveling = false;
        config.enable_static_tilt_update = false;
        config.enable_gnss_position_alignment_assist = enable_alignment_assist;
        config.gnss_position_alignment_innovation_threshold_m = 20.0;
        config.gnss_position_alignment_velocity_nis_threshold = 1.0;
        config.gnss_position_alignment_course_nis_threshold = 1.0;
        config.gnss_position_alignment_min_consecutive_fixes = 3;
        config.gnss_position_alignment_position_std_scale = 0.20;
        config.gnss_position_alignment_max_hdop = 2.0;
        config.gnss_position_alignment_min_satellites = 8;

        VehicleEskf3D filter{config};

        LocalGnssMeasurement init_fix{};
        init_fix.timestamp_ms = 0;
        init_fix.useful = true;
        init_fix.has_position = true;
        init_fix.has_velocity = true;
        init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
        init_fix.velocity_ned_mps = ins_fusion::core::Vector3{10.0, 0.0, 0.0};
        init_fix.hdop = 1.0;
        init_fix.satellites_used = 12;
        filter.UpdateGnssPosition(init_fix);

        ins_fusion::core::ReplayStepResult last_result{};
        bool assist_seen = false;
        for (int step = 1; step <= 4; ++step) {
            LocalGnssMeasurement fix = init_fix;
            fix.timestamp_ms = step * 1000;
            fix.position_ned_m = ins_fusion::core::Vector3{
                60.0 + static_cast<double>(step),
                0.0,
                0.0,
            };
            last_result = filter.UpdateGnssPosition(fix);
            assist_seen =
                assist_seen ||
                last_result.note.find("position alignment assist") != std::string::npos;
        }
        return std::make_pair(last_result, assist_seen);
    };

    const auto [without_assist, without_assist_seen] = run_filter(false);
    const auto [with_assist, with_assist_seen] = run_filter(true);

    const double without_position_error_m =
        std::abs(without_assist.state.position_ned_m.x - 64.0);
    const double with_position_error_m =
        std::abs(with_assist.state.position_ned_m.x - 64.0);

    Require(
        with_assist.debug.gnss_position.accepted,
        "gnss position alignment assist smoke test should still accept gnss position"
    );
    Require(
        !without_assist_seen,
        "gnss position alignment assist note should not appear when feature is disabled"
    );
    Require(
        with_assist_seen,
        "gnss position alignment assist should explain when stronger pull is activated"
    );
    Require(
        with_position_error_m < without_position_error_m,
        "gnss position alignment assist should pull position closer to consistent high-quality GNSS"
    );
}

void TestGnssPositionAlignmentAssistWithoutCourseTriggersAtLowSpeed() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    const auto run_filter = [](bool enable_alignment_assist_without_course) {
        VehicleEskf3DConfig config{};
        config.enable_gnss_recovery_warmup = false;
        config.enable_gnss_recovery_soft_start = false;
        config.enable_gnss_reacquisition = false;
        config.enable_tilt_leveling = false;
        config.enable_static_tilt_update = false;
        config.enable_gnss_position_alignment_assist = true;
        config.gnss_position_alignment_innovation_threshold_m = 20.0;
        config.gnss_position_alignment_velocity_nis_threshold = 1.0;
        config.gnss_position_alignment_course_nis_threshold = 1.0;
        config.gnss_position_alignment_min_consecutive_fixes = 3;
        config.gnss_position_alignment_position_std_scale = 0.20;
        config.enable_gnss_position_alignment_assist_without_course =
            enable_alignment_assist_without_course;
        config.gnss_position_alignment_without_course_min_speed_mps = 1.0;
        config.gnss_position_alignment_without_course_max_speed_mps = 5.0;
        config.gnss_position_alignment_without_course_min_consecutive_fixes = 2;
        config.gnss_position_alignment_without_course_position_std_scale = 0.50;
        config.gnss_position_alignment_max_hdop = 2.0;
        config.gnss_position_alignment_min_satellites = 8;

        VehicleEskf3D filter{config};

        LocalGnssMeasurement init_fix{};
        init_fix.timestamp_ms = 0;
        init_fix.useful = true;
        init_fix.has_position = true;
        init_fix.has_velocity = true;
        init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
        init_fix.velocity_ned_mps = ins_fusion::core::Vector3{2.0, 0.0, 0.0};
        init_fix.hdop = 1.0;
        init_fix.satellites_used = 12;
        filter.UpdateGnssPosition(init_fix);

        ins_fusion::core::ReplayStepResult last_result{};
        bool assist_seen = false;
        for (int step = 1; step <= 3; ++step) {
            LocalGnssMeasurement fix = init_fix;
            fix.timestamp_ms = step * 1000;
            fix.position_ned_m = ins_fusion::core::Vector3{
                45.0 + static_cast<double>(step),
                0.0,
                0.0,
            };
            last_result = filter.UpdateGnssPosition(fix);
            assist_seen =
                assist_seen ||
                last_result.note.find("position alignment assist (without course)") !=
                    std::string::npos;
        }
        return std::make_pair(last_result, assist_seen);
    };

    const auto [without_assist, without_assist_seen] = run_filter(false);
    const auto [with_assist, with_assist_seen] = run_filter(true);

    const double without_position_error_m =
        std::abs(without_assist.state.position_ned_m.x - 48.0);
    const double with_position_error_m =
        std::abs(with_assist.state.position_ned_m.x - 48.0);

    Require(
        !without_assist_seen,
        "low-speed position alignment assist note should not appear when feature is disabled"
    );
    Require(
        with_assist_seen,
        "low-speed position alignment assist should explain when no-course mode is activated"
    );
    Require(
        with_position_error_m < without_position_error_m,
        "low-speed position alignment assist should pull position closer before course becomes available"
    );
}

void TestGnssPositionAlignmentAssistNearStaticTriggers() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    const auto run_filter = [](bool enable_near_static_assist) {
        VehicleEskf3DConfig config{};
        config.enable_gnss_recovery_warmup = false;
        config.enable_gnss_recovery_soft_start = false;
        config.enable_gnss_reacquisition = false;
        config.enable_tilt_leveling = false;
        config.enable_static_tilt_update = false;
        config.enable_gnss_position_alignment_assist = true;
        config.enable_gnss_position_alignment_assist_without_course = false;
        config.enable_gnss_position_alignment_assist_near_static = enable_near_static_assist;
        config.gnss_position_alignment_innovation_threshold_m = 20.0;
        config.gnss_position_alignment_velocity_nis_threshold = 1.0;
        config.gnss_position_alignment_course_nis_threshold = 1.0;
        config.gnss_position_alignment_min_consecutive_fixes = 3;
        config.gnss_position_alignment_near_static_max_speed_mps = 1.0;
        config.gnss_position_alignment_near_static_min_consecutive_fixes = 2;
        config.gnss_position_alignment_near_static_position_std_scale = 0.30;
        config.gnss_position_alignment_max_hdop = 2.0;
        config.gnss_position_alignment_min_satellites = 8;

        VehicleEskf3D filter{config};

        LocalGnssMeasurement init_fix{};
        init_fix.timestamp_ms = 0;
        init_fix.useful = true;
        init_fix.has_position = true;
        init_fix.has_velocity = true;
        init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
        init_fix.velocity_ned_mps = ins_fusion::core::Vector3{0.5, 0.0, 0.0};
        init_fix.hdop = 1.0;
        init_fix.satellites_used = 12;
        filter.UpdateGnssPosition(init_fix);

        ins_fusion::core::ReplayStepResult last_result{};
        bool assist_seen = false;
        for (int step = 1; step <= 3; ++step) {
            LocalGnssMeasurement fix = init_fix;
            fix.timestamp_ms = step * 1000;
            fix.position_ned_m = ins_fusion::core::Vector3{
                50.0 + static_cast<double>(step),
                0.0,
                0.0,
            };
            last_result = filter.UpdateGnssPosition(fix);
            assist_seen =
                assist_seen ||
                last_result.note.find("position alignment assist (near-static)") !=
                    std::string::npos;
        }
        return std::make_pair(last_result, assist_seen);
    };

    const auto [without_assist, without_assist_seen] = run_filter(false);
    const auto [with_assist, with_assist_seen] = run_filter(true);

    const double without_position_error_m =
        std::abs(without_assist.state.position_ned_m.x - 53.0);
    const double with_position_error_m =
        std::abs(with_assist.state.position_ned_m.x - 53.0);

    Require(
        !without_assist_seen,
        "near-static position alignment assist note should not appear when feature is disabled"
    );
    Require(
        with_assist_seen,
        "near-static position alignment assist should explain when activated"
    );
    Require(
        with_position_error_m < without_position_error_m,
        "near-static position alignment assist should pull position closer when speed is near zero"
    );
}

void TestGnssOutageEntryYawPrelockUsesLastHealthyCourse() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = false;
    config.enable_gnss_recovery_warmup = false;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_gnss_outage_entry_yaw_prelock = true;
    config.gnss_outage_entry_yaw_prelock_min_consecutive_fixes = 1;
    config.gnss_outage_entry_yaw_prelock_max_age_s = 2.0;
    config.gnss_outage_entry_yaw_prelock_std_rad = 3.0 * kPi / 180.0;
    config.gnss_outage_entry_yaw_prelock_max_yaw_rate_radps = 1.0;
    config.gnss_outage_entry_yaw_prelock_max_lateral_accel_mps2 = 5.0;
    config.gnss_outage_entry_yaw_prelock_hard_lock_max_yaw_error_rad = 30.0 * kPi / 180.0;
    config.max_prediction_dt_s = 1.0;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 12;
    filter.UpdateGnssPosition(init_fix);

    LocalGnssMeasurement healthy_course_fix = init_fix;
    healthy_course_fix.timestamp_ms = 1000;
    healthy_course_fix.position_ned_m = Vector3{10.0, 0.0, 0.0};
    const auto healthy_result = filter.UpdateGnssPosition(healthy_course_fix);
    Require(
        healthy_result.debug.gnss_course.accepted,
        "healthy GNSS course should be accepted before outage pre-lock test"
    );

    ImuSample imu{};
    imu.timestamp_ms = 1500;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.3};
    imu.accel_mps2 = Vector3{0.0, 0.0, -config.gravity_mps2};
    const auto predicted = filter.Predict(imu);
    const double yaw_before_prelock = YawFromQuaternion(predicted.state.q_nb);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1600;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    const auto outage_result = filter.UpdateGnssPosition(invalid_fix);
    const double yaw_after_prelock = YawFromQuaternion(outage_result.state.q_nb);

    Require(
        std::abs(yaw_before_prelock) > 0.05,
        "gyro propagation should create a measurable yaw drift before pre-lock"
    );
    Require(
        std::abs(yaw_after_prelock) < 1e-3,
        "outage entry yaw pre-lock should pull yaw back to the last healthy GNSS course"
    );
    Require(
        outage_result.note.find("outage-entry yaw pre-lock (hard-lock)") != std::string::npos,
        "outage entry yaw pre-lock should explain itself in the GNSS outage note"
    );
    Require(
        filter.covariance()(VehicleEskf3D::kThetaZ, VehicleEskf3D::kThetaZ) <=
            config.gnss_outage_entry_yaw_prelock_std_rad *
                config.gnss_outage_entry_yaw_prelock_std_rad +
                1e-9,
        "outage entry yaw pre-lock should tighten yaw covariance"
    );
}

void TestGnssOutageEntryYawPrelockSkipsHighDynamicTurn() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = false;
    config.enable_gnss_recovery_warmup = false;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_gnss_outage_entry_yaw_prelock = true;
    config.gnss_outage_entry_yaw_prelock_min_consecutive_fixes = 1;
    config.gnss_outage_entry_yaw_prelock_max_age_s = 2.0;
    config.gnss_outage_entry_yaw_prelock_max_yaw_rate_radps = 0.03;
    config.max_prediction_dt_s = 1.0;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 12;
    filter.UpdateGnssPosition(init_fix);

    LocalGnssMeasurement healthy_course_fix = init_fix;
    healthy_course_fix.timestamp_ms = 1000;
    healthy_course_fix.position_ned_m = Vector3{10.0, 0.0, 0.0};
    filter.UpdateGnssPosition(healthy_course_fix);

    ImuSample imu{};
    imu.timestamp_ms = 1500;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.3};
    imu.accel_mps2 = Vector3{0.0, 1.0, -config.gravity_mps2};
    const auto predicted = filter.Predict(imu);
    const double yaw_before = YawFromQuaternion(predicted.state.q_nb);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1600;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    const auto outage_result = filter.UpdateGnssPosition(invalid_fix);
    const double yaw_after = YawFromQuaternion(outage_result.state.q_nb);

    Require(
        outage_result.note.find("outage-entry yaw pre-lock") == std::string::npos,
        "high-dynamic turn should block outage entry yaw pre-lock"
    );
    Require(
        std::abs(NormalizeAngle(yaw_after - yaw_before)) < 1e-6,
        "when pre-lock is blocked, yaw should stay unchanged at outage entry"
    );
}

void TestGnssRecoveryConfidenceReleaseCanUnlockVelocityAndCourse() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_gnss_recovery_warmup = true;
    config.gnss_recovery_good_fix_count_threshold = 2;
    config.gnss_recovery_max_hdop = 3.0;
    config.gnss_recovery_min_satellites = 7;
    config.enable_gnss_recovery_soft_start = true;
    config.gnss_recovery_first_fix_position_std_scale = 3.0;
    config.gnss_recovery_velocity_hold_fix_count = 1;
    config.gnss_recovery_course_hold_fix_count = 1;
    config.gnss_recovery_release_velocity_course_position_nis_threshold = 1.0;
    config.enable_gnss_recovery_confidence_release = true;
    config.gnss_recovery_confidence_position_nis_threshold = 10.0;
    config.gnss_recovery_confidence_velocity_nis_threshold = 1.0;
    config.gnss_recovery_confidence_course_nis_threshold = 1.0;
    config.gnss_recovery_confidence_max_hdop = 2.0;
    config.gnss_recovery_confidence_min_satellites = 8;
    config.gnss_recovery_confidence_release_velocity_min_score = 3;
    config.gnss_recovery_confidence_release_course_min_score = 4;
    config.enable_gnss_reacquisition = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.gnss_course_update_speed_mps = 5.0;
    config.gnss_course_max_hdop = 2.0;

    VehicleEskf3D filter{config};

    LocalGnssMeasurement init_fix{};
    init_fix.timestamp_ms = 0;
    init_fix.useful = true;
    init_fix.has_position = true;
    init_fix.has_velocity = true;
    init_fix.position_ned_m = ins_fusion::core::Vector3{0.0, 0.0, 0.0};
    init_fix.velocity_ned_mps = ins_fusion::core::Vector3{10.0, 0.0, 0.0};
    init_fix.hdop = 1.0;
    init_fix.satellites_used = 10;
    filter.UpdateGnssPosition(init_fix);

    LocalGnssMeasurement invalid_fix{};
    invalid_fix.timestamp_ms = 1000;
    invalid_fix.useful = false;
    invalid_fix.has_position = false;
    filter.UpdateGnssPosition(invalid_fix);

    LocalGnssMeasurement warmup_fix = init_fix;
    warmup_fix.timestamp_ms = 2000;
    warmup_fix.position_ned_m = ins_fusion::core::Vector3{2.0, 0.0, 0.0};
    filter.UpdateGnssPosition(warmup_fix);

    LocalGnssMeasurement confidence_fix = init_fix;
    confidence_fix.timestamp_ms = 3000;
    confidence_fix.position_ned_m = ins_fusion::core::Vector3{30.0, 0.0, 0.0};

    const auto confidence_result = filter.UpdateGnssPosition(confidence_fix);
    Require(
        confidence_result.debug.gnss_position.accepted,
        "recovery confidence release test should accept gnss position update"
    );
    Require(
        confidence_result.debug.gnss_velocity.attempted,
        "recovery confidence release should unlock gnss velocity even when low-position-NIS release does not"
    );
    Require(
        confidence_result.debug.gnss_course.attempted,
        "recovery confidence release should unlock gnss course when score is high enough"
    );
    Require(
        confidence_result.note.find("recovery confidence release") != std::string::npos,
        "recovery confidence release should explain why velocity/course were released"
    );
}

void TestNhcAdaptiveNoiseRelaxesHighTurnConstraint() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig strict_config{};
    strict_config.enable_full_3d_nominal_attitude = true;
    strict_config.enable_tilt_leveling = false;
    strict_config.enable_static_tilt_update = false;
    strict_config.enable_nhc_adaptive_noise = false;
    strict_config.enable_nhc_motion_gate = false;
    strict_config.enable_nhc_relax_lateral_when_gnss_available = false;
    strict_config.nhc_lateral_velocity_std_mps = 0.2;
    strict_config.nhc_vertical_velocity_std_mps = 0.1;
    strict_config.nhc_nis_gate = 16.0;

    VehicleEskf3DConfig adaptive_config = strict_config;
    adaptive_config.enable_nhc_adaptive_noise = true;
    adaptive_config.nhc_adaptive_gyro_z_ref_radps = 0.05;
    adaptive_config.nhc_adaptive_lateral_accel_ref_mps2 = 0.5;
    adaptive_config.nhc_adaptive_noise_scale_max = 10.0;

    VehicleEskf3D adaptive_filter{adaptive_config};
    VehicleEskf3D strict_filter{strict_config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{10.0, 2.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);

    adaptive_filter.Initialize(state);
    strict_filter.Initialize(state);

    VehicleEskf3D::ErrorMatrix tight_covariance =
        VehicleEskf3D::ErrorMatrix::Identity() * 1e-3;
    adaptive_filter.SetCovariance(tight_covariance);
    strict_filter.SetCovariance(tight_covariance);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 10.0;

    ImuSample imu{};
    imu.timestamp_ms = 1000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.2};
    imu.accel_mps2 = Vector3{0.0, 1.0, -9.81};

    const auto strict_result = strict_filter.UpdateNhcConstraint(1000, wheel, imu);
    const auto adaptive_result = adaptive_filter.UpdateNhcConstraint(1000, wheel, imu);

    Require(
        strict_result.debug.nhc_velocity.attempted,
        "strict NHC should attempt update in this smoke test"
    );
    Require(
        !strict_result.debug.nhc_velocity.accepted,
        "strict NHC should reject this high-turn lateral error case"
    );
    Require(
        adaptive_result.debug.nhc_velocity.accepted,
        "adaptive NHC should relax noise and accept this case"
    );
    Require(
        adaptive_result.debug.policy_decision.nhc_lateral_noise_scale > 1.0,
        "measurement policy should expose relaxed NHC lateral noise scale"
    );
    Require(
        adaptive_result.note.find("NHC noise scale lat x") != std::string::npos,
        "adaptive NHC acceptance note should expose per-axis noise scaling"
    );
}

void TestNhcMotionGateSkipsHighTurnConstraint() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_nhc_adaptive_noise = false;
    config.enable_nhc_motion_gate = true;
    config.nhc_motion_gate_max_gyro_z_radps = 0.05;
    config.nhc_motion_gate_max_lateral_accel_mps2 = 0.5;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{10.0, 2.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 10.0;

    ImuSample imu{};
    imu.timestamp_ms = 1000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.2};
    imu.accel_mps2 = Vector3{0.0, 1.0, -9.81};

    const auto result = filter.UpdateNhcConstraint(1000, wheel, imu);

    Require(
        result.debug.nhc_velocity.attempted,
        "NHC motion gate test should still mark that NHC entry was reached"
    );
    Require(
        !result.debug.nhc_velocity.accepted,
        "NHC motion gate should not accept a skipped update"
    );
    Require(
        result.debug.motion_context.high_dynamic_turn,
        "motion context should classify this case as high-dynamic turn"
    );
    Require(
        !result.debug.policy_decision.allow_nhc,
        "measurement policy should block NHC under high-dynamic turn"
    );
    Require(
        result.note.find("high-dynamic motion gate") != std::string::npos,
        "NHC motion gate skip note should explain why update was skipped"
    );
}

void TestNhcOutageAwareInitialHoldSkipsEarlyOutage() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_nhc_adaptive_noise = false;
    config.enable_nhc_motion_gate = false;
    config.enable_nhc_outage_aware_gate = true;
    config.nhc_outage_initial_hold_s = 5.0;
    config.nhc_outage_noise_ramp_s = 10.0;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 1000;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{10.0, 0.2, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);
    filter.SetGnssAvailability(false, 1000);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 3000;
    wheel.valid = true;
    wheel.speed_mps = 10.0;

    ImuSample imu{};
    imu.timestamp_ms = 3000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, -9.81};

    const auto result = filter.UpdateNhcConstraint(3000, wheel, imu);

    Require(result.debug.nhc_velocity.attempted, "outage-aware NHC should reach NHC entry");
    Require(
        !result.debug.nhc_velocity.accepted,
        "outage-aware initial hold should skip NHC in early outage seconds"
    );
    Require(
        result.debug.motion_context.nhc_outage_initial_hold_active,
        "motion context should report outage-aware initial hold as active"
    );
    Require(
        !result.debug.policy_decision.allow_nhc,
        "measurement policy should block NHC during outage initial hold"
    );
    Require(
        result.note.find("outage-aware initial hold") != std::string::npos,
        "outage-aware NHC should explain early-hold skip reason"
    );
}

void TestWheelLeverArmCompensationUsesVehicleReferenceForwardSpeed() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_vehicle_reference_lever_arm_compensation = true;
    config.vehicle_ref_to_imu_y_m = 1.0;
    config.wheel_speed_std_mps = 0.2;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{9.5, 0.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);

    ImuSample imu{};
    imu.timestamp_ms = 100;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.5};
    imu.accel_mps2 = Vector3{0.0, 0.0, 0.0};
    filter.Predict(imu);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 200;
    wheel.valid = true;
    wheel.speed_mps = 10.0;

    const auto result = filter.UpdateWheelSpeed(wheel);

    Require(result.debug.wheel_speed.accepted, "wheel update should be accepted in lever-arm test");
    Require(
        std::abs(result.debug.wheel_speed.predicted - 10.0) < 1e-6,
        "lever-arm compensation should convert imu-point speed back to vehicle-reference speed"
    );
    Require(
        std::abs(result.debug.wheel_speed.innovation) < 1e-6,
        "with correct lever-arm compensation the wheel innovation should be near zero"
    );
}

void TestDefaultWheelSanityThresholdAllowsHighwaySpeed() {
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    VehicleEskf3D filter{config};

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 25.0;

    const auto result = filter.UpdateWheelSpeed(wheel);

    Require(
        !result.flags.measurement_rejected,
        "default wheel sanity threshold should not reject 25 m/s highway speed"
    );
    Require(
        result.debug.wheel_speed.accepted,
        "uninitialized filter should cache highway-speed wheel sample instead of rejecting it"
    );
}

void TestNhcDoesNotDriveTiltInYawOnlyTiltHoldMode() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::core::WheelSpeedSample;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = true;
    config.enable_xy_gyro_tilt_propagation = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_nhc_adaptive_noise = false;

    VehicleEskf3D filter{config};

    constexpr double initial_roll_rad = 5.0 * kPi / 180.0;
    constexpr double initial_pitch_rad = -3.0 * kPi / 180.0;

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(initial_roll_rad, initial_pitch_rad, 0.0);
    state.velocity_ned_mps = RotateBodyVelocityToNav(
        state.q_nb,
        // 故意保留一小点 lateral / vertical body velocity，
        // 让 NHC 真的会产生非零 innovation 并执行一次修正。
        //
        // 这样测试覆盖到的是：
        // 1. NHC 不只是“被接受”
        // 2. 而且在真实发生 correction 时，也不会把 roll/pitch 改掉
        Vector3{12.0, 0.08, 0.04}
    );
    filter.Initialize(state);

    VehicleEskf3D::ErrorMatrix tight_covariance =
        VehicleEskf3D::ErrorMatrix::Identity() * 1e-3;
    // 这里特意加入一点“tilt 和其它状态的交叉协方差”。
    //
    // 大白话：
    // 如果没有这一步，旧逻辑在对角协方差下也可能碰巧不改 tilt，
    // 但真实日志里的问题恰恰来自协方差耦合。
    // 所以这条 smoke test 必须把“侧门”也模拟出来。
    tight_covariance(VehicleEskf3D::kThetaX, VehicleEskf3D::kVelN) = 5e-4;
    tight_covariance(VehicleEskf3D::kVelN, VehicleEskf3D::kThetaX) = 5e-4;
    tight_covariance(VehicleEskf3D::kThetaY, VehicleEskf3D::kVelD) = 5e-4;
    tight_covariance(VehicleEskf3D::kVelD, VehicleEskf3D::kThetaY) = 5e-4;
    filter.SetCovariance(tight_covariance);

    WheelSpeedSample wheel{};
    wheel.timestamp_ms = 1000;
    wheel.valid = true;
    wheel.speed_mps = 12.0;

    ImuSample imu{};
    imu.timestamp_ms = 1000;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.01};
    imu.accel_mps2 = Vector3{0.0, 0.0, -9.81};

    const auto result = filter.UpdateNhcConstraint(1000, wheel, imu);
    const double updated_roll_rad = RollFromQuaternion(result.state.q_nb);
    const double updated_pitch_rad = PitchFromQuaternion(result.state.q_nb);

    Require(
        result.debug.nhc_velocity.accepted,
        "NHC should be accepted in this yaw-only tilt-hold smoke test"
    );
    Require(
        std::abs(updated_roll_rad - initial_roll_rad) < 1e-6,
        "yaw-only tilt-hold NHC should not change roll"
    );
    Require(
        std::abs(updated_pitch_rad - initial_pitch_rad) < 1e-6,
        "yaw-only tilt-hold NHC should not change pitch"
    );
}

void TestGnssCourseYawOnlyUpdateDoesNotPullVelocity() {
    using ins_fusion::core::ImuSample;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    VehicleEskf3DConfig config{};
    config.enable_full_3d_nominal_attitude = false;
    config.enable_tilt_leveling = false;
    config.enable_static_tilt_update = false;
    config.enable_gnss_recovery_warmup = false;
    config.enable_gnss_course_yaw_only_update = true;
    config.enable_gnss_reacquisition = false;
    config.gnss_course_max_hdop = 2.0;
    config.gnss_course_update_speed_mps = 5.0;

    VehicleEskf3D filter{config};

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{10.0, 0.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    filter.Initialize(state);

    // 先做一次纯传播，让速度误差和 yaw 误差之间产生协方差。
    // 如果后面的 course 更新仍然走完整回灌，
    // 那么它就有机会顺着这条协方差把速度也一起改掉。
    ImuSample imu{};
    imu.timestamp_ms = 100;
    imu.valid = true;
    imu.gyro_radps = Vector3{0.0, 0.0, 0.0};
    imu.accel_mps2 = Vector3{0.0, 0.0, 0.0};
    filter.Predict(imu);

    const auto velocity_before = filter.state().velocity_ned_mps;

    LocalGnssMeasurement gnss{};
    gnss.timestamp_ms = 200;
    gnss.useful = true;
    gnss.has_position = true;
    gnss.has_velocity = true;
    gnss.position_ned_m = Vector3{1000.0, 0.0, 0.0};
    gnss.velocity_ned_mps = Vector3{5.0, 8.660254037844386, 0.0};
    gnss.hdop = 1.0;
    gnss.satellites_used = 10;

    const auto result = filter.UpdateGnssPosition(gnss);
    const auto velocity_after = result.state.velocity_ned_mps;
    const double yaw_after_rad = YawFromQuaternion(result.state.q_nb);

    Require(
        result.debug.gnss_course.attempted,
        "gnss course update should be attempted in this smoke test"
    );
    Require(
        result.debug.gnss_course.accepted,
        "gnss course yaw-only update should be accepted in this smoke test"
    );
    Require(
        result.note.find("yaw-only") != std::string::npos,
        "gnss course note should indicate yaw-only update"
    );
    Require(
        std::abs(velocity_after.x - velocity_before.x) < 1e-9,
        "gnss course yaw-only update should not change north velocity"
    );
    Require(
        std::abs(velocity_after.y - velocity_before.y) < 1e-9,
        "gnss course yaw-only update should not change east velocity"
    );
    Require(
        std::abs(yaw_after_rad) > 1e-3,
        "gnss course yaw-only update should still change yaw"
    );
}

void TestGnssPositionAndVelocityUpdatesDoNotDriveOdoScaleWhenProtected() {
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::NominalState3D;
    using ins_fusion::core::Vector3;
    using ins_fusion::nav::VehicleEskf3D;
    using ins_fusion::nav::VehicleEskf3DConfig;

    const auto make_config = [](bool enable_protection) {
        VehicleEskf3DConfig config{};
        config.enable_full_3d_nominal_attitude = false;
        config.enable_tilt_leveling = false;
        config.enable_static_tilt_update = false;
        config.enable_gnss_recovery_warmup = false;
        config.enable_gnss_reacquisition = false;
        config.enable_gnss_odo_scale_protection = enable_protection;
        config.gnss_course_update_speed_mps = 100.0;
        return config;
    };

    NominalState3D state{};
    state.initialized = true;
    state.timestamp_ms = 0;
    state.position_ned_m = Vector3{0.0, 0.0, 0.0};
    state.velocity_ned_mps = Vector3{5.0, 0.0, 0.0};
    state.q_nb = QuaternionFromRollPitchYaw(0.0, 0.0, 0.0);
    state.odo_scale = 1.0;

    {
        VehicleEskf3D protected_filter{make_config(true)};
        VehicleEskf3D unprotected_filter{make_config(false)};
        protected_filter.Initialize(state);
        unprotected_filter.Initialize(state);

        VehicleEskf3D::ErrorMatrix covariance =
            VehicleEskf3D::ErrorMatrix::Identity() * 1e-6;
        covariance(VehicleEskf3D::kPosN, VehicleEskf3D::kPosN) = 100.0;
        covariance(VehicleEskf3D::kOdoScale, VehicleEskf3D::kOdoScale) = 0.04;
        covariance(VehicleEskf3D::kPosN, VehicleEskf3D::kOdoScale) = 1.5;
        covariance(VehicleEskf3D::kOdoScale, VehicleEskf3D::kPosN) = 1.5;
        protected_filter.SetCovariance(covariance);
        unprotected_filter.SetCovariance(covariance);

        LocalGnssMeasurement gnss{};
        gnss.timestamp_ms = 1000;
        gnss.useful = true;
        gnss.has_position = true;
        gnss.has_velocity = false;
        gnss.position_ned_m = Vector3{10.0, 0.0, 0.0};
        gnss.hdop = 1.0;
        gnss.satellites_used = 10;

        const auto protected_result = protected_filter.UpdateGnssPosition(gnss);
        const auto unprotected_result = unprotected_filter.UpdateGnssPosition(gnss);

        Require(
            protected_result.debug.gnss_position.accepted,
            "protected GNSS position update should be accepted"
        );
        Require(
            unprotected_result.debug.gnss_position.accepted,
            "unprotected GNSS position update should be accepted"
        );
        Require(
            std::abs(protected_result.state.odo_scale - 1.0) < 1e-9,
            "protected GNSS position update should not change odo_scale"
        );
        Require(
            std::abs(unprotected_result.state.odo_scale - 1.0) > 1e-3,
            "unprotected GNSS position update should change odo_scale through cross covariance"
        );
    }

    {
        VehicleEskf3D protected_filter{make_config(true)};
        VehicleEskf3D unprotected_filter{make_config(false)};
        protected_filter.Initialize(state);
        unprotected_filter.Initialize(state);

        VehicleEskf3D::ErrorMatrix covariance =
            VehicleEskf3D::ErrorMatrix::Identity() * 1e-6;
        covariance(VehicleEskf3D::kVelN, VehicleEskf3D::kVelN) = 25.0;
        covariance(VehicleEskf3D::kOdoScale, VehicleEskf3D::kOdoScale) = 0.04;
        covariance(VehicleEskf3D::kVelN, VehicleEskf3D::kOdoScale) = -0.8;
        covariance(VehicleEskf3D::kOdoScale, VehicleEskf3D::kVelN) = -0.8;
        protected_filter.SetCovariance(covariance);
        unprotected_filter.SetCovariance(covariance);

        LocalGnssMeasurement gnss{};
        gnss.timestamp_ms = 1000;
        gnss.useful = true;
        gnss.has_position = true;
        gnss.has_velocity = true;
        gnss.position_ned_m = Vector3{0.0, 0.0, 0.0};
        gnss.velocity_ned_mps = Vector3{8.0, 0.0, 0.0};
        gnss.hdop = 1.0;
        gnss.satellites_used = 10;

        const auto protected_result = protected_filter.UpdateGnssPosition(gnss);
        const auto unprotected_result = unprotected_filter.UpdateGnssPosition(gnss);

        Require(
            protected_result.debug.gnss_velocity.accepted,
            "protected GNSS velocity update should be accepted"
        );
        Require(
            unprotected_result.debug.gnss_velocity.accepted,
            "unprotected GNSS velocity update should be accepted"
        );
        Require(
            std::abs(protected_result.state.odo_scale - 1.0) < 1e-9,
            "protected GNSS velocity update should not change odo_scale"
        );
        Require(
            unprotected_result.state.odo_scale < 0.999,
            "unprotected GNSS velocity update should pull odo_scale down through cross covariance"
        );
    }
}

void TestShortOutageReferenceAverageBackProjectsFutureGnss() {
    using ins_fusion::app::EvaluateShortOutages;
    using ins_fusion::app::ReplayRunnerConfig;
    using ins_fusion::app::ShortOutageEvaluatorConfig;
    using ins_fusion::core::LocalGnssMeasurement;
    using ins_fusion::core::ReplayDataset;
    using ins_fusion::core::Vector3;

    auto make_good_fix = [](std::int64_t timestamp_ms, double north_m, double speed_mps) {
        LocalGnssMeasurement measurement{};
        measurement.timestamp_ms = timestamp_ms;
        measurement.position_ned_m = Vector3{north_m, 0.0, 0.0};
        measurement.velocity_ned_mps = Vector3{speed_mps, 0.0, 0.0};
        measurement.has_position = true;
        measurement.has_velocity = true;
        measurement.useful = true;
        measurement.hdop = 1.0;
        measurement.satellites_used = 12;
        return measurement;
    };

    ReplayDataset dataset{};
    dataset.local_gnss_measurements.push_back(make_good_fix(0, 0.0, 6.0));
    dataset.local_gnss_measurements.push_back(make_good_fix(1000, 6.0, 6.0));
    dataset.local_gnss_measurements.push_back(make_good_fix(1500, 9.0, 6.0));

    ReplayRunnerConfig replay_config{};
    replay_config.enable_wheel_speed_update = false;
    replay_config.enable_nhc = false;
    replay_config.enable_static_constraint = false;
    replay_config.filter.enable_gnss_recovery_warmup = false;
    replay_config.filter.enable_gnss_reacquisition = false;
    replay_config.filter.enable_tilt_leveling = false;
    replay_config.filter.enable_static_tilt_update = false;

    ShortOutageEvaluatorConfig evaluator_config{};
    evaluator_config.horizons_s = {1.0};
    evaluator_config.start_stride_s = 0.1;
    evaluator_config.reference_max_hdop = 2.0;
    evaluator_config.reference_min_satellites = 8;
    evaluator_config.reference_min_speed_mps = 5.0;
    evaluator_config.reference_max_delay_s = 1.5;
    evaluator_config.reference_average_window_s = 0.6;
    evaluator_config.reference_average_max_fix_count = 2;

    const auto results = EvaluateShortOutages(
        dataset,
        replay_config,
        evaluator_config,
        false
    );

    Require(results.size() == 1, "synthetic short-outage test should produce one window");
    const auto& result = results.front();

    Require(
        result.reference_fix_count == 2,
        "reference averaging should use both good GNSS fixes inside the averaging window"
    );
    Require(
        result.reference_timestamp_ms == 1000,
        "reference timestamp should stay at the first qualifying GNSS fix"
    );
    Require(
        result.reference_window_end_timestamp_ms == 1500,
        "reference averaging window should report the last fix actually used"
    );
    Require(
        std::abs(result.ref_n_m - 6.0) < 1e-9,
        "future GNSS fix should be back-projected before averaging so the reference north stays at 6 m"
    );
    Require(
        std::abs(result.ref_e_m) < 1e-9,
        "back-projected averaged reference east should stay at zero in this 1D test"
    );
}

}  // namespace

int main() {
    try {
        TestStaticTiltUpdateReducesTiltError();
        TestStaticTiltHardResetPreservesYaw();
        TestStaticGravityUpdateUsesAccelBiasToReduceFalseTilt();
        TestTiltLevelingKalmanUpdateReducesLowDynamicTiltError();
        TestTiltLevelingSkipsDuringGnssOutage();
        TestTiltLevelingRejectsHighForwardAcceleration();
        TestForwardAccelPropagationIntegratesForwardSpeedBetweenWheelUpdates();
        TestForwardAccelPropagationSkipsWhenWheelIsStale();
        TestRealtimeFusionHappyPathProducesUnifiedOutput();
        TestRealtimeFusionYawMountResidualEstimatorUpdates();
        TestGnssRecoveryWarmupSkipsEdgeFixes();
        TestGnssRecoverySoftStartHoldsVelocityAndCourse();
        TestGnssRecoverySoftStartReleasesVelocityAndCourseForLowPositionNis();
        TestGnssRecoverySoftStartDoesNotLoosenPositionGate();
        TestGnssPositionAlignmentAssistStrengthensLargeConsistentOffsetCorrection();
        TestGnssPositionAlignmentAssistWithoutCourseTriggersAtLowSpeed();
        TestGnssPositionAlignmentAssistNearStaticTriggers();
        TestGnssOutageEntryYawPrelockUsesLastHealthyCourse();
        TestGnssOutageEntryYawPrelockSkipsHighDynamicTurn();
        TestGnssRecoveryConfidenceReleaseCanUnlockVelocityAndCourse();
        TestNhcAdaptiveNoiseRelaxesHighTurnConstraint();
        TestNhcMotionGateSkipsHighTurnConstraint();
        TestNhcOutageAwareInitialHoldSkipsEarlyOutage();
        TestWheelLeverArmCompensationUsesVehicleReferenceForwardSpeed();
        TestDefaultWheelSanityThresholdAllowsHighwaySpeed();
        TestNhcDoesNotDriveTiltInYawOnlyTiltHoldMode();
        TestGnssCourseYawOnlyUpdateDoesNotPullVelocity();
        TestGnssPositionAndVelocityUpdatesDoNotDriveOdoScaleWhenProtected();
        TestShortOutageReferenceAverageBackProjectsFutureGnss();
        std::cout << "ins_fusion_core_smoke_tests: all checks passed\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "ins_fusion_core_smoke_tests: failure: " << exception.what() << '\n';
        return 1;
    }
}
