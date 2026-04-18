#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace ins_fusion::core {

inline constexpr std::size_t kVehicleEskfErrorStateDim = 17;

struct Vector3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Quaternion {
    double w{1.0};
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

enum class GnssQualityLevel : std::uint8_t {
    kInvalid = 0,
    kAutonomous = 1,
    kDifferential = 2,
    kFloatRtk = 4,
    kFixedRtk = 5,
    kUnknown = 255,
};

struct ImuSample {
    std::int64_t timestamp_ms{0};
    Vector3 gyro_radps{};
    Vector3 accel_mps2{};
    bool valid{true};
};

struct WheelSpeedSample {
    std::int64_t timestamp_ms{0};
    double speed_mps{0.0};
    bool valid{true};
};

struct GnssFix {
    std::int64_t timestamp_ms{0};
    double latitude_deg{0.0};
    double longitude_deg{0.0};
    double altitude_m{0.0};
    double speed_mps{0.0};
    double course_deg{0.0};
    double hdop{0.0};
    double vdop{0.0};
    double pdop{0.0};
    int satellites_used{0};
    double snr_mean{0.0};
    bool useful{false};
    GnssQualityLevel quality{GnssQualityLevel::kInvalid};
};

// The filter consumes GNSS in a local frame after projection from WGS84.
struct LocalGnssMeasurement {
    std::int64_t timestamp_ms{0};
    Vector3 position_ned_m{};
    Vector3 velocity_ned_mps{};
    bool has_position{false};
    bool has_velocity{false};
    bool useful{false};
    double hdop{0.0};
    int satellites_used{0};
    GnssQualityLevel quality{GnssQualityLevel::kInvalid};
};

struct NominalState3D {
    std::int64_t timestamp_ms{0};
    Vector3 position_ned_m{};
    Vector3 velocity_ned_mps{};
    Quaternion q_nb{};
    Vector3 gyro_bias_radps{};
    Vector3 accel_bias_mps2{};
    double odo_scale{1.0};
    // 第一阶段先把它定义成“GNSS course / yaw 参考链的小偏差状态”。
    //
    // 这里故意不把它直接解释成“完整安装角外参已经在线标定好了”，
    // 因为当前版本还没有把它接进 IMU 连续传播链。
    // 这一版它主要服务三件事：
    // 1. GNSS course 伪航向量测
    // 2. GNSS outage 入口 pre-lock
    // 3. GNSS 恢复后的 reacq reset
    //
    // 大白话：
    // - 先把“course 参考和内部 yaw 参考之间那点慢偏差”正式建成一个状态
    // - 但先别让它每一帧都去改 IMU 外参旋转
    double yaw_mount_residual_rad{0.0};
    bool initialized{false};
};

struct ErrorStateSnapshot {
    std::array<double, kVehicleEskfErrorStateDim> dx{};
    std::array<double, kVehicleEskfErrorStateDim * kVehicleEskfErrorStateDim> covariance{};
};

struct UpdateUsageFlags {
    bool imu_propagated{false};
    bool wheel_applied{false};
    bool gnss_position_applied{false};
    bool gnss_velocity_applied{false};
    bool gnss_course_applied{false};
    bool nhc_applied{false};
    bool static_zero_applied{false};
    bool measurement_rejected{false};
};

enum class ReplayEventKind : std::uint8_t {
    kImu = 0,
    kWheelSpeed = 1,
    kGnssPosition = 2,
};

enum class FusionInputKind : std::uint8_t {
    kImu = 0,
    kWheelSpeed = 1,
    kGnssPosition = 2,
};

struct ScalarMeasurementDebug {
    bool attempted{false};
    bool accepted{false};
    double measured{0.0};
    double predicted{0.0};
    double innovation{0.0};
    double nis{0.0};
    double gate{0.0};
};

struct VectorMeasurementDebug {
    bool attempted{false};
    bool accepted{false};
    Vector3 measured{};
    Vector3 predicted{};
    Vector3 innovation{};
    double nis{0.0};
    double gate{0.0};
};

struct StaticDetectionDebug {
    bool detected{false};
    double wheel_speed_mps{0.0};
    double accel_abs_error_mps2{0.0};
    double gyro_abs_radps{0.0};
};

struct TiltLevelingDebug {
    bool candidate{false};
    bool applied{false};
    double accel_abs_error_mps2{0.0};
    double gyro_abs_radps{0.0};
    double nis{0.0};
    double gate{0.0};
};

struct ForwardAccelPropagationDebug {
    bool candidate{false};
    bool applied{false};
    double wheel_age_s{0.0};
    double forward_linear_accel_mps2{0.0};
};

struct MotionContextDebug {
    bool gnss_outage_active{false};
    bool static_candidate{false};
    bool low_dynamic_tilt_candidate{false};
    bool high_dynamic_turn{false};
    bool nhc_outage_initial_hold_active{false};
    double gnss_outage_duration_s{0.0};
    double wheel_speed_mps{0.0};
    double effective_speed_mps{0.0};
    double accel_abs_error_mps2{0.0};
    double longitudinal_accel_mps2{0.0};
    double lateral_accel_mps2{0.0};
    double vertical_accel_mps2{0.0};
    double gyro_abs_radps{0.0};
    double yaw_rate_radps{0.0};
};

struct PolicyDecisionDebug {
    bool allow_nhc{false};
    bool allow_tilt_leveling{false};
    double nhc_lateral_noise_scale{1.0};
    double nhc_vertical_noise_scale{1.0};
};

struct FilterDebugRecord {
    std::int64_t timestamp_ms{0};
    ReplayEventKind event_kind{ReplayEventKind::kImu};
    std::array<double, kVehicleEskfErrorStateDim> covariance_diag{};
    double current_forward_speed_mps{0.0};
    double current_lateral_speed_mps{0.0};
    double current_vertical_speed_mps{0.0};
    Vector3 imu_body_gyro_radps{};
    Vector3 imu_body_accel_mps2{};
    StaticDetectionDebug static_detection{};
    TiltLevelingDebug tilt_leveling{};
    ForwardAccelPropagationDebug forward_accel_propagation{};
    MotionContextDebug motion_context{};
    PolicyDecisionDebug policy_decision{};
    VectorMeasurementDebug gnss_position{};
    VectorMeasurementDebug gnss_velocity{};
    VectorMeasurementDebug nhc_velocity{};
    ScalarMeasurementDebug gnss_course{};
    ScalarMeasurementDebug wheel_speed{};
    VectorMeasurementDebug static_zero_velocity{};
    VectorMeasurementDebug static_gyro_bias{};
    VectorMeasurementDebug static_tilt{};
};

struct ReplayStepResult {
    std::int64_t event_timestamp_ms{0};
    ReplayEventKind event_kind{ReplayEventKind::kImu};
    NominalState3D state{};
    UpdateUsageFlags flags{};
    FilterDebugRecord debug{};
    std::string note{};
};

using ReplayEventPayload = std::variant<ImuSample, WheelSpeedSample, LocalGnssMeasurement>;

struct ReplayEvent {
    std::int64_t timestamp_ms{0};
    ReplayEventKind kind{ReplayEventKind::kImu};
    ReplayEventPayload payload{};
};

struct ReplayDataset {
    std::vector<ImuSample> imu_samples{};
    std::vector<WheelSpeedSample> wheel_speed_samples{};
    std::vector<GnssFix> gnss_fixes{};
    std::vector<LocalGnssMeasurement> local_gnss_measurements{};
    std::vector<ReplayEvent> events{};
};

struct ReplayHistory {
    std::vector<ReplayStepResult> steps{};
};

struct NavSolution {
    std::int64_t timestamp_ms{0};
    Vector3 position_ned_m{};
    Vector3 velocity_ned_mps{};
    Quaternion q_nb{};
    double roll_rad{0.0};
    double pitch_rad{0.0};
    double yaw_rad{0.0};
    double forward_speed_mps{0.0};
    double lateral_speed_mps{0.0};
    double vertical_speed_mps{0.0};
    bool initialized{false};
};

struct FusionModeStatus {
    bool gnss_outage_active{false};
    bool static_candidate{false};
    bool low_dynamic_tilt_candidate{false};
    bool high_dynamic_turn{false};
    bool nhc_outage_initial_hold_active{false};
    bool allow_nhc{false};
    bool allow_tilt_leveling{false};
    bool yaw_mount_residual_candidate{false};
    bool yaw_mount_residual_valid{false};
    int yaw_mount_residual_consecutive_hits{0};
    double yaw_mount_residual_estimate_rad{0.0};
    bool yaw_mount_feedback_active{false};
    double yaw_mount_feedback_rad{0.0};
    double yaw_mount_feedback_age_s{0.0};
    // 这是滤波器内部显式状态，不再只是 RealtimeFusion 外层的观察量。
    double yaw_mount_state_rad{0.0};
    double yaw_mount_state_std_rad{0.0};
};

struct FusionOutput {
    FusionInputKind input_kind{FusionInputKind::kImu};
    NavSolution solution{};
    FusionModeStatus mode{};
    UpdateUsageFlags flags{};
    FilterDebugRecord debug{};
    std::string note{};
};

struct FusionHistory {
    std::vector<FusionOutput> outputs{};
};

}  // namespace ins_fusion::core
