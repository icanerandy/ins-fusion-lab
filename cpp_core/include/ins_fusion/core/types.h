#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace ins_fusion::core {

inline constexpr std::size_t kVehicleEskfErrorStateDim = 21;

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
    // 这里保存的是 GNSS 原始量测在 local NED 下的数值。
    //
    // 物理上它通常更接近“GNSS 天线点”：
    // - position 是天线点位置
    // - velocity 是天线点速度
    //
    // 但滤波器真正按哪个参考点去解释，
    // 由外层 measurement-model bundle 和配置决定：
    // - 设备点
    // - 车辆参考点
    // - 外部天线点
    //
    // 大白话：
    // - 这一层先只负责把 GNSS 原始数据送进来
    // - 具体这条数据代表“车上哪个点”，后面再通过几何去翻译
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
    // 当前 nominal state 的位置/速度统一定义在“设备点 / IMU 点”。
    //
    // GNSS 原始量测不一定就在这个点上：
    // - 如果 GNSS 天线和设备点重合，更新可以直接落到这里
    // - 如果 GNSS 量的是外部天线点或车辆参考点，
    //   就先通过几何换算回设备点，再更新 nominal
    //
    // wheel / NHC 则相反：
    // - 它们更像在车辆参考点上成立
    // - 所以会从设备点 nominal 先投影到车辆参考点再工作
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
    // 19A 第一版只把 vehicle reference lever-arm 的 x/y 当成慢状态。
    //
    // 这里的语义仍然是：
    // - 车辆约束更像在哪个参考点上成立
    // - 设备/IMU 相对这个参考点有一个前向/右向偏移
    //
    // 大白话：
    // - 车转弯时，设备点会因为“离车体参考点有点远”而多出一份刚体速度
    // - 这两个状态就是让滤波器慢慢学会“这个前后/左右偏了多少”
    //
    // 当前 19A 只让它们进入 wheel / NHC 量测链。
    double lever_arm_x_m{0.0};
    double lever_arm_y_m{0.0};
    // 设备点 / IMU 点到 GNSS 外部天线点的 x/y 平面偏移慢状态。
    //
    // 当前阶段只先做 x/y：
    // - x/y 在车载平面转弯工况下更容易从 GNSS velocity 看出来
    // - z 先继续沿用固定配置，避免把问题一次扩得太重
    //
    // 大白话：
    // - 先让滤波器慢慢学“GNSS 天线相对 IMU 前后/左右差了多少”
    // - 但先别一上来连上下高度一起在线估
    double device_to_gnss_antenna_x_m{0.0};
    double device_to_gnss_antenna_y_m{0.0};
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
    // 记录这条量测自己那一步 Kalman update 提出的误差态校正量。
    //
    // 大白话：
    // - position update 和 velocity update 是分两步顺序执行的
    // - 这里就是把“这一步单独想改多少”留档
    // - 方便后面追责：到底是谁把状态往哪边推了
    std::array<double, kVehicleEskfErrorStateDim> correction_dx{};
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
    // 这一组是“当前由 nominal state 推出来的车辆参考点解”。
    //
    // 大白话：
    // - state.position / state.velocity 仍然是设备点
    // - 这里额外给出把 lever-arm 几何折回去后的车辆参考点位置/速度
    Vector3 current_vehicle_reference_position_ned_m{};
    Vector3 current_vehicle_reference_velocity_ned_mps{};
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
    // `position_ned_m` / `velocity_ned_mps` 继续保留为设备点解。
    //
    // 为了兼容现有脚本和输出格式，这里不改老字段名；
    // 但后面新增一组 `vehicle_reference_*` 字段，把参考点语义显式补出来。
    Vector3 position_ned_m{};
    Vector3 velocity_ned_mps{};
    Vector3 vehicle_reference_position_ned_m{};
    Vector3 vehicle_reference_velocity_ned_mps{};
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
    // 19A 第一版的 lever-arm x/y 显式状态与标准差。
    double lever_arm_x_state_m{0.0};
    double lever_arm_y_state_m{0.0};
    double lever_arm_x_state_std_m{0.0};
    double lever_arm_y_state_std_m{0.0};
    // GNSS 外部天线点相对设备点的 x/y 显式状态与标准差。
    double device_to_gnss_antenna_x_state_m{0.0};
    double device_to_gnss_antenna_y_state_m{0.0};
    double device_to_gnss_antenna_x_state_std_m{0.0};
    double device_to_gnss_antenna_y_state_std_m{0.0};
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
