#pragma once

#include <limits>

#include "ins_fusion/nav/vehicle_eskf_3d.h"

namespace ins_fusion::nav {

// 这一组结构体只负责“恢复策略判定”，不负责具体滤波更新。
//
// 也就是说，它回答的是：
// - 当前还在不在 warmup
// - 当前是不是 soft-start 的第几帧
// - velocity / course 该不该先 hold
// - recovery confidence 分数够不够提前放开 velocity / course
//
// 真正的 GNSS 位置/速度/course 量测方程、NIS 和协方差更新，
// 仍然留在 VehicleEskf3D 里。
struct GnssRecoveryStageDecision {
    bool recovery_warmup_active{false};
    int recovery_fix_index_after_warmup{0};
    bool recovery_soft_start_position_active{false};
    bool hold_velocity_for_soft_start{false};
    bool hold_course_for_soft_start{false};
};

GnssRecoveryStageDecision BuildGnssRecoveryStageDecision(
    const VehicleEskf3DConfig& config,
    int consecutive_stable_fix_count
);

struct GnssRecoveryTrackingInputs {
    bool previous_fix_useful{false};
    int previous_consecutive_stable_fix_count{0};
    bool current_fix_is_stable{false};
};

struct GnssRecoveryTrackingDecision {
    bool recovered_from_unusable{false};
    int next_consecutive_stable_fix_count{0};
    GnssRecoveryStageDecision stage{};
};

GnssRecoveryTrackingDecision AdvanceGnssRecoveryTrackingDecision(
    const VehicleEskf3DConfig& config,
    const GnssRecoveryTrackingInputs& inputs
);

bool IsGnssRecoveryStableFixMeasurement(
    const VehicleEskf3DConfig& config,
    const core::LocalGnssMeasurement& gnss
);

// 同一帧 GNSS 在进入真正 KF 更新前，先做一轮“预检”：
// - 位置创新大不大
// - 速度预览 NIS 好不好
// - course 预览 NIS 好不好
//
// 这个 bundle 的职责就是把这些预检结果收拢成一份共享输入，
// 让 recovery confidence、position alignment assist 等策略
// 基于同一份 preview 数据做判断。
struct GnssPositionPreviewBundle {
    bool gnss_has_velocity{false};
    double gnss_hdop{std::numeric_limits<double>::infinity()};
    int gnss_satellites_used{0};
    double gnss_speed_mps{0.0};
    double position_innovation_norm_m{0.0};
    bool velocity_preview_available{false};
    double velocity_nis_preview{std::numeric_limits<double>::infinity()};
    bool course_preview_available{false};
    double course_nis_preview{std::numeric_limits<double>::infinity()};
};

struct GnssRecoveryConfidenceInputs {
    int recovery_fix_index_after_warmup{0};
    double position_nis{std::numeric_limits<double>::infinity()};
    GnssPositionPreviewBundle preview{};
};

struct GnssRecoveryConfidenceDecision {
    bool release_velocity_and_course_for_low_position_nis{false};
    bool release_velocity_for_confidence{false};
    bool release_course_for_confidence{false};
    int recovery_confidence_score{0};
};

GnssRecoveryConfidenceDecision EvaluateGnssRecoveryConfidenceDecision(
    const VehicleEskf3DConfig& config,
    const GnssRecoveryConfidenceInputs& inputs
);

struct GnssOutageYawPrelockGateInputs {
    bool has_recent_healthy_course_reference{false};
    bool state_initialized{false};
    int consecutive_healthy_course_reference_fixes{0};
    double reference_age_s{std::numeric_limits<double>::infinity()};
    bool has_recent_body_motion_sample{false};
    double motion_age_s{std::numeric_limits<double>::infinity()};
    double abs_yaw_rate_radps{0.0};
    double abs_lateral_accel_mps2{0.0};
    double healthy_course_delta_abs_rad{0.0};
    double healthy_course_innovation_abs_rad{0.0};
};

bool ShouldAttemptGnssOutageEntryYawPrelock(
    const VehicleEskf3DConfig& config,
    const GnssOutageYawPrelockGateInputs& inputs
);

enum class GnssPositionAlignmentAssistMode {
    kNone = 0,
    kNominal = 1,
    kWithoutCourse = 2,
    kNearStatic = 3,
};

struct GnssPositionAlignmentAssistInputs {
    bool recovery_soft_start_position_active{false};
    int previous_consecutive_candidate_count{0};
    GnssPositionPreviewBundle preview{};
};

struct GnssPositionAlignmentAssistDecision {
    int next_consecutive_candidate_count{0};
    GnssPositionAlignmentAssistMode active_mode{
        GnssPositionAlignmentAssistMode::kNone
    };
    double position_std_scale{1.0};
    bool nominal_candidate{false};
    bool without_course_candidate{false};
    bool near_static_candidate{false};
};

GnssPositionAlignmentAssistDecision EvaluateGnssPositionAlignmentAssistDecision(
    const VehicleEskf3DConfig& config,
    const GnssPositionAlignmentAssistInputs& inputs
);

struct GnssPositionPreviewSupervisorInputs {
    bool recovery_soft_start_position_active{false};
    int recovery_fix_index_after_warmup{0};
    int previous_consecutive_candidate_count{0};
    double position_nis{std::numeric_limits<double>::infinity()};
    GnssPositionPreviewBundle preview{};
};

struct GnssPositionPreviewSupervisorDecision {
    GnssPositionAlignmentAssistDecision alignment_assist{};
    GnssRecoveryConfidenceDecision recovery_confidence{};
};

GnssPositionPreviewSupervisorDecision EvaluateGnssPositionPreviewSupervisorDecision(
    const VehicleEskf3DConfig& config,
    const GnssPositionPreviewSupervisorInputs& inputs
);

struct GnssExternalAntennaPositionStateUpdateInputs {
    bool recovery_soft_start_position_active{false};
    int consecutive_stable_fix_count{0};
    double abs_yaw_rate_radps{0.0};
    GnssPositionPreviewBundle preview{};
};

struct GnssExternalAntennaPositionStateUpdateDecision {
    bool allow_position_to_update_device_to_gnss_antenna_xy{false};
};

GnssExternalAntennaPositionStateUpdateDecision
EvaluateGnssExternalAntennaPositionStateUpdateDecision(
    const VehicleEskf3DConfig& config,
    const GnssExternalAntennaPositionStateUpdateInputs& inputs
);

bool IsGnssReacquisitionCandidateMeasurement(
    const VehicleEskf3DConfig& config,
    const core::LocalGnssMeasurement& gnss
);

struct GnssReacquisitionDecisionInputs {
    int consecutive_position_rejects{0};
    int previous_consecutive_candidate_count{0};
    bool gnss_reacquisition_candidate{false};
};

struct GnssReacquisitionDecision {
    int next_consecutive_candidate_count{0};
    bool trigger_reacquisition_reset{false};
};

GnssReacquisitionDecision EvaluateGnssReacquisitionDecision(
    const VehicleEskf3DConfig& config,
    const GnssReacquisitionDecisionInputs& inputs
);

struct GnssRejectedPositionCourseGateInputs {
    bool trigger_reacquisition_reset{false};
    bool hold_course_for_recovery_soft_start{false};
    bool gnss_has_velocity{false};
    double gnss_speed_mps{0.0};
    double gnss_hdop{std::numeric_limits<double>::infinity()};
};

struct GnssRejectedPositionCourseGateDecision {
    bool allow_course_update{false};
    bool should_note_soft_start_skip{false};
};

GnssRejectedPositionCourseGateDecision EvaluateGnssRejectedPositionCourseGateDecision(
    const VehicleEskf3DConfig& config,
    const GnssRejectedPositionCourseGateInputs& inputs
);

struct GnssRejectedPositionHandlingInputs {
    int consecutive_position_rejects{0};
    int previous_consecutive_reacquire_candidate_count{0};
    bool gnss_reacquisition_candidate{false};
    bool hold_course_for_recovery_soft_start{false};
    bool gnss_has_velocity{false};
    double gnss_speed_mps{0.0};
    double gnss_hdop{std::numeric_limits<double>::infinity()};
};

struct GnssRejectedPositionHandlingDecision {
    int next_consecutive_reacquire_candidate_count{0};
    bool trigger_reacquisition_reset{false};
    bool allow_course_update{false};
    bool should_note_soft_start_skip{false};
};

GnssRejectedPositionHandlingDecision EvaluateGnssRejectedPositionHandlingDecision(
    const VehicleEskf3DConfig& config,
    const GnssRejectedPositionHandlingInputs& inputs
);

}  // namespace ins_fusion::nav
