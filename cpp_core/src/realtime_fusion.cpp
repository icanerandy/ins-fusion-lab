#include "ins_fusion/app/realtime_fusion.h"

#include <algorithm>
#include <cmath>

namespace ins_fusion::app {
namespace {

template <typename MeasurementDebug>
void MergeMeasurementDebug(MeasurementDebug* target, const MeasurementDebug& source) {
    if (source.attempted || source.accepted || source.gate != 0.0) {
        *target = source;
    }
}

void MergeForwardAccelDebug(
    core::ForwardAccelPropagationDebug* target,
    const core::ForwardAccelPropagationDebug& source
) {
    if (source.candidate ||
        source.applied ||
        source.wheel_age_s != 0.0 ||
        source.forward_linear_accel_mps2 != 0.0) {
        *target = source;
    }
}

void MergeStaticDetectionDebug(
    core::StaticDetectionDebug* target,
    const core::StaticDetectionDebug& source
) {
    if (source.detected ||
        source.wheel_speed_mps != 0.0 ||
        source.accel_abs_error_mps2 != 0.0 ||
        source.gyro_abs_radps != 0.0) {
        *target = source;
    }
}

void MergeMotionContextDebug(
    core::MotionContextDebug* target,
    const core::MotionContextDebug& source
) {
    if (source.gnss_outage_active ||
        source.static_candidate ||
        source.low_dynamic_tilt_candidate ||
        source.high_dynamic_turn ||
        source.nhc_outage_initial_hold_active ||
        source.gnss_outage_duration_s != 0.0 ||
        source.wheel_speed_mps != 0.0 ||
        source.effective_speed_mps != 0.0 ||
        source.accel_abs_error_mps2 != 0.0 ||
        source.longitudinal_accel_mps2 != 0.0 ||
        source.lateral_accel_mps2 != 0.0 ||
        source.vertical_accel_mps2 != 0.0 ||
        source.gyro_abs_radps != 0.0 ||
        source.yaw_rate_radps != 0.0) {
        *target = source;
    }
}

void MergePolicyDecisionDebug(
    core::PolicyDecisionDebug* target,
    const core::PolicyDecisionDebug& source
) {
    if (source.allow_nhc ||
        source.allow_tilt_leveling ||
        source.nhc_lateral_noise_scale != 1.0 ||
        source.nhc_vertical_noise_scale != 1.0) {
        *target = source;
    }
}

core::ReplayStepResult MergeResults(
    const core::ReplayStepResult& first,
    const core::ReplayStepResult& second
) {
    core::ReplayStepResult merged = second;
    merged.event_timestamp_ms = second.event_timestamp_ms != 0
        ? second.event_timestamp_ms
        : first.event_timestamp_ms;
    merged.event_kind = second.event_kind;
    merged.flags.imu_propagated = first.flags.imu_propagated || second.flags.imu_propagated;
    merged.flags.wheel_applied = first.flags.wheel_applied || second.flags.wheel_applied;
    merged.flags.gnss_position_applied =
        first.flags.gnss_position_applied || second.flags.gnss_position_applied;
    merged.flags.gnss_velocity_applied =
        first.flags.gnss_velocity_applied || second.flags.gnss_velocity_applied;
    merged.flags.gnss_course_applied =
        first.flags.gnss_course_applied || second.flags.gnss_course_applied;
    merged.flags.nhc_applied = first.flags.nhc_applied || second.flags.nhc_applied;
    merged.flags.static_zero_applied =
        first.flags.static_zero_applied || second.flags.static_zero_applied;
    merged.flags.measurement_rejected =
        first.flags.measurement_rejected || second.flags.measurement_rejected;

    if (!first.note.empty() && !second.note.empty()) {
        merged.note = first.note + " | " + second.note;
    } else if (!first.note.empty()) {
        merged.note = first.note;
    }

    merged.debug = first.debug;
    if (second.debug.timestamp_ms != 0) {
        merged.debug.timestamp_ms = second.debug.timestamp_ms;
        merged.debug.event_kind = second.debug.event_kind;
        merged.debug.covariance_diag = second.debug.covariance_diag;
        merged.debug.current_forward_speed_mps = second.debug.current_forward_speed_mps;
        merged.debug.current_lateral_speed_mps = second.debug.current_lateral_speed_mps;
        merged.debug.current_vertical_speed_mps = second.debug.current_vertical_speed_mps;
        merged.debug.current_vehicle_reference_position_ned_m =
            second.debug.current_vehicle_reference_position_ned_m;
        merged.debug.current_vehicle_reference_velocity_ned_mps =
            second.debug.current_vehicle_reference_velocity_ned_mps;
    }

    MergeStaticDetectionDebug(&merged.debug.static_detection, second.debug.static_detection);
    MergeMotionContextDebug(&merged.debug.motion_context, second.debug.motion_context);
    MergePolicyDecisionDebug(&merged.debug.policy_decision, second.debug.policy_decision);
    MergeMeasurementDebug(&merged.debug.gnss_position, second.debug.gnss_position);
    MergeMeasurementDebug(&merged.debug.gnss_velocity, second.debug.gnss_velocity);
    MergeMeasurementDebug(&merged.debug.nhc_velocity, second.debug.nhc_velocity);
    MergeMeasurementDebug(&merged.debug.gnss_course, second.debug.gnss_course);
    MergeMeasurementDebug(&merged.debug.wheel_speed, second.debug.wheel_speed);
    MergeForwardAccelDebug(&merged.debug.forward_accel_propagation, second.debug.forward_accel_propagation);
    MergeMeasurementDebug(&merged.debug.static_zero_velocity, second.debug.static_zero_velocity);
    MergeMeasurementDebug(&merged.debug.static_gyro_bias, second.debug.static_gyro_bias);
    MergeMeasurementDebug(&merged.debug.static_tilt, second.debug.static_tilt);
    return merged;
}

double YawFromQuaternion(const core::Quaternion& q) {
    return std::atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    );
}

std::pair<double, double> RollPitchFromQuaternion(const core::Quaternion& q) {
    const double sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
    const double cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
    const double roll_rad = std::atan2(sinr_cosp, cosr_cosp);

    const double sinp = 2.0 * (q.w * q.y - q.z * q.x);
    double pitch_rad = 0.0;
    if (std::abs(sinp) >= 1.0) {
        pitch_rad = std::copysign(3.14159265358979323846 / 2.0, sinp);
    } else {
        pitch_rad = std::asin(sinp);
    }
    return {roll_rad, pitch_rad};
}

}  // namespace

RealtimeFusion::RealtimeFusion(RealtimeFusionConfig config)
    : config_(config), filter_(config.filter) {}

void RealtimeFusion::Reset() {
    filter_.Reset();
    latest_wheel_sample_ = {};
    has_latest_wheel_sample_ = false;
    last_output_ = {};
    last_motion_context_ = {};
    has_last_motion_context_ = false;
    yaw_mount_residual_estimate_rad_ = 0.0;
    yaw_mount_residual_consecutive_hits_ = 0;
    yaw_mount_feedback_active_ = false;
    yaw_mount_feedback_rad_ = 0.0;
    yaw_mount_feedback_timestamp_ms_ = 0;
}

core::FusionOutput RealtimeFusion::ProcessImu(const core::ImuSample& imu_sample) {
    RefreshYawMountResidualFeedback(imu_sample.timestamp_ms);
    PushYawMountResidualFeedbackToFilter();

    auto merged = filter_.Predict(imu_sample);
    if (has_latest_wheel_sample_ && config_.enable_nhc) {
        merged = MergeResults(
            merged,
            filter_.UpdateNhcConstraint(imu_sample.timestamp_ms, latest_wheel_sample_, imu_sample)
        );
    }
    if (has_latest_wheel_sample_ && config_.enable_static_constraint) {
        merged = MergeResults(
            merged,
            filter_.UpdateStaticConstraint(imu_sample, latest_wheel_sample_)
        );
    }
    last_output_ = BuildOutput(core::FusionInputKind::kImu, merged);
    last_motion_context_ = last_output_.debug.motion_context;
    has_last_motion_context_ = true;
    return last_output_;
}

core::FusionOutput RealtimeFusion::ProcessWheelSpeed(const core::WheelSpeedSample& wheel_sample) {
    RefreshYawMountResidualFeedback(wheel_sample.timestamp_ms);
    PushYawMountResidualFeedbackToFilter();

    latest_wheel_sample_ = wheel_sample;
    has_latest_wheel_sample_ = true;

    core::ReplayStepResult result{};
    if (config_.enable_wheel_speed_update) {
        result = filter_.UpdateWheelSpeed(wheel_sample);
    } else {
        result.event_timestamp_ms = wheel_sample.timestamp_ms;
        result.event_kind = core::ReplayEventKind::kWheelSpeed;
        result.state = filter_.state();
        result.note = "wheel-speed update disabled in realtime config";
    }
    last_output_ = BuildOutput(core::FusionInputKind::kWheelSpeed, result);
    return last_output_;
}

core::FusionOutput RealtimeFusion::ProcessGnss(const core::LocalGnssMeasurement& gnss) {
    // 先把“上一时刻已经确认有效的慢反馈”推给底层滤波器。
    //
    // 这样能保证：
    // 1. 当前这帧 GNSS 如果正好触发 outage-entry pre-lock / re-acquire reset，
    //    用到的是上一阶段已经积累好的慢反馈
    // 2. 同一帧新算出来的残差，不会立刻反作用到自己这一帧
    //
    // 大白话：
    // - 这一帧先用旧结论
    // - 新结论留给下一帧再用
    RefreshYawMountResidualFeedback(gnss.timestamp_ms);
    PushYawMountResidualFeedbackToFilter();

    core::ReplayStepResult result{};
    if (config_.enable_gnss_position_update) {
        result = filter_.UpdateGnssPosition(gnss);
    } else {
        result.event_timestamp_ms = gnss.timestamp_ms;
        result.event_kind = core::ReplayEventKind::kGnssPosition;
        result.state = filter_.state();
        result.note = "gnss-position update disabled in realtime config";
    }
    last_output_ = BuildOutput(core::FusionInputKind::kGnssPosition, result);

    const bool allow_legacy_yaw_mount_path =
        !config_.filter.enable_yaw_mount_residual_state;
    bool residual_candidate = false;
    if (allow_legacy_yaw_mount_path &&
        config_.enable_yaw_mount_residual_estimator &&
        result.debug.gnss_course.accepted &&
        gnss.has_velocity &&
        has_last_motion_context_ &&
        std::abs(result.debug.gnss_course.innovation) <=
            config_.yaw_mount_residual_estimator_max_abs_course_innovation_rad) {
        const double gnss_speed_mps =
            std::hypot(gnss.velocity_ned_mps.x, gnss.velocity_ned_mps.y);
        const double wheel_speed_mps =
            has_latest_wheel_sample_ ? latest_wheel_sample_.speed_mps : 0.0;
        const bool speed_ok =
            gnss_speed_mps >= config_.yaw_mount_residual_estimator_min_speed_mps &&
            (!has_latest_wheel_sample_ ||
             std::abs(wheel_speed_mps - gnss_speed_mps) <=
                 config_.yaw_mount_residual_estimator_max_speed_diff_mps);
        const bool motion_ok =
            std::abs(last_motion_context_.yaw_rate_radps) <=
                config_.yaw_mount_residual_estimator_max_abs_yaw_rate_radps &&
            std::abs(last_motion_context_.lateral_accel_mps2) <=
                config_.yaw_mount_residual_estimator_max_abs_lateral_accel_mps2;

        residual_candidate = speed_ok && motion_ok;
        if (residual_candidate) {
            ++yaw_mount_residual_consecutive_hits_;
            const double alpha = std::clamp(
                config_.yaw_mount_residual_estimator_alpha,
                0.0,
                1.0
            );
            yaw_mount_residual_estimate_rad_ =
                std::clamp(
                    (1.0 - alpha) * yaw_mount_residual_estimate_rad_ +
                    alpha * result.debug.gnss_course.innovation,
                    -config_.yaw_mount_residual_estimator_max_abs_estimate_rad,
                    config_.yaw_mount_residual_estimator_max_abs_estimate_rad
                );
            if (!last_output_.note.empty()) {
                last_output_.note += " | ";
            }
            last_output_.note +=
                "update yaw mount residual estimate to " +
                std::to_string(yaw_mount_residual_estimate_rad_);
        } else {
            yaw_mount_residual_consecutive_hits_ = 0;
        }
    } else if (allow_legacy_yaw_mount_path &&
               config_.enable_yaw_mount_residual_estimator) {
        yaw_mount_residual_consecutive_hits_ = 0;
    } else if (!allow_legacy_yaw_mount_path) {
        // 一旦显式 yaw_mount_state 开启，就先把 legacy 估计链整体关掉。
        //
        // 原因很直接：
        // - 当前阶段不希望“同一条慢偏差”既在滤波器状态里修一次
        // - 又在 RealtimeFusion 外层 feedback 里再修一次
        //
        // 先明确单一路径，等后面真要做 state-vs-legacy 对照时，
        // 再单独给观察模式加开关。
        yaw_mount_residual_estimate_rad_ = 0.0;
        yaw_mount_residual_consecutive_hits_ = 0;
    }

    UpdateYawMountResidualFeedback(gnss.timestamp_ms);
    PushYawMountResidualFeedbackToFilter();

    last_output_.mode.yaw_mount_residual_candidate = residual_candidate;
    last_output_.mode.yaw_mount_residual_consecutive_hits =
        yaw_mount_residual_consecutive_hits_;
    last_output_.mode.yaw_mount_residual_valid =
        yaw_mount_residual_consecutive_hits_ >=
        config_.yaw_mount_residual_estimator_min_consecutive_hits;
    last_output_.mode.yaw_mount_residual_estimate_rad =
        yaw_mount_residual_estimate_rad_;
    last_output_.mode.yaw_mount_feedback_active = yaw_mount_feedback_active_;
    last_output_.mode.yaw_mount_feedback_rad = yaw_mount_feedback_rad_;
    if (yaw_mount_feedback_active_ && yaw_mount_feedback_timestamp_ms_ > 0) {
        last_output_.mode.yaw_mount_feedback_age_s = std::max(
            0.0,
            static_cast<double>(gnss.timestamp_ms - yaw_mount_feedback_timestamp_ms_) * 1e-3
        );
    } else {
        last_output_.mode.yaw_mount_feedback_age_s = 0.0;
    }
    last_output_.mode.yaw_mount_state_rad = filter_.state().yaw_mount_residual_rad;
    last_output_.mode.yaw_mount_state_std_rad =
        config_.filter.enable_yaw_mount_residual_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kYawMountResidual,
                      nav::VehicleEskf3D::kYawMountResidual
                  ),
                  0.0
              ))
            : 0.0;
    last_output_.mode.lever_arm_x_state_m = filter_.state().lever_arm_x_m;
    last_output_.mode.lever_arm_y_state_m = filter_.state().lever_arm_y_m;
    last_output_.mode.lever_arm_x_state_std_m =
        config_.filter.enable_vehicle_reference_lever_arm_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kLeverArmX,
                      nav::VehicleEskf3D::kLeverArmX
                  ),
                  0.0
              ))
            : 0.0;
    last_output_.mode.lever_arm_y_state_std_m =
        config_.filter.enable_vehicle_reference_lever_arm_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kLeverArmY,
                      nav::VehicleEskf3D::kLeverArmY
                  ),
                  0.0
              ))
            : 0.0;
    last_output_.mode.device_to_gnss_antenna_x_state_m =
        filter_.state().device_to_gnss_antenna_x_m;
    last_output_.mode.device_to_gnss_antenna_y_state_m =
        filter_.state().device_to_gnss_antenna_y_m;
    last_output_.mode.device_to_gnss_antenna_x_state_std_m =
        config_.filter.enable_device_to_gnss_antenna_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kDeviceToGnssAntennaX,
                      nav::VehicleEskf3D::kDeviceToGnssAntennaX
                  ),
                  0.0
              ))
            : 0.0;
    last_output_.mode.device_to_gnss_antenna_y_state_std_m =
        config_.filter.enable_device_to_gnss_antenna_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kDeviceToGnssAntennaY,
                      nav::VehicleEskf3D::kDeviceToGnssAntennaY
                  ),
                  0.0
              ))
            : 0.0;
    return last_output_;
}

void RealtimeFusion::SetGnssAvailability(bool available, std::int64_t timestamp_ms) {
    filter_.SetGnssAvailability(available, timestamp_ms);
}

core::NavSolution RealtimeFusion::current_solution() const {
    return last_output_.solution;
}

core::FusionModeStatus RealtimeFusion::current_mode() const {
    return last_output_.mode;
}

const nav::VehicleEskf3D& RealtimeFusion::filter() const {
    return filter_;
}

void RealtimeFusion::RefreshYawMountResidualFeedback(std::int64_t timestamp_ms) {
    if (!config_.enable_yaw_mount_residual_feedback ||
        config_.filter.enable_yaw_mount_residual_state) {
        yaw_mount_feedback_active_ = false;
        yaw_mount_feedback_rad_ = 0.0;
        yaw_mount_feedback_timestamp_ms_ = 0;
        return;
    }

    if (!yaw_mount_feedback_active_ || yaw_mount_feedback_timestamp_ms_ <= 0) {
        return;
    }

    const double age_s = std::max(
        0.0,
        static_cast<double>(timestamp_ms - yaw_mount_feedback_timestamp_ms_) * 1e-3
    );
    if (age_s > config_.yaw_mount_residual_feedback_max_age_s) {
        yaw_mount_feedback_active_ = false;
        yaw_mount_feedback_rad_ = 0.0;
        yaw_mount_feedback_timestamp_ms_ = 0;
    }
}

void RealtimeFusion::UpdateYawMountResidualFeedback(std::int64_t timestamp_ms) {
    if (!config_.enable_yaw_mount_residual_feedback ||
        config_.filter.enable_yaw_mount_residual_state) {
        yaw_mount_feedback_active_ = false;
        yaw_mount_feedback_rad_ = 0.0;
        yaw_mount_feedback_timestamp_ms_ = 0;
        return;
    }

    if (yaw_mount_residual_consecutive_hits_ <
        config_.yaw_mount_residual_estimator_min_consecutive_hits) {
        return;
    }

    const double target_feedback_rad = std::clamp(
        std::clamp(config_.yaw_mount_residual_feedback_scale, 0.0, 1.0) *
            yaw_mount_residual_estimate_rad_,
        -config_.yaw_mount_residual_feedback_max_abs_rad,
        config_.yaw_mount_residual_feedback_max_abs_rad
    );
    const double alpha = std::clamp(
        config_.yaw_mount_residual_feedback_alpha,
        0.0,
        1.0
    );

    if (!yaw_mount_feedback_active_ || yaw_mount_feedback_timestamp_ms_ <= 0) {
        yaw_mount_feedback_rad_ = target_feedback_rad;
    } else {
        yaw_mount_feedback_rad_ =
            (1.0 - alpha) * yaw_mount_feedback_rad_ +
            alpha * target_feedback_rad;
        yaw_mount_feedback_rad_ = std::clamp(
            yaw_mount_feedback_rad_,
            -config_.yaw_mount_residual_feedback_max_abs_rad,
            config_.yaw_mount_residual_feedback_max_abs_rad
        );
    }

    yaw_mount_feedback_active_ = true;
    yaw_mount_feedback_timestamp_ms_ = timestamp_ms;
}

void RealtimeFusion::PushYawMountResidualFeedbackToFilter() {
    const bool legacy_feedback_active =
        !config_.filter.enable_yaw_mount_residual_state &&
        yaw_mount_feedback_active_;
    filter_.SetGnssCourseYawReferenceFeedback(
        legacy_feedback_active ? yaw_mount_feedback_rad_ : 0.0,
        legacy_feedback_active
    );
}

core::FusionOutput RealtimeFusion::BuildOutput(
    core::FusionInputKind input_kind,
    const core::ReplayStepResult& step_result
) const {
    core::FusionOutput output{};
    output.input_kind = input_kind;
    output.flags = step_result.flags;
    output.debug = step_result.debug;
    output.note = step_result.note;

    const auto& state = step_result.state;
    output.solution.timestamp_ms = state.timestamp_ms;
    output.solution.position_ned_m = state.position_ned_m;
    output.solution.velocity_ned_mps = state.velocity_ned_mps;
    output.solution.vehicle_reference_position_ned_m =
        filter_.current_vehicle_reference_position_ned_m();
    output.solution.vehicle_reference_velocity_ned_mps =
        filter_.current_vehicle_reference_velocity_ned_mps();
    output.solution.q_nb = state.q_nb;
    const auto [roll_rad, pitch_rad] = RollPitchFromQuaternion(state.q_nb);
    output.solution.roll_rad = roll_rad;
    output.solution.pitch_rad = pitch_rad;
    output.solution.yaw_rad = YawFromQuaternion(state.q_nb);
    output.solution.forward_speed_mps = step_result.debug.current_forward_speed_mps;
    output.solution.lateral_speed_mps = step_result.debug.current_lateral_speed_mps;
    output.solution.vertical_speed_mps = step_result.debug.current_vertical_speed_mps;
    output.solution.initialized = state.initialized;

    output.mode.gnss_outage_active = step_result.debug.motion_context.gnss_outage_active;
    output.mode.static_candidate = step_result.debug.motion_context.static_candidate;
    output.mode.low_dynamic_tilt_candidate =
        step_result.debug.motion_context.low_dynamic_tilt_candidate;
    output.mode.high_dynamic_turn = step_result.debug.motion_context.high_dynamic_turn;
    output.mode.nhc_outage_initial_hold_active =
        step_result.debug.motion_context.nhc_outage_initial_hold_active;
    output.mode.allow_nhc = step_result.debug.policy_decision.allow_nhc;
    output.mode.allow_tilt_leveling = step_result.debug.policy_decision.allow_tilt_leveling;
    output.mode.yaw_mount_residual_consecutive_hits = yaw_mount_residual_consecutive_hits_;
    output.mode.yaw_mount_residual_valid =
        yaw_mount_residual_consecutive_hits_ >=
        config_.yaw_mount_residual_estimator_min_consecutive_hits;
    output.mode.yaw_mount_residual_estimate_rad = yaw_mount_residual_estimate_rad_;
    output.mode.yaw_mount_feedback_active = yaw_mount_feedback_active_;
    output.mode.yaw_mount_feedback_rad = yaw_mount_feedback_rad_;
    output.mode.yaw_mount_state_rad = state.yaw_mount_residual_rad;
    output.mode.yaw_mount_state_std_rad =
        config_.filter.enable_yaw_mount_residual_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kYawMountResidual,
                      nav::VehicleEskf3D::kYawMountResidual
                  ),
                  0.0
              ))
            : 0.0;
    output.mode.lever_arm_x_state_m = state.lever_arm_x_m;
    output.mode.lever_arm_y_state_m = state.lever_arm_y_m;
    output.mode.lever_arm_x_state_std_m =
        config_.filter.enable_vehicle_reference_lever_arm_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kLeverArmX,
                      nav::VehicleEskf3D::kLeverArmX
                  ),
                  0.0
              ))
            : 0.0;
    output.mode.lever_arm_y_state_std_m =
        config_.filter.enable_vehicle_reference_lever_arm_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kLeverArmY,
                      nav::VehicleEskf3D::kLeverArmY
                  ),
                  0.0
              ))
            : 0.0;
    output.mode.device_to_gnss_antenna_x_state_m = state.device_to_gnss_antenna_x_m;
    output.mode.device_to_gnss_antenna_y_state_m = state.device_to_gnss_antenna_y_m;
    output.mode.device_to_gnss_antenna_x_state_std_m =
        config_.filter.enable_device_to_gnss_antenna_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kDeviceToGnssAntennaX,
                      nav::VehicleEskf3D::kDeviceToGnssAntennaX
                  ),
                  0.0
              ))
            : 0.0;
    output.mode.device_to_gnss_antenna_y_state_std_m =
        config_.filter.enable_device_to_gnss_antenna_xy_state
            ? std::sqrt(std::max(
                  filter_.covariance()(
                      nav::VehicleEskf3D::kDeviceToGnssAntennaY,
                      nav::VehicleEskf3D::kDeviceToGnssAntennaY
                  ),
                  0.0
              ))
            : 0.0;
    if (yaw_mount_feedback_active_ && yaw_mount_feedback_timestamp_ms_ > 0) {
        output.mode.yaw_mount_feedback_age_s = std::max(
            0.0,
            static_cast<double>(state.timestamp_ms - yaw_mount_feedback_timestamp_ms_) * 1e-3
        );
    } else {
        output.mode.yaw_mount_feedback_age_s = 0.0;
    }
    return output;
}

}  // namespace ins_fusion::app
