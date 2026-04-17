#include "ins_fusion/app/replay_runner.h"

#include <chrono>
#include <iostream>
#include <sstream>
#include <variant>

namespace ins_fusion::app {
namespace {

template <typename MeasurementDebug>
void MergeMeasurementDebug(MeasurementDebug* target, const MeasurementDebug& source) {
    if (source.attempted || source.accepted || source.gate != 0.0) {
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
    }

    MergeStaticDetectionDebug(&merged.debug.static_detection, second.debug.static_detection);
    MergeMotionContextDebug(&merged.debug.motion_context, second.debug.motion_context);
    MergePolicyDecisionDebug(&merged.debug.policy_decision, second.debug.policy_decision);
    MergeMeasurementDebug(&merged.debug.gnss_position, second.debug.gnss_position);
    MergeMeasurementDebug(&merged.debug.gnss_velocity, second.debug.gnss_velocity);
    MergeMeasurementDebug(&merged.debug.nhc_velocity, second.debug.nhc_velocity);
    MergeMeasurementDebug(&merged.debug.gnss_course, second.debug.gnss_course);
    MergeMeasurementDebug(&merged.debug.wheel_speed, second.debug.wheel_speed);
    MergeMeasurementDebug(&merged.debug.static_zero_velocity, second.debug.static_zero_velocity);
    MergeMeasurementDebug(&merged.debug.static_gyro_bias, second.debug.static_gyro_bias);
    MergeMeasurementDebug(&merged.debug.static_tilt, second.debug.static_tilt);

    return merged;
}

}  // namespace

ReplayRunner::ReplayRunner(ReplayRunnerConfig config)
    : config_(config),
      filter_(config.filter) {}

core::ReplayStepResult ReplayRunner::StepImu(const core::ImuSample& imu_sample) {
    return filter_.Predict(imu_sample);
}

core::ReplayStepResult ReplayRunner::StepWheelSpeed(const core::WheelSpeedSample& wheel_sample) {
    if (!config_.enable_wheel_speed_update) {
        core::ReplayStepResult result{};
        result.event_timestamp_ms = wheel_sample.timestamp_ms;
        result.event_kind = core::ReplayEventKind::kWheelSpeed;
        result.state = filter_.state();
        result.note = "wheel-speed update disabled in replay config";
        return result;
    }
    return filter_.UpdateWheelSpeed(wheel_sample);
}

core::ReplayStepResult ReplayRunner::StepGnssPosition(const core::LocalGnssMeasurement& gnss) {
    if (!config_.enable_gnss_position_update) {
        core::ReplayStepResult result{};
        result.event_timestamp_ms = gnss.timestamp_ms;
        result.event_kind = core::ReplayEventKind::kGnssPosition;
        result.state = filter_.state();
        result.note = "gnss-position update disabled in replay config";
        return result;
    }
    return filter_.UpdateGnssPosition(gnss);
}

core::ReplayStepResult ReplayRunner::StepNhc(
    std::int64_t timestamp_ms,
    const core::WheelSpeedSample& wheel_sample,
    const core::ImuSample& imu_sample
) {
    if (!config_.enable_nhc) {
        core::ReplayStepResult result{};
        result.event_timestamp_ms = timestamp_ms;
        result.event_kind = core::ReplayEventKind::kImu;
        result.state = filter_.state();
        result.note = "NHC disabled in replay config";
        return result;
    }
    return filter_.UpdateNhcConstraint(timestamp_ms, wheel_sample, imu_sample);
}

core::ReplayStepResult ReplayRunner::StepEvent(const core::ReplayEvent& event) {
    switch (event.kind) {
    case core::ReplayEventKind::kImu: {
        const auto& imu_sample = std::get<core::ImuSample>(event.payload);
        auto merged = StepImu(imu_sample);
        if (has_latest_wheel_sample_) {
            merged = MergeResults(
                merged,
                StepNhc(imu_sample.timestamp_ms, latest_wheel_sample_, imu_sample)
            );
            merged = MergeResults(merged, StepStaticCheck(imu_sample, latest_wheel_sample_));
        }
        return merged;
    }
    case core::ReplayEventKind::kWheelSpeed: {
        const auto& wheel_sample = std::get<core::WheelSpeedSample>(event.payload);
        latest_wheel_sample_ = wheel_sample;
        has_latest_wheel_sample_ = true;
        return StepWheelSpeed(wheel_sample);
    }
    case core::ReplayEventKind::kGnssPosition:
        return StepGnssPosition(std::get<core::LocalGnssMeasurement>(event.payload));
    }

    return core::ReplayStepResult{
        event.timestamp_ms,
        event.kind,
        filter_.state(),
        {},
        {},
        "unsupported replay event kind",
    };
}

core::ReplayStepResult ReplayRunner::StepStaticCheck(
    const core::ImuSample& imu_sample,
    const core::WheelSpeedSample& wheel_sample
) {
    if (!config_.enable_static_constraint) {
        core::ReplayStepResult result{};
        result.event_timestamp_ms = imu_sample.timestamp_ms;
        result.event_kind = core::ReplayEventKind::kImu;
        result.state = filter_.state();
        result.note = "static constraint disabled in replay config";
        return result;
    }
    return filter_.UpdateStaticConstraint(imu_sample, wheel_sample);
}

core::ReplayHistory ReplayRunner::RunEvents(const std::vector<core::ReplayEvent>& events) {
    const auto start_time = std::chrono::steady_clock::now();
    const auto print_elapsed = [&start_time]() {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
        return static_cast<double>(elapsed_ms) * 1e-3;
    };

    filter_.Reset();
    latest_wheel_sample_ = {};
    has_latest_wheel_sample_ = false;

    core::ReplayHistory history{};
    history.steps.reserve(events.size());
    if (config_.enable_progress_log) {
        std::cerr << "[ReplayRunner] 开始处理事件流，总事件数="
                  << events.size() << std::endl;
    }

    std::size_t processed_events = 0;
    for (const auto& event : events) {
        history.steps.push_back(StepEvent(event));
        ++processed_events;

        if (config_.enable_progress_log &&
            config_.progress_every_events > 0 &&
            processed_events % config_.progress_every_events == 0) {
            const double ratio = events.empty()
                ? 100.0
                : static_cast<double>(processed_events) * 100.0 /
                    static_cast<double>(events.size());
            std::cerr << "[ReplayRunner] 已处理 "
                      << processed_events << "/" << events.size()
                      << " (" << ratio << "%)"
                      << ", elapsed=" << print_elapsed() << " s"
                      << std::endl;
        }
    }

    if (config_.enable_progress_log) {
        std::cerr << "[ReplayRunner] 事件处理完成，total elapsed="
                  << print_elapsed() << " s" << std::endl;
    }
    return history;
}

core::ReplayHistory ReplayRunner::RunDataset(const core::ReplayDataset& dataset) {
    return RunEvents(dataset.events);
}

core::ReplayHistory ReplayRunner::RunLogFiles(const ReplayLogPaths& paths) {
    if (config_.enable_progress_log) {
        std::cerr << "[ReplayRunner] RunLogFiles 开始" << std::endl;
    }
    return RunDataset(ReplayDatasetLoader::Load(paths, config_.enable_progress_log));
}

std::string ReplayRunner::DescribePipeline() const {
    std::ostringstream stream;
    stream << "Replay pipeline: "
           << "3D nominal state with planar body-velocity propagation, wheel-speed/GNSS/NHC "
              "Kalman updates, static ZUPT/ZARU hook, and per-step debug recording.";
    return stream.str();
}

const nav::VehicleEskf3D& ReplayRunner::filter() const {
    return filter_;
}

}  // namespace ins_fusion::app
