#include "ins_fusion/app/short_outage_evaluator.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

namespace ins_fusion::app {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct EventRef {
    std::int64_t timestamp_ms{0};
    int priority{0};
    core::ReplayEventKind kind{core::ReplayEventKind::kImu};
    int source_index{0};
};

struct CandidateWindow {
    int start_gnss_index{0};
    int start_event_pos{0};
    std::int64_t start_timestamp_ms{0};
    std::unordered_map<int, int> ref_gnss_index_by_horizon_index{};
    std::unordered_map<int, int> ref_event_pos_by_horizon_index{};
};

struct FilterSnapshot {
    CandidateWindow candidate{};
    core::NominalState3D state{};
    nav::VehicleEskf3D::ErrorMatrix covariance =
        nav::VehicleEskf3D::ErrorMatrix::Identity();
    core::WheelSpeedSample latest_wheel_sample{};
    bool has_latest_wheel_sample{false};
};

struct AggregatedReferenceMeasurement {
    std::int64_t reference_timestamp_ms{0};
    std::int64_t window_end_timestamp_ms{0};
    core::Vector3 position_ned_m{};
    core::Vector3 velocity_ned_mps{};
    double hdop{0.0};
    int satellites_used{0};
    int fix_count{0};
};

int EventPriority(core::ReplayEventKind kind) {
    switch (kind) {
    case core::ReplayEventKind::kImu:
        return 0;
    case core::ReplayEventKind::kWheelSpeed:
        return 1;
    case core::ReplayEventKind::kGnssPosition:
        return 2;
    }
    return 99;
}

double Norm2D(const core::Vector3& value) {
    return std::hypot(value.x, value.y);
}

double YawFromQuaternion(const core::Quaternion& q) {
    const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny_cosp, cosy_cosp);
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

double CourseFromVelocity(const core::Vector3& velocity_ned_mps) {
    return std::atan2(velocity_ned_mps.y, velocity_ned_mps.x);
}

double PositionDistanceM(const core::Vector3& lhs, const core::Vector3& rhs) {
    const double dn = lhs.x - rhs.x;
    const double de = lhs.y - rhs.y;
    const double dd = lhs.z - rhs.z;
    return std::sqrt(dn * dn + de * de + dd * dd);
}

core::Vector3 BackProjectPositionToTimestamp(
    const core::LocalGnssMeasurement& measurement,
    std::int64_t reference_timestamp_ms
) {
    const double dt_s =
        static_cast<double>(measurement.timestamp_ms - reference_timestamp_ms) * 1e-3;
    return core::Vector3{
        measurement.position_ned_m.x - measurement.velocity_ned_mps.x * dt_s,
        measurement.position_ned_m.y - measurement.velocity_ned_mps.y * dt_s,
        measurement.position_ned_m.z - measurement.velocity_ned_mps.z * dt_s,
    };
}

bool IsGoodReferenceFix(
    const core::LocalGnssMeasurement& measurement,
    const ShortOutageEvaluatorConfig& config
) {
    if (!measurement.useful || !measurement.has_position || !measurement.has_velocity) {
        return false;
    }
    if (measurement.hdop > config.reference_max_hdop) {
        return false;
    }
    if (measurement.satellites_used < config.reference_min_satellites) {
        return false;
    }
    if (Norm2D(measurement.velocity_ned_mps) < config.reference_min_speed_mps) {
        return false;
    }
    return true;
}

AggregatedReferenceMeasurement AggregateReferenceMeasurement(
    const core::ReplayDataset& dataset,
    int first_reference_gnss_index,
    const ShortOutageEvaluatorConfig& config
) {
    const auto& gnss_measurements = dataset.local_gnss_measurements;
    const auto& first_measurement =
        gnss_measurements[static_cast<std::size_t>(first_reference_gnss_index)];

    const std::int64_t reference_timestamp_ms = first_measurement.timestamp_ms;
    const std::int64_t average_window_end_timestamp_ms =
        reference_timestamp_ms +
        static_cast<std::int64_t>(std::llround(config.reference_average_window_s * 1000.0));
    const int max_fix_count = std::max(1, config.reference_average_max_fix_count);

    core::Vector3 position_sum{};
    core::Vector3 velocity_sum{};
    double hdop_sum = 0.0;
    int satellites_min = first_measurement.satellites_used;
    int fix_count = 0;
    std::int64_t last_timestamp_ms = reference_timestamp_ms;

    for (int gnss_index = first_reference_gnss_index;
         gnss_index < static_cast<int>(gnss_measurements.size());
         ++gnss_index) {
        const auto& measurement = gnss_measurements[static_cast<std::size_t>(gnss_index)];

        if (measurement.timestamp_ms > average_window_end_timestamp_ms) {
            break;
        }
        if (!IsGoodReferenceFix(measurement, config)) {
            continue;
        }

        const core::Vector3 back_projected_position =
            BackProjectPositionToTimestamp(measurement, reference_timestamp_ms);
        position_sum.x += back_projected_position.x;
        position_sum.y += back_projected_position.y;
        position_sum.z += back_projected_position.z;
        velocity_sum.x += measurement.velocity_ned_mps.x;
        velocity_sum.y += measurement.velocity_ned_mps.y;
        velocity_sum.z += measurement.velocity_ned_mps.z;
        hdop_sum += measurement.hdop;
        satellites_min = std::min(satellites_min, measurement.satellites_used);
        last_timestamp_ms = measurement.timestamp_ms;
        ++fix_count;

        if (fix_count >= max_fix_count) {
            break;
        }
    }

    if (fix_count <= 0) {
        const core::Vector3 back_projected_position =
            BackProjectPositionToTimestamp(first_measurement, reference_timestamp_ms);
        return AggregatedReferenceMeasurement{
            reference_timestamp_ms,
            reference_timestamp_ms,
            back_projected_position,
            first_measurement.velocity_ned_mps,
            first_measurement.hdop,
            first_measurement.satellites_used,
            1,
        };
    }

    const double inv_fix_count = 1.0 / static_cast<double>(fix_count);
    return AggregatedReferenceMeasurement{
        reference_timestamp_ms,
        last_timestamp_ms,
        core::Vector3{
            position_sum.x * inv_fix_count,
            position_sum.y * inv_fix_count,
            position_sum.z * inv_fix_count,
        },
        core::Vector3{
            velocity_sum.x * inv_fix_count,
            velocity_sum.y * inv_fix_count,
            velocity_sum.z * inv_fix_count,
        },
        hdop_sum * inv_fix_count,
        satellites_min,
        fix_count,
    };
}

std::vector<EventRef> BuildEventRefs(const core::ReplayDataset& dataset) {
    std::vector<EventRef> events;
    events.reserve(
        dataset.imu_samples.size() +
        dataset.wheel_speed_samples.size() +
        dataset.local_gnss_measurements.size()
    );

    for (int index = 0; index < static_cast<int>(dataset.imu_samples.size()); ++index) {
        events.push_back(EventRef{
            dataset.imu_samples[static_cast<std::size_t>(index)].timestamp_ms,
            EventPriority(core::ReplayEventKind::kImu),
            core::ReplayEventKind::kImu,
            index,
        });
    }

    for (int index = 0; index < static_cast<int>(dataset.wheel_speed_samples.size()); ++index) {
        events.push_back(EventRef{
            dataset.wheel_speed_samples[static_cast<std::size_t>(index)].timestamp_ms,
            EventPriority(core::ReplayEventKind::kWheelSpeed),
            core::ReplayEventKind::kWheelSpeed,
            index,
        });
    }

    for (int index = 0; index < static_cast<int>(dataset.local_gnss_measurements.size()); ++index) {
        events.push_back(EventRef{
            dataset.local_gnss_measurements[static_cast<std::size_t>(index)].timestamp_ms,
            EventPriority(core::ReplayEventKind::kGnssPosition),
            core::ReplayEventKind::kGnssPosition,
            index,
        });
    }

    std::stable_sort(
        events.begin(),
        events.end(),
        [](const EventRef& lhs, const EventRef& rhs) {
            if (lhs.timestamp_ms != rhs.timestamp_ms) {
                return lhs.timestamp_ms < rhs.timestamp_ms;
            }
            return lhs.priority < rhs.priority;
        }
    );
    return events;
}

std::vector<CandidateWindow> SelectCandidateWindows(
    const core::ReplayDataset& dataset,
    const std::vector<EventRef>& events,
    const ShortOutageEvaluatorConfig& config,
    bool enable_progress_log
) {
    const auto& gnss_measurements = dataset.local_gnss_measurements;

    std::vector<int> useful_indices;
    useful_indices.reserve(gnss_measurements.size());
    for (int index = 0; index < static_cast<int>(gnss_measurements.size()); ++index) {
        if (IsGoodReferenceFix(gnss_measurements[static_cast<std::size_t>(index)], config)) {
            useful_indices.push_back(index);
        }
    }

    if (enable_progress_log) {
        std::cerr << "[ShortOutageEvaluator] 满足参考门限的 useful GNSS 点数: "
                  << useful_indices.size() << std::endl;
    }

    std::unordered_map<int, int> event_pos_by_gnss_index;
    event_pos_by_gnss_index.reserve(gnss_measurements.size());
    for (int event_pos = 0; event_pos < static_cast<int>(events.size()); ++event_pos) {
        const auto& event = events[static_cast<std::size_t>(event_pos)];
        if (event.kind == core::ReplayEventKind::kGnssPosition) {
            event_pos_by_gnss_index[event.source_index] = event_pos;
        }
    }

    std::vector<CandidateWindow> candidates;
    bool has_last_selected_start = false;
    std::int64_t last_selected_start_timestamp_ms = 0;

    for (int useful_pos = 0; useful_pos < static_cast<int>(useful_indices.size()); ++useful_pos) {
        const int start_gnss_index = useful_indices[static_cast<std::size_t>(useful_pos)];
        const auto& start_measurement = gnss_measurements[static_cast<std::size_t>(start_gnss_index)];

        if (has_last_selected_start &&
            static_cast<double>(start_measurement.timestamp_ms - last_selected_start_timestamp_ms) * 1e-3 <
                config.start_stride_s) {
            continue;
        }

        CandidateWindow candidate{};
        candidate.start_gnss_index = start_gnss_index;
        candidate.start_event_pos = event_pos_by_gnss_index.at(start_gnss_index);
        candidate.start_timestamp_ms = start_measurement.timestamp_ms;

        bool all_horizons_found = true;
        for (int horizon_index = 0;
             horizon_index < static_cast<int>(config.horizons_s.size());
             ++horizon_index) {
            const double horizon_s = config.horizons_s[static_cast<std::size_t>(horizon_index)];
            const std::int64_t target_timestamp_ms =
                start_measurement.timestamp_ms +
                static_cast<std::int64_t>(std::llround(horizon_s * 1000.0));

            int chosen_gnss_index = -1;
            for (int next_useful_pos = useful_pos + 1;
                 next_useful_pos < static_cast<int>(useful_indices.size());
                 ++next_useful_pos) {
                const int candidate_gnss_index = useful_indices[static_cast<std::size_t>(next_useful_pos)];
                const auto& candidate_measurement =
                    gnss_measurements[static_cast<std::size_t>(candidate_gnss_index)];
                if (candidate_measurement.timestamp_ms < target_timestamp_ms) {
                    continue;
                }

                const double delay_s =
                    static_cast<double>(candidate_measurement.timestamp_ms - target_timestamp_ms) * 1e-3;
                if (delay_s > config.reference_max_delay_s) {
                    break;
                }

                chosen_gnss_index = candidate_gnss_index;
                break;
            }

            if (chosen_gnss_index < 0) {
                all_horizons_found = false;
                break;
            }

            candidate.ref_gnss_index_by_horizon_index[horizon_index] = chosen_gnss_index;
            candidate.ref_event_pos_by_horizon_index[horizon_index] =
                event_pos_by_gnss_index.at(chosen_gnss_index);
        }

        if (!all_horizons_found) {
            continue;
        }

        candidates.push_back(candidate);
        has_last_selected_start = true;
        last_selected_start_timestamp_ms = start_measurement.timestamp_ms;
    }

    return candidates;
}

void StepFilterWithEvent(
    nav::VehicleEskf3D* filter,
    const EventRef& event,
    const core::ReplayDataset& dataset,
    const ReplayRunnerConfig& config,
    core::WheelSpeedSample* latest_wheel_sample,
    bool* has_latest_wheel_sample,
    bool suppress_gnss
) {
    switch (event.kind) {
    case core::ReplayEventKind::kImu: {
        const auto& imu_sample = dataset.imu_samples[static_cast<std::size_t>(event.source_index)];
        filter->Predict(imu_sample);
        if (*has_latest_wheel_sample && config.enable_nhc) {
            filter->UpdateNhcConstraint(imu_sample.timestamp_ms, *latest_wheel_sample, imu_sample);
        }
        if (*has_latest_wheel_sample && config.enable_static_constraint) {
            filter->UpdateStaticConstraint(imu_sample, *latest_wheel_sample);
        }
        return;
    }
    case core::ReplayEventKind::kWheelSpeed: {
        *latest_wheel_sample =
            dataset.wheel_speed_samples[static_cast<std::size_t>(event.source_index)];
        *has_latest_wheel_sample = true;
        if (config.enable_wheel_speed_update) {
            filter->UpdateWheelSpeed(*latest_wheel_sample);
        }
        return;
    }
    case core::ReplayEventKind::kGnssPosition: {
        if (!suppress_gnss && config.enable_gnss_position_update) {
            filter->UpdateGnssPosition(
                dataset.local_gnss_measurements[static_cast<std::size_t>(event.source_index)]
            );
        }
        return;
    }
    }
}

std::vector<FilterSnapshot> CaptureSnapshots(
    const core::ReplayDataset& dataset,
    const std::vector<EventRef>& events,
    const std::vector<CandidateWindow>& candidates,
    const ReplayRunnerConfig& config,
    bool enable_progress_log
) {
    nav::VehicleEskf3D filter{config.filter};
    core::WheelSpeedSample latest_wheel_sample{};
    bool has_latest_wheel_sample = false;

    std::unordered_map<int, CandidateWindow> candidate_by_start_event_pos;
    candidate_by_start_event_pos.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        candidate_by_start_event_pos.emplace(candidate.start_event_pos, candidate);
    }

    std::vector<FilterSnapshot> snapshots;
    snapshots.reserve(candidates.size());

    for (int event_pos = 0; event_pos < static_cast<int>(events.size()); ++event_pos) {
        StepFilterWithEvent(
            &filter,
            events[static_cast<std::size_t>(event_pos)],
            dataset,
            config,
            &latest_wheel_sample,
            &has_latest_wheel_sample,
            false
        );

        const auto candidate_it = candidate_by_start_event_pos.find(event_pos);
        if (candidate_it == candidate_by_start_event_pos.end()) {
            continue;
        }

        snapshots.push_back(FilterSnapshot{
            candidate_it->second,
            filter.state(),
            filter.covariance(),
            latest_wheel_sample,
            has_latest_wheel_sample,
        });
    }

    if (enable_progress_log) {
        std::cerr << "[ShortOutageEvaluator] 快照数: "
                  << snapshots.size() << std::endl;
    }
    return snapshots;
}

std::vector<ShortOutageWindowResult> SimulateSnapshots(
    const std::vector<FilterSnapshot>& snapshots,
    const core::ReplayDataset& dataset,
    const std::vector<EventRef>& events,
    const ReplayRunnerConfig& config,
    const ShortOutageEvaluatorConfig& evaluator_config,
    bool enable_progress_log
) {
    std::vector<ShortOutageWindowResult> results;
    results.reserve(snapshots.size() * evaluator_config.horizons_s.size());

    for (int snapshot_index = 0; snapshot_index < static_cast<int>(snapshots.size()); ++snapshot_index) {
        const auto& snapshot = snapshots[static_cast<std::size_t>(snapshot_index)];

        nav::VehicleEskf3D filter{config.filter};
        filter.Initialize(snapshot.state);
        filter.SetCovariance(snapshot.covariance);
        filter.SetGnssAvailability(false, snapshot.candidate.start_timestamp_ms);

        core::WheelSpeedSample latest_wheel_sample = snapshot.latest_wheel_sample;
        bool has_latest_wheel_sample = snapshot.has_latest_wheel_sample;

        std::unordered_map<int, std::vector<int>> horizon_indices_by_ref_event_pos;
        int max_ref_event_pos = snapshot.candidate.start_event_pos;
        for (const auto& [horizon_index, ref_event_pos] : snapshot.candidate.ref_event_pos_by_horizon_index) {
            horizon_indices_by_ref_event_pos[ref_event_pos].push_back(horizon_index);
            max_ref_event_pos = std::max(max_ref_event_pos, ref_event_pos);
        }

        for (int event_pos = snapshot.candidate.start_event_pos + 1;
             event_pos <= max_ref_event_pos;
             ++event_pos) {
            const auto& event = events[static_cast<std::size_t>(event_pos)];

            if (event.kind == core::ReplayEventKind::kGnssPosition) {
                const auto horizon_it = horizon_indices_by_ref_event_pos.find(event_pos);
                if (horizon_it != horizon_indices_by_ref_event_pos.end()) {
                    const AggregatedReferenceMeasurement reference_measurement =
                        AggregateReferenceMeasurement(
                            dataset,
                            event.source_index,
                            evaluator_config
                        );
                    const auto& predicted_state = filter.state();
                    const double predicted_yaw_rad = YawFromQuaternion(predicted_state.q_nb);
                    const double reference_course_rad =
                        CourseFromVelocity(reference_measurement.velocity_ned_mps);
                    const double course_error_deg = std::abs(
                        NormalizeAngle(predicted_yaw_rad - reference_course_rad)
                    ) * 180.0 / kPi;

                    for (const int horizon_index : horizon_it->second) {
                        const double horizon_s =
                            evaluator_config.horizons_s[static_cast<std::size_t>(horizon_index)];
                        results.push_back(ShortOutageWindowResult{
                            snapshot.candidate.start_gnss_index,
                            snapshot.candidate.start_timestamp_ms,
                            horizon_s,
                            reference_measurement.reference_timestamp_ms,
                            reference_measurement.window_end_timestamp_ms,
                            snapshot.state.position_ned_m.x,
                            snapshot.state.position_ned_m.y,
                            predicted_state.position_ned_m.x,
                            predicted_state.position_ned_m.y,
                            reference_measurement.position_ned_m.x,
                            reference_measurement.position_ned_m.y,
                            PositionDistanceM(
                                predicted_state.position_ned_m,
                                reference_measurement.position_ned_m
                            ),
                            Norm2D(predicted_state.velocity_ned_mps),
                            Norm2D(reference_measurement.velocity_ned_mps),
                            reference_measurement.hdop,
                            reference_measurement.satellites_used,
                            reference_measurement.fix_count,
                            course_error_deg,
                        });
                    }
                }
                continue;
            }

            StepFilterWithEvent(
                &filter,
                event,
                dataset,
                config,
                &latest_wheel_sample,
                &has_latest_wheel_sample,
                false
            );
        }

        if (enable_progress_log &&
            ((snapshot_index + 1) % 20 == 0 || snapshot_index + 1 == static_cast<int>(snapshots.size()))) {
            std::cerr << "[ShortOutageEvaluator] 已完成 "
                      << (snapshot_index + 1) << "/" << snapshots.size()
                      << " 个窗口" << std::endl;
        }
    }

    return results;
}

}  // namespace

std::vector<ShortOutageWindowResult> EvaluateShortOutages(
    const core::ReplayDataset& dataset,
    const ReplayRunnerConfig& replay_config,
    const ShortOutageEvaluatorConfig& evaluator_config,
    bool enable_progress_log
) {
    const auto events = BuildEventRefs(dataset);
    const auto candidates = SelectCandidateWindows(
        dataset,
        events,
        evaluator_config,
        enable_progress_log
    );

    if (enable_progress_log) {
        std::cerr << "[ShortOutageEvaluator] 事件数: " << events.size() << std::endl;
        std::cerr << "[ShortOutageEvaluator] 候选窗口数: " << candidates.size() << std::endl;
    }

    const auto snapshots = CaptureSnapshots(
        dataset,
        events,
        candidates,
        replay_config,
        enable_progress_log
    );

    return SimulateSnapshots(
        snapshots,
        dataset,
        events,
        replay_config,
        evaluator_config,
        enable_progress_log
    );
}

std::vector<ShortOutageWindowResult> EvaluateShortOutagesFromLogs(
    const ReplayLogPaths& paths,
    const ReplayRunnerConfig& replay_config,
    const ShortOutageEvaluatorConfig& evaluator_config,
    bool enable_progress_log
) {
    const core::ReplayDataset dataset = ReplayDatasetLoader::Load(paths, enable_progress_log);
    return EvaluateShortOutages(
        dataset,
        replay_config,
        evaluator_config,
        enable_progress_log
    );
}

}  // namespace ins_fusion::app
