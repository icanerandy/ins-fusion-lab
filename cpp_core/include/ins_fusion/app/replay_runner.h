#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "ins_fusion/app/replay_dataset.h"
#include "ins_fusion/nav/vehicle_eskf_3d.h"

namespace ins_fusion::app {

struct ReplayRunnerConfig {
    nav::VehicleEskf3DConfig filter{};
    bool enable_gnss_position_update{true};
    bool enable_wheel_speed_update{true};
    bool enable_nhc{false};
    bool enable_static_constraint{true};
    bool enable_progress_log{false};
    std::size_t progress_every_events{50000};
};

class ReplayRunner {
public:
    explicit ReplayRunner(ReplayRunnerConfig config = {});

    core::ReplayStepResult StepImu(const core::ImuSample& imu_sample);
    core::ReplayStepResult StepWheelSpeed(const core::WheelSpeedSample& wheel_sample);
    core::ReplayStepResult StepGnssPosition(const core::LocalGnssMeasurement& gnss);
    core::ReplayStepResult StepNhc(
        std::int64_t timestamp_ms,
        const core::WheelSpeedSample& wheel_sample,
        const core::ImuSample& imu_sample
    );
    core::ReplayStepResult StepEvent(const core::ReplayEvent& event);
    core::ReplayStepResult StepStaticCheck(
        const core::ImuSample& imu_sample,
        const core::WheelSpeedSample& wheel_sample
    );
    core::ReplayHistory RunEvents(const std::vector<core::ReplayEvent>& events);
    core::ReplayHistory RunDataset(const core::ReplayDataset& dataset);
    core::ReplayHistory RunLogFiles(const ReplayLogPaths& paths);

    [[nodiscard]] std::string DescribePipeline() const;
    [[nodiscard]] const nav::VehicleEskf3D& filter() const;

private:
    ReplayRunnerConfig config_{};
    nav::VehicleEskf3D filter_{};
    core::WheelSpeedSample latest_wheel_sample_{};
    bool has_latest_wheel_sample_{false};
};

}  // namespace ins_fusion::app
