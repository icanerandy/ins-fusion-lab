#pragma once

#include "ins_fusion/nav/vehicle_eskf_3d.h"

namespace ins_fusion::app {

struct RealtimeFusionConfig {
    nav::VehicleEskf3DConfig filter{};
    bool enable_gnss_position_update{true};
    bool enable_wheel_speed_update{true};
    bool enable_nhc{true};
    bool enable_static_constraint{true};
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
};

}  // namespace ins_fusion::app
