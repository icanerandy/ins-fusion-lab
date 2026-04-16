#pragma once

#include <filesystem>

#include "ins_fusion/core/types.h"

namespace ins_fusion::app {

struct ReplayLogPaths {
    std::filesystem::path wheel_speed_log{};
    std::filesystem::path imu_log{};
    std::filesystem::path gnss_json_log{};
};

class ReplayDatasetLoader {
public:
    static core::ReplayDataset Load(
        const ReplayLogPaths& paths,
        bool enable_progress_log = false
    );
};

}  // namespace ins_fusion::app
