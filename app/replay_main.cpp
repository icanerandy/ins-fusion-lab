#include <iostream>
#include "ins_fusion/app/replay_dataset.h"
#include "ins_fusion/app/replay_runner.h"

int main(int argc, char** argv) {
    using ins_fusion::app::ReplayDatasetLoader;
    using ins_fusion::app::ReplayLogPaths;
    using ins_fusion::app::ReplayRunner;
    using ins_fusion::core::ReplayEventKind;

    auto print_usage = [] {
        std::cout << "Usage:\n";
        std::cout << "  ins_fusion_replay\n";
        std::cout << "  ins_fusion_replay <wheel_speed_log> <imu_log> <gnss_json_log>\n";
    };

    ReplayRunner runner{};

    std::cout << "ins_fusion_replay ready\n";
    std::cout << runner.DescribePipeline() << '\n';

    if (argc == 1) {
        print_usage();
        return 0;
    }

    if (argc != 4) {
        print_usage();
        return 1;
    }

    const ReplayLogPaths paths{argv[1], argv[2], argv[3]};
    const auto dataset = ReplayDatasetLoader::Load(paths);

    std::cout << "Loaded dataset summary:\n";
    std::cout << "  wheel samples: " << dataset.wheel_speed_samples.size() << '\n';
    std::cout << "  imu samples:   " << dataset.imu_samples.size() << '\n';
    std::cout << "  gnss fixes:    " << dataset.gnss_fixes.size() << '\n';
    std::cout << "  local gnss:    " << dataset.local_gnss_measurements.size() << '\n';
    std::cout << "  replay events: " << dataset.events.size() << '\n';

    std::size_t useful_local_gnss_count = 0;
    for (const auto& measurement : dataset.local_gnss_measurements) {
        if (measurement.useful) {
            ++useful_local_gnss_count;
        }
    }
    std::cout << "  useful local gnss: " << useful_local_gnss_count << '\n';

    if (!dataset.events.empty()) {
        std::cout << "  first event ts: " << dataset.events.front().timestamp_ms << '\n';
        std::cout << "  last event ts:  " << dataset.events.back().timestamp_ms << '\n';
    }

    std::size_t imu_events = 0;
    std::size_t wheel_events = 0;
    std::size_t gnss_events = 0;
    for (const auto& event : dataset.events) {
        switch (event.kind) {
        case ReplayEventKind::kImu:
            ++imu_events;
            break;
        case ReplayEventKind::kWheelSpeed:
            ++wheel_events;
            break;
        case ReplayEventKind::kGnssPosition:
            ++gnss_events;
            break;
        }
    }
    std::cout << "  event mix (imu/wheel/gnss): "
              << imu_events << '/'
              << wheel_events << '/'
              << gnss_events << '\n';

    return 0;
}
