#pragma once

#include <cstdint>
#include <vector>

#include "ins_fusion/app/replay_runner.h"

namespace ins_fusion::app {

struct ShortOutageEvaluatorConfig {
    std::vector<double> horizons_s{5.0, 10.0, 20.0, 30.0};
    double start_stride_s{10.0};
    double reference_max_hdop{2.0};
    int reference_min_satellites{8};
    double reference_min_speed_mps{5.0};
    double reference_max_delay_s{1.5};
};

struct ShortOutageWindowResult {
    int start_gnss_index{0};
    std::int64_t start_timestamp_ms{0};
    double horizon_s{0.0};
    std::int64_t reference_timestamp_ms{0};
    double start_n_m{0.0};
    double start_e_m{0.0};
    double pred_n_m{0.0};
    double pred_e_m{0.0};
    double ref_n_m{0.0};
    double ref_e_m{0.0};
    double drift_m{0.0};
    double pred_speed_mps{0.0};
    double ref_speed_mps{0.0};
    double ref_hdop{0.0};
    int ref_satellites{0};
    double course_error_deg{0.0};
};

std::vector<ShortOutageWindowResult> EvaluateShortOutages(
    const core::ReplayDataset& dataset,
    const ReplayRunnerConfig& replay_config,
    const ShortOutageEvaluatorConfig& evaluator_config,
    bool enable_progress_log = false
);

std::vector<ShortOutageWindowResult> EvaluateShortOutagesFromLogs(
    const ReplayLogPaths& paths,
    const ReplayRunnerConfig& replay_config,
    const ShortOutageEvaluatorConfig& evaluator_config,
    bool enable_progress_log = false
);

}  // namespace ins_fusion::app
