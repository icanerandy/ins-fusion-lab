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

    // 参考终点平滑窗口，单位 s。
    //
    // 工程意义：
    // 短时失锁评估里，单个 autonomous GNSS 点本身就可能抖几米到十几米。
    // 如果直接拿“第一帧恢复 GNSS”当唯一参考终点，
    // 就会把这份 GNSS 自己的抖动也算进 DR / 组合导航误差里。
    //
    // 这里的做法是：
    // 1. 先找到 horizon 后第一帧满足质量门限的 GNSS
    // 2. 再把它之后一小段时间内的高质量 GNSS 也一起拿来
    // 3. 后续帧会用自己的 GNSS 速度回推到“第一帧参考 GNSS 的时刻”
    // 4. 最后再做平均
    //
    // 这样能尽量压掉 GNSS 单点抖动，
    // 同时又不会因为车在前进就把参考点简单平均到“更后面的路上”。
    double reference_average_window_s{1.0};

    // 最多拿多少帧高质量 GNSS 参与参考终点平滑。
    // 默认 3 帧，基本对应当前日志里大约 1~1.5 s 内的 useful GNSS。
    // 设成 1 就等价于关闭多帧平均，退回旧版“单点参考终点”。
    int reference_average_max_fix_count{3};
};

struct ShortOutageWindowResult {
    int start_gnss_index{0};
    std::int64_t start_timestamp_ms{0};
    double horizon_s{0.0};
    std::int64_t reference_timestamp_ms{0};
    std::int64_t reference_window_end_timestamp_ms{0};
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
    int reference_fix_count{1};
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
