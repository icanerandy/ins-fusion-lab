#include "ins_fusion/app/replay_dataset.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <utility>

#include "ins_fusion/io/log_readers.h"
#include "ins_fusion/nav/local_frame.h"

namespace ins_fusion::app {
namespace {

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

std::vector<core::WheelSpeedSample> CollapseWheelSpeedSamplesByTimestamp(
    std::vector<core::WheelSpeedSample> samples
) {
    if (samples.empty()) {
        return {};
    }

    // 先按时间戳稳定排序，再聚合同一时刻的重复轮速。
    //
    // 这么做是因为新日志里存在大量“同一 timestamp_ms 连续出现多条轮速”的情况。
    // 如果把这些样本原样逐条喂给滤波器，就等于把一次物理观测在同一时刻重复更新多次，
    // 很容易把 wheel update 的耦合项异常放大。
    //
    // 这里先取一个简单且稳妥的工程策略：
    // 1. 同一时间戳只保留一条轮速事件
    // 2. 速度值使用该时间戳下所有有效样本的均值
    // 3. valid 标志只要存在有效样本就记为 true
    std::stable_sort(
        samples.begin(),
        samples.end(),
        [](const core::WheelSpeedSample& lhs, const core::WheelSpeedSample& rhs) {
            return lhs.timestamp_ms < rhs.timestamp_ms;
        }
    );

    std::vector<core::WheelSpeedSample> collapsed;
    collapsed.reserve(samples.size());

    std::size_t begin = 0;
    while (begin < samples.size()) {
        const std::int64_t timestamp_ms = samples[begin].timestamp_ms;
        core::WheelSpeedSample merged = samples[begin];

        double speed_sum_mps = 0.0;
        std::size_t valid_count = 0;

        std::size_t end = begin;
        while (end < samples.size() && samples[end].timestamp_ms == timestamp_ms) {
            if (samples[end].valid) {
                speed_sum_mps += samples[end].speed_mps;
                ++valid_count;
            }
            ++end;
        }

        if (valid_count > 0) {
            merged.speed_mps = speed_sum_mps / static_cast<double>(valid_count);
            merged.valid = true;
        } else {
            merged.valid = false;
        }

        collapsed.push_back(merged);
        begin = end;
    }

    return collapsed;
}

}  // namespace

core::ReplayDataset ReplayDatasetLoader::Load(
    const ReplayLogPaths& paths,
    bool enable_progress_log
) {
    const auto start_time = std::chrono::steady_clock::now();
    const auto print_elapsed = [&start_time]() {
        const auto now = std::chrono::steady_clock::now();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
        return static_cast<double>(elapsed_ms) * 1e-3;
    };

    core::ReplayDataset dataset{};

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] 开始读取 wheel speed 日志: "
                  << paths.wheel_speed_log << std::endl;
    }
    const auto raw_wheel_speed_samples = io::WheelSpeedLogReader::ReadAll(paths.wheel_speed_log);
    dataset.wheel_speed_samples = CollapseWheelSpeedSamplesByTimestamp(raw_wheel_speed_samples);

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] wheel speed 样本数: "
                  << raw_wheel_speed_samples.size()
                  << " -> 聚合后 "
                  << dataset.wheel_speed_samples.size()
                  << "，折叠重复时间戳 "
                  << (raw_wheel_speed_samples.size() - dataset.wheel_speed_samples.size())
                  << ", elapsed=" << print_elapsed() << " s" << std::endl;
        std::cerr << "[ReplayDataset] 开始读取 IMU 日志: "
                  << paths.imu_log << std::endl;
    }
    dataset.imu_samples = io::ImuLogReader::ReadAll(paths.imu_log);

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] IMU 样本数: "
                  << dataset.imu_samples.size()
                  << ", elapsed=" << print_elapsed() << " s" << std::endl;
        std::cerr << "[ReplayDataset] 开始读取 GNSS JSON 日志: "
                  << paths.gnss_json_log << std::endl;
    }
    dataset.gnss_fixes = io::GnssJsonLogReader::ReadAll(paths.gnss_json_log);

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] GNSS fix 数: "
                  << dataset.gnss_fixes.size()
                  << ", elapsed=" << print_elapsed() << " s" << std::endl;
        std::cerr << "[ReplayDataset] 开始投影到局部坐标系..." << std::endl;
    }

    nav::LocalFrameProjector projector{};
    dataset.local_gnss_measurements.reserve(dataset.gnss_fixes.size());
    for (const auto& fix : dataset.gnss_fixes) {
        projector.TryInitializeFromFix(fix);
        dataset.local_gnss_measurements.push_back(projector.ProjectFix(fix));
    }

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] 局部 GNSS 量测数: "
                  << dataset.local_gnss_measurements.size()
                  << ", elapsed=" << print_elapsed() << " s" << std::endl;
        std::cerr << "[ReplayDataset] 开始拼接统一事件流..." << std::endl;
    }

    dataset.events.reserve(
        dataset.imu_samples.size() +
        dataset.wheel_speed_samples.size() +
        dataset.local_gnss_measurements.size()
    );

    for (const auto& sample : dataset.imu_samples) {
        dataset.events.push_back(core::ReplayEvent{
            sample.timestamp_ms,
            core::ReplayEventKind::kImu,
            sample,
        });
    }

    for (const auto& sample : dataset.wheel_speed_samples) {
        dataset.events.push_back(core::ReplayEvent{
            sample.timestamp_ms,
            core::ReplayEventKind::kWheelSpeed,
            sample,
        });
    }

    for (const auto& measurement : dataset.local_gnss_measurements) {
        dataset.events.push_back(core::ReplayEvent{
            measurement.timestamp_ms,
            core::ReplayEventKind::kGnssPosition,
            measurement,
        });
    }

    std::stable_sort(
        dataset.events.begin(),
        dataset.events.end(),
        [](const core::ReplayEvent& lhs, const core::ReplayEvent& rhs) {
            if (lhs.timestamp_ms != rhs.timestamp_ms) {
                return lhs.timestamp_ms < rhs.timestamp_ms;
            }
            return EventPriority(lhs.kind) < EventPriority(rhs.kind);
        }
    );

    if (enable_progress_log) {
        std::cerr << "[ReplayDataset] 统一事件总数: "
                  << dataset.events.size()
                  << ", total elapsed=" << print_elapsed() << " s" << std::endl;
    }

    return dataset;
}

}  // namespace ins_fusion::app
