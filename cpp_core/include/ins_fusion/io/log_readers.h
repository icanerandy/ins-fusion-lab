#pragma once

#include <filesystem>
#include <vector>

#include "ins_fusion/core/types.h"

namespace ins_fusion::io {

class WheelSpeedLogReader {
public:
    static std::vector<core::WheelSpeedSample> ReadAll(const std::filesystem::path& file_path);
};

class ImuLogReader {
public:
    static std::vector<core::ImuSample> ReadAll(const std::filesystem::path& file_path);
};

class GnssJsonLogReader {
public:
    static std::vector<core::GnssFix> ReadAll(const std::filesystem::path& file_path);
};

}  // namespace ins_fusion::io
