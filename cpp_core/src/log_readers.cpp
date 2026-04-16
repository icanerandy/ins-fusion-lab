#include "ins_fusion/io/log_readers.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ins_fusion::io {
namespace {

std::vector<std::string_view> SplitCommaSeparated(std::string_view line) {
    std::vector<std::string_view> fields;
    std::size_t begin = 0;

    while (begin <= line.size()) {
        const std::size_t end = line.find(',', begin);
        if (end == std::string_view::npos) {
            fields.push_back(line.substr(begin));
            break;
        }
        fields.push_back(line.substr(begin, end - begin));
        begin = end + 1;
    }

    return fields;
}

std::string Trim(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return std::string{text.substr(begin, end - begin)};
}

double ParseDouble(std::string_view text, const char* context, std::size_t line_number) {
    try {
        return std::stod(Trim(text));
    } catch (const std::exception& error) {
        std::ostringstream stream;
        stream << context << " parse failed on line " << line_number << ": " << error.what();
        throw std::runtime_error(stream.str());
    }
}

std::int64_t ParseInt64(std::string_view text, const char* context, std::size_t line_number) {
    try {
        return std::stoll(Trim(text));
    } catch (const std::exception& error) {
        std::ostringstream stream;
        stream << context << " parse failed on line " << line_number << ": " << error.what();
        throw std::runtime_error(stream.str());
    }
}

int ParseInt(std::string_view text, const char* context, std::size_t line_number) {
    try {
        return std::stoi(Trim(text));
    } catch (const std::exception& error) {
        std::ostringstream stream;
        stream << context << " parse failed on line " << line_number << ": " << error.what();
        throw std::runtime_error(stream.str());
    }
}

std::string_view FindJsonValue(std::string_view json, std::string_view key, std::size_t line_number) {
    const std::string pattern = "\"" + std::string{key} + "\":";
    const std::size_t key_pos = json.find(pattern);
    if (key_pos == std::string_view::npos) {
        std::ostringstream stream;
        stream << "missing json key \"" << key << "\" on line " << line_number;
        throw std::runtime_error(stream.str());
    }

    std::size_t value_begin = key_pos + pattern.size();
    while (value_begin < json.size() &&
           std::isspace(static_cast<unsigned char>(json[value_begin])) != 0) {
        ++value_begin;
    }

    if (value_begin >= json.size()) {
        std::ostringstream stream;
        stream << "empty json value for key \"" << key << "\" on line " << line_number;
        throw std::runtime_error(stream.str());
    }

    if (json[value_begin] == '"') {
        const std::size_t value_end = json.find('"', value_begin + 1);
        if (value_end == std::string_view::npos) {
            std::ostringstream stream;
            stream << "unterminated string json value for key \"" << key << "\" on line "
                   << line_number;
            throw std::runtime_error(stream.str());
        }
        return json.substr(value_begin + 1, value_end - value_begin - 1);
    }

    std::size_t value_end = value_begin;
    while (value_end < json.size() &&
           json[value_end] != ',' &&
           json[value_end] != '}') {
        ++value_end;
    }
    return json.substr(value_begin, value_end - value_begin);
}

double JsonDouble(std::string_view json, std::string_view key, std::size_t line_number) {
    return ParseDouble(FindJsonValue(json, key, line_number), "json double", line_number);
}

std::int64_t JsonInt64(std::string_view json, std::string_view key, std::size_t line_number) {
    return ParseInt64(FindJsonValue(json, key, line_number), "json int64", line_number);
}

int JsonInt(std::string_view json, std::string_view key, std::size_t line_number) {
    return ParseInt(FindJsonValue(json, key, line_number), "json int", line_number);
}

bool JsonBool(std::string_view json, std::string_view key, std::size_t line_number) {
    const std::string value = Trim(FindJsonValue(json, key, line_number));
    if (value == "true") {
        return true;
    }
    if (value == "false") {
        return false;
    }

    std::ostringstream stream;
    stream << "json bool parse failed for key \"" << key << "\" on line " << line_number;
    throw std::runtime_error(stream.str());
}

core::GnssQualityLevel InferGnssQuality(bool useful, int position_state) {
    if (!useful) {
        return core::GnssQualityLevel::kInvalid;
    }
    switch (position_state) {
    case 2:
        return core::GnssQualityLevel::kAutonomous;
    case 4:
        return core::GnssQualityLevel::kDifferential;
    case 5:
        return core::GnssQualityLevel::kFloatRtk;
    case 6:
        return core::GnssQualityLevel::kFixedRtk;
    default:
        return core::GnssQualityLevel::kUnknown;
    }
}

template <typename Sample, typename Parser>
std::vector<Sample> ReadFileWithParser(const std::filesystem::path& file_path, Parser parser) {
    std::ifstream input{file_path};
    if (!input.is_open()) {
        std::ostringstream stream;
        stream << "failed to open log file: " << file_path;
        throw std::runtime_error(stream.str());
    }

    std::vector<Sample> samples;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (Trim(line).empty()) {
            continue;
        }
        samples.push_back(parser(line, line_number));
    }
    return samples;
}

}  // namespace

std::vector<core::WheelSpeedSample> WheelSpeedLogReader::ReadAll(
    const std::filesystem::path& file_path
) {
    return ReadFileWithParser<core::WheelSpeedSample>(
        file_path,
        [](const std::string& line, std::size_t line_number) {
            const auto fields = SplitCommaSeparated(line);
            if (fields.size() < 3) {
                std::ostringstream stream;
                stream << "wheel-speed line " << line_number << " has fewer than 3 fields";
                throw std::runtime_error(stream.str());
            }

            core::WheelSpeedSample sample{};
            sample.timestamp_ms = ParseInt64(fields[1], "wheel-speed timestamp", line_number);
            sample.speed_mps = ParseDouble(fields[2], "wheel-speed value", line_number) / 3.6;
            sample.valid = sample.timestamp_ms > 0;
            return sample;
        }
    );
}

std::vector<core::ImuSample> ImuLogReader::ReadAll(const std::filesystem::path& file_path) {
    return ReadFileWithParser<core::ImuSample>(
        file_path,
        [](const std::string& line, std::size_t line_number) {
            const auto fields = SplitCommaSeparated(line);
            if (fields.size() < 8) {
                std::ostringstream stream;
                stream << "imu line " << line_number << " has fewer than 8 fields";
                throw std::runtime_error(stream.str());
            }

            core::ImuSample sample{};
            sample.gyro_radps.x = ParseDouble(fields[1], "imu gyro_x", line_number);
            sample.gyro_radps.y = ParseDouble(fields[2], "imu gyro_y", line_number);
            sample.gyro_radps.z = ParseDouble(fields[3], "imu gyro_z", line_number);
            sample.timestamp_ms = ParseInt64(fields[4], "imu timestamp", line_number);
            sample.accel_mps2.x = ParseDouble(fields[5], "imu accel_x", line_number);
            sample.accel_mps2.y = ParseDouble(fields[6], "imu accel_y", line_number);
            sample.accel_mps2.z = ParseDouble(fields[7], "imu accel_z", line_number);
            sample.valid = sample.timestamp_ms > 0;
            return sample;
        }
    );
}

std::vector<core::GnssFix> GnssJsonLogReader::ReadAll(const std::filesystem::path& file_path) {
    return ReadFileWithParser<core::GnssFix>(
        file_path,
        [](const std::string& line, std::size_t line_number) {
            const std::size_t json_begin = line.find('{');
            if (json_begin == std::string::npos) {
                std::ostringstream stream;
                stream << "gnss json line " << line_number << " does not contain '{'";
                throw std::runtime_error(stream.str());
            }

            const std::string_view json = std::string_view{line}.substr(json_begin);
            const bool useful = JsonBool(json, "x", line_number);
            const int position_state = JsonInt(json, "positionState", line_number);

            core::GnssFix fix{};
            fix.timestamp_ms = JsonInt64(json, "j", line_number);
            fix.latitude_deg = JsonDouble(json, "k", line_number);
            fix.longitude_deg = JsonDouble(json, "m", line_number);
            fix.altitude_m = JsonDouble(json, "o", line_number);
            fix.hdop = JsonDouble(json, "q", line_number);
            fix.vdop = JsonDouble(json, "r", line_number);
            fix.pdop = JsonDouble(json, "s", line_number);
            fix.satellites_used = JsonInt(json, "t", line_number);
            fix.snr_mean = JsonDouble(json, "u", line_number);
            fix.course_deg = JsonDouble(json, "v", line_number);

            // 当前这批 Android 侧 JSON 日志里的 `w` 与轮速对比后可确认是 km/h，
            // 不是 m/s。
            //
            // 如果这里不换算，GNSS 速度会被放大 3.6 倍，直接导致：
            // 1. GNSS velocity NIS 长期爆炸
            // 2. GNSS 速度更新几乎全被拒绝
            // 3. 基于 GNSS 速度模长的初始化/门控判断被系统性误导
            fix.speed_mps = JsonDouble(json, "w", line_number) / 3.6;
            fix.useful = useful;
            fix.quality = InferGnssQuality(useful, position_state);
            return fix;
        }
    );
}

}  // namespace ins_fusion::io
