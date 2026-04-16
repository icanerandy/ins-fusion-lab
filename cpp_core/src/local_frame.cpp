#include "ins_fusion/nav/local_frame.h"

#include <cmath>

namespace ins_fusion::nav {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kEarthRadiusM = 6378137.0;

double DegToRad(double degrees) {
    return degrees * kPi / 180.0;
}

}  // namespace

void LocalFrameProjector::Reset() {
    ref_lat_deg_ = 0.0;
    ref_lon_deg_ = 0.0;
    ref_alt_m_ = 0.0;
    initialized_ = false;
}

bool LocalFrameProjector::TryInitializeFromFix(const core::GnssFix& fix) {
    if (initialized_ || !fix.useful) {
        return initialized_;
    }
    ref_lat_deg_ = fix.latitude_deg;
    ref_lon_deg_ = fix.longitude_deg;
    ref_alt_m_ = fix.altitude_m;
    initialized_ = true;
    return true;
}

bool LocalFrameProjector::initialized() const {
    return initialized_;
}

core::LocalGnssMeasurement LocalFrameProjector::ProjectFix(const core::GnssFix& fix) const {
    core::LocalGnssMeasurement measurement{};
    measurement.timestamp_ms = fix.timestamp_ms;
    measurement.useful = initialized_ && fix.useful;
    measurement.hdop = fix.hdop;
    measurement.satellites_used = fix.satellites_used;
    measurement.quality = fix.quality;

    if (!measurement.useful) {
        return measurement;
    }

    const double ref_lat_rad = DegToRad(ref_lat_deg_);
    const double d_lat_rad = DegToRad(fix.latitude_deg - ref_lat_deg_);
    const double d_lon_rad = DegToRad(fix.longitude_deg - ref_lon_deg_);

    measurement.position_ned_m.x = d_lat_rad * kEarthRadiusM;
    measurement.position_ned_m.y = d_lon_rad * kEarthRadiusM * std::cos(ref_lat_rad);
    measurement.position_ned_m.z = -(fix.altitude_m - ref_alt_m_);
    measurement.has_position = true;

    const double course_rad = DegToRad(fix.course_deg);
    measurement.velocity_ned_mps.x = fix.speed_mps * std::cos(course_rad);
    measurement.velocity_ned_mps.y = fix.speed_mps * std::sin(course_rad);
    measurement.velocity_ned_mps.z = 0.0;
    measurement.has_velocity = fix.speed_mps > 0.0;

    return measurement;
}

}  // namespace ins_fusion::nav
