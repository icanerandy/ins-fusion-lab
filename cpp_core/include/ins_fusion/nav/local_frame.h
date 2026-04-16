#pragma once

#include "ins_fusion/core/types.h"

namespace ins_fusion::nav {

class LocalFrameProjector {
public:
    void Reset();
    bool TryInitializeFromFix(const core::GnssFix& fix);

    [[nodiscard]] bool initialized() const;
    [[nodiscard]] core::LocalGnssMeasurement ProjectFix(const core::GnssFix& fix) const;

private:
    double ref_lat_deg_{0.0};
    double ref_lon_deg_{0.0};
    double ref_alt_m_{0.0};
    bool initialized_{false};
};

}  // namespace ins_fusion::nav
