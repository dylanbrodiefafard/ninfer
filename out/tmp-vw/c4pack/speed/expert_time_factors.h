#pragma once
#include "ninfer/ops/iq_expert_record.h"

#include <array>

// Seconds per encoded byte relative to the model's read rate, by [5090, R9700][codec][gate|up,
// down].
using ServiceFactors =
    std::array<std::array<std::array<double, 2>, ninfer::ops::kIqExpertCodecCount>, 2>;
extern ServiceFactors g_service_factors;
