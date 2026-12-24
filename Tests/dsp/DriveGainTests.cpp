// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// driveGain() (CLAUDE.md §4), used by TubeStage. The makeHighpass and EnvelopeFollower cases left
// with that code (DECISIONS 2026-11-24).
//
// Pass criteria: driveGain(d) = 10^(30 d / 20): 1 at 0, 10^1.5 at 1, 10^0.75 at 0.5 (relative
// 1e-12); inputs outside [0, 1] are clamped; 20 log10 driveGain(d) = 30 d on a grid (within
// 1e-10 dB).

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <cmath>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

TEST_CASE("DSP 4 driveGain maps 0...1 to 10^(30 d / 20) and clamps outside", "[dsp]")
{
    auto relativeError = [](double value, double expected)
    { return std::abs(value - expected) / std::abs(expected); };

    CHECK(relativeError(dsp::driveGain(0.0), 1.0) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(1.0), std::pow(10.0, 1.5)) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(0.5), std::pow(10.0, 0.75)) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(1.0), 31.622776601683793) <= 1.0e-12);

    // Clamped.
    CHECK(relativeError(dsp::driveGain(-0.25), 1.0) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(-100.0), 1.0) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(1.5), std::pow(10.0, 1.5)) <= 1.0e-12);
    CHECK(relativeError(dsp::driveGain(100.0), std::pow(10.0, 1.5)) <= 1.0e-12);

    // 30 dB over the range, linear in dB.
    double previous = 0.0;

    for (int i = 0; i <= 100; ++i)
    {
        const double d = 0.01 * i;
        const double gain = dsp::driveGain(d);
        INFO("drive " << d);
        CHECK(std::abs(tst::toDb(gain) - 30.0 * d) <= 1.0e-10);
        CHECK(gain >= previous);
        previous = gain;
    }
}
