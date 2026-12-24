// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Level calibration and knob laws (Source/dsp/Calibration.h; docs/RESEARCH_AND_PLAN.md §2.1, §6).
// Expected values are typed in from the plan, not recomputed with the header's formulas.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/Calibration.h"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dsp = lustreopto::dsp;

TEST_CASE("0 VU = +4 dBu = -18 dBFS, so 0 dBFS = +22 dBu", "[calibration]")
{
    CHECK_THAT(dsp::dbuToDbfs(4.0), WithinAbs(-18.0, 1e-12));
    CHECK_THAT(dsp::dbfsToDbu(0.0), WithinAbs(22.0, 1e-12));
    CHECK_THAT(dsp::Calibration::vuReferenceDbfs, WithinAbs(-18.0, 1e-12));

    // The hardware's max input (+21 dBu) sits at -1 dBFS; the threshold range +20...-40 dBu at
    // -2...-62 dBFS (§2.1).
    CHECK_THAT(dsp::dbuToDbfs(21.0), WithinAbs(-1.0, 1e-12));
    CHECK_THAT(dsp::dbuToDbfs(dsp::HardwareRanges::thresholdMaxDbu), WithinAbs(-2.0, 1e-12));
    CHECK_THAT(dsp::dbuToDbfs(dsp::HardwareRanges::thresholdMinDbu), WithinAbs(-62.0, 1e-12));
}

TEST_CASE("dBu and dBFS conversions are inverses", "[calibration]")
{
    for (double v = -80.0; v <= 30.0; v += 0.5)
        CHECK_THAT(dsp::dbfsToDbu(dsp::dbuToDbfs(v)), WithinAbs(v, 1e-12));
}

TEST_CASE("Hardware ranges match the spec sheet and manual", "[calibration]")
{
    using HW = dsp::HardwareRanges;
    CHECK_THAT(HW::ratioMin, WithinAbs(2.0, 0.0));
    CHECK_THAT(HW::ratioMax, WithinAbs(10.0, 0.0));
    CHECK_THAT(HW::attackMinMs, WithinAbs(0.5, 0.0));
    CHECK_THAT(HW::attackMaxMs, WithinAbs(300.0, 0.0));
    CHECK_THAT(HW::releaseMinSeconds, WithinAbs(0.05, 0.0));
    CHECK_THAT(HW::releaseMaxSeconds, WithinAbs(10.0, 0.0));
    CHECK_THAT(HW::gainMaxDb, WithinAbs(30.0, 0.0));
    CHECK_THAT(HW::fixedAttackMs, WithinAbs(1.0, 0.0));
    CHECK_THAT(HW::fixedReleaseMs, WithinAbs(50.0, 0.0));
}

TEST_CASE("Log knob law: ends, geometric midpoint, clamping and inverse", "[calibration]")
{
    // Attack 0.5...300 ms: midpoint sqrt(0.5 * 300) = 12.2474 ms.
    CHECK_THAT(dsp::logKnobValue(0.5, 300.0, 0.0), WithinRel(0.5, 1e-12));
    CHECK_THAT(dsp::logKnobValue(0.5, 300.0, 1.0), WithinRel(300.0, 1e-12));
    CHECK_THAT(dsp::logKnobValue(0.5, 300.0, 0.5), WithinRel(12.247448713915890, 1e-12));

    // Release 0.05...10 s: a quarter of the travel is 0.05 * 200^0.25 = 0.18803 s.
    CHECK_THAT(dsp::logKnobValue(0.05, 10.0, 0.25), WithinRel(0.18803015465431967, 1e-12));

    // Out-of-range positions and values clamp.
    CHECK_THAT(dsp::logKnobValue(2.0, 10.0, -1.0), WithinRel(2.0, 1e-12));
    CHECK_THAT(dsp::logKnobValue(2.0, 10.0, 2.0), WithinRel(10.0, 1e-12));
    CHECK_THAT(dsp::logKnobPosition(2.0, 10.0, 1.0), WithinAbs(0.0, 1e-12));
    CHECK_THAT(dsp::logKnobPosition(2.0, 10.0, 20.0), WithinAbs(1.0, 1e-12));

    for (double p = 0.0; p <= 1.0; p += 0.05)
        CHECK_THAT(dsp::logKnobPosition(2.0, 10.0, dsp::logKnobValue(2.0, 10.0, p)),
                   WithinAbs(p, 1e-12));
}
