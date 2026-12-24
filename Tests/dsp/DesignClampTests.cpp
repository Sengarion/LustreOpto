// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §4: "All filters use the processing rate. Clamp every design frequency to <= 0.45 fs."
// (The first-order low-pass and peaking clamp cases left with that code, DECISIONS 2026-11-24;
// the filters LustreOpto uses are checked at the clamp in their own tests.)
//
// Pass criterion: clampDesignFrequency(f, fs) <= 0.45 fs for every f, equals f when f <= 0.45 fs,
// and gives a positive finite value (and a positive finite bilinear constant) for f <= 0.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <cmath>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

TEST_CASE("DSP 4 clampDesignFrequency never exceeds 0.45 fs and leaves in-range values alone",
          "[dsp]")
{
    const double rates[] = {32000.0, 44100.0, 48000.0, 96000.0, 192000.0, 768000.0};

    for (const double rate : rates)
    {
        const double limit = 0.45 * rate;
        CAPTURE(rate, limit);

        // In range: returned unchanged, bit for bit.
        for (const double f : {1.0, 5.0, 120.0, 1000.0, 0.3 * rate, 0.1 * rate, 0.44 * rate, limit})
        {
            CAPTURE(f);
            CHECK(tst::exactlyEqual(dsp::clampDesignFrequency(f, rate), f));
        }

        // Out of range: never above 0.45 fs, and not pulled needlessly far below it.
        for (const double f :
             {limit * 1.0000001, 0.46 * rate, 0.5 * rate, rate, 10.0 * rate, 1.0e9})
        {
            CAPTURE(f);
            const double clamped = dsp::clampDesignFrequency(f, rate);
            CHECK(clamped <= limit);
            CHECK(std::abs(clamped / limit - 1.0) < 1.0e-12);
        }

        // Degenerate low end: prewarping must never see zero or a negative frequency.
        for (const double f : {0.0, -5.0, -1.0e9})
        {
            CAPTURE(f);
            const double clamped = dsp::clampDesignFrequency(f, rate);
            CHECK(clamped > 0.0);
            CHECK(std::isfinite(clamped));

            const double k = dsp::bilinearConstant(f, rate);
            CHECK(k > 0.0);
            CHECK(std::isfinite(k));
        }
    }
}
