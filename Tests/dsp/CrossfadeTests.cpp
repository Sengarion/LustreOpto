// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §6: model and core switches crossfade over 20 ms, oversampling pipelines over 10 ms,
// both linear. Header contract (DSPCommon.h): after start(), nextGain() returns the incoming gain
// 1/N, 2/N, ..., 1 over N samples; the outgoing gain is 1 - nextGain(); when idle it returns 1.
//
// Pass criteria:
//   * setLengthSeconds(0.020, 48000) -> length 960; setLengthSeconds(0.010, 96000 x 8) -> 7680
//   * after start(): nextGain() is strictly increasing, the k-th value is exactly k/N (so the first
//     is 1/N and the N-th is exactly 1.0), isActive() is true until the N-th call returns and
//     false immediately after
//   * idle (fresh object, after setLength, after a completed fade, after further calls): exactly
//     1.0 and isActive() false
//   * start() in the middle of a fade restarts from 1/N; setLength() in the middle of a fade
//     goes idle
//   * incoming + outgoing gain = 1 at every sample (equal-gain crossfade); the gain curve is
//     linear: constant step 1/N to within 1e-15

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <algorithm>
#include <cmath>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

TEST_CASE("DSP 6 LinearCrossfade lengths: 20 ms and 10 ms at the processing rate", "[dsp]")
{
    dsp::LinearCrossfade fade;

    fade.setLengthSeconds(0.020, 48000.0);
    CHECK(fade.getLength() == 960);

    fade.setLengthSeconds(0.010, 96000.0 * 8.0);
    CHECK(fade.getLength() == 7680);

    fade.setLengthSeconds(0.020, 44100.0);
    CHECK(fade.getLength() == 882);

    fade.setLengthSeconds(0.010, 48000.0 * 4.0);
    CHECK(fade.getLength() == 1920);

    // A fade is at least one sample long.
    fade.setLength(0);
    CHECK(fade.getLength() == 1);
    fade.setLength(-5);
    CHECK(fade.getLength() == 1);
}

TEST_CASE("DSP 6 LinearCrossfade ramps 1/N ... 1 exactly, then idles at 1", "[dsp]")
{
    for (const int length : {960, 7680, 1, 2, 882})
    {
        CAPTURE(length);

        dsp::LinearCrossfade fade;
        fade.setLength(length);

        // Idle until started.
        CHECK_FALSE(fade.isActive());
        CHECK(tst::exactlyEqual(fade.nextGain(), 1.0));
        CHECK_FALSE(fade.isActive());

        fade.start();
        CHECK(fade.isActive());

        double previous = 0.0;
        double maxStepDeviation = 0.0;
        const double n = static_cast<double>(length);

        for (int k = 1; k <= length; ++k)
        {
            CHECK(fade.isActive()); // still active before the k-th value is drawn

            const double gain = fade.nextGain();

            if (!(gain > previous)) // strictly increasing
            {
                CAPTURE(k, gain, previous);
                FAIL_CHECK("crossfade gain is not strictly increasing");
            }

            if (!tst::exactlyEqual(gain, static_cast<double>(k) / n))
            {
                CAPTURE(k, gain);
                FAIL_CHECK("crossfade gain is not exactly k/N");
            }

            if (k == 1)
                CHECK(tst::exactlyEqual(gain, 1.0 / n));

            maxStepDeviation = std::max(maxStepDeviation, std::abs((gain - previous) - 1.0 / n));

            // Equal-gain crossfade: incoming + outgoing = 1 (outgoing = 1 - incoming).
            CHECK(std::abs(gain + (1.0 - gain) - 1.0) < 1.0e-15);

            previous = gain;
        }

        // Linear: the step is 1/N everywhere (rounding only).
        CHECK(maxStepDeviation < 1.0e-15);

        // The N-th value is exactly 1.0 and the fade ends right after it.
        CHECK(tst::exactlyEqual(previous, 1.0));
        CHECK_FALSE(fade.isActive());

        // Idle again: 1.0 forever.
        for (int i = 0; i < 10; ++i)
        {
            CHECK(tst::exactlyEqual(fade.nextGain(), 1.0));
            CHECK_FALSE(fade.isActive());
        }
    }
}

TEST_CASE("DSP 6 LinearCrossfade restarts from 1/N and setLength goes idle", "[dsp]")
{
    dsp::LinearCrossfade fade;
    fade.setLengthSeconds(0.020, 48000.0); // N = 960
    const double n = 960.0;

    SECTION("a default-constructed fade is idle")
    {
        dsp::LinearCrossfade fresh;
        CHECK_FALSE(fresh.isActive());
        CHECK(tst::exactlyEqual(fresh.nextGain(), 1.0));
    }

    SECTION("start() in the middle of a fade restarts from 1/N")
    {
        fade.start();

        for (int i = 0; i < 400; ++i)
            fade.nextGain();

        CHECK(fade.isActive());
        fade.start();
        CHECK(fade.isActive());
        CHECK(tst::exactlyEqual(fade.nextGain(), 1.0 / n));
        CHECK(tst::exactlyEqual(fade.nextGain(), 2.0 / n));

        // And it still takes N draws in total from the restart.
        for (int i = 2; i < 960; ++i)
            fade.nextGain();

        CHECK_FALSE(fade.isActive());
    }

    SECTION("start() on the very last sample restarts a full fade")
    {
        fade.start();

        for (int i = 0; i < 959; ++i)
            fade.nextGain();

        CHECK(fade.isActive());
        fade.start();
        CHECK(tst::exactlyEqual(fade.nextGain(), 1.0 / n));
    }

    SECTION("start() after a completed fade runs a new full fade")
    {
        fade.start();

        for (int i = 0; i < 960; ++i)
            fade.nextGain();

        CHECK_FALSE(fade.isActive());
        fade.start();
        CHECK(fade.isActive());
        CHECK(tst::exactlyEqual(fade.nextGain(), 1.0 / n));
    }

    SECTION("setLength() in the middle of a fade goes idle at 1.0")
    {
        fade.start();

        for (int i = 0; i < 100; ++i)
            fade.nextGain();

        fade.setLength(480);
        CHECK(fade.getLength() == 480);
        CHECK_FALSE(fade.isActive());
        CHECK(tst::exactlyEqual(fade.nextGain(), 1.0));
    }
}
