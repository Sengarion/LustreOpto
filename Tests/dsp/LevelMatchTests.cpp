// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Level Match (Source/dsp/LevelMatch.h): the gain that holds the output at the input's power.
// Expected values follow from the definition: gain = sqrt(input power / output power), a
// one-pole of 1.5 s on each, held below -70 dBFS, clamped to +-24 dB.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/LevelMatch.h"

#include <cmath>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;

namespace
{
constexpr double fs = 48000.0;

double toDb(double gain)
{
    return 20.0 * std::log10(gain);
}

/** Feeds `seconds` of constant input and output powers; returns the last gain. */
double feed(dsp::LevelMatcher& matcher, double inPower, double outPower, double seconds)
{
    double gain = 1.0;

    for (long n = 0; n < std::lround(seconds * fs); ++n)
        gain = matcher.process(inPower, outPower);

    return gain;
}
} // namespace

TEST_CASE("Level Match: the gain settles to the power ratio", "[levelmatch]")
{
    dsp::LevelMatcher matcher;
    matcher.prepare(fs);

    // Output 9 dB louder than the input: -9 dB. Output 12 dB quieter: +12 dB.
    CHECK_THAT(toDb(feed(matcher, 1.0e-2, 1.0e-2 * std::pow(10.0, 0.9), 15.0)),
               WithinAbs(-9.0, 0.01));
    matcher.reset();
    CHECK_THAT(toDb(feed(matcher, 1.0e-2, 1.0e-2 * std::pow(10.0, -1.2), 15.0)),
               WithinAbs(12.0, 0.01));
}

TEST_CASE("Level Match: slow, holds through silence, clamps at 24 dB", "[levelmatch]")
{
    dsp::LevelMatcher matcher;
    matcher.prepare(fs);

    // Equal powers settle to unity. A step of +10 dB on the output: one time constant later the
    // output tracker has covered 1 - 1/e of the step (the input tracker stays put).
    CHECK_THAT(toDb(feed(matcher, 1.0e-2, 1.0e-2, 15.0)), WithinAbs(0.0, 1e-6));
    const double step = 10.0;
    const double afterOneTau =
        toDb(feed(matcher, 1.0e-2, 1.0e-2 * std::pow(10.0, step / 10.0), 1.5));
    const double tracked = 1.0 + (std::pow(10.0, step / 10.0) - 1.0) * (1.0 - std::exp(-1.0));
    CHECK_THAT(afterOneTau, WithinAbs(-10.0 * std::log10(tracked), 0.01));

    // Silence on both sides for 30 s: the trackers fall below the floor and the gain holds.
    const double before = matcher.getGain();
    CHECK_THAT(feed(matcher, 0.0, 0.0, 30.0), WithinAbs(before, 1e-3));

    // An output 40 dB quieter than the input asks for +40 dB: clamped to +24.
    matcher.reset();
    CHECK_THAT(toDb(feed(matcher, 1.0e-2, 1.0e-6, 20.0)), WithinAbs(24.0, 1e-9));
}
