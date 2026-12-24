// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// FIX./2A's two-stage opto release (Source/dsp/ControlPath.h, TwoStageOpto). Expected values are
// the published figures of the classic T4-cell leveling amplifier (LA-2A; DECISIONS 2026-11-24):
// attack about 10 ms average; release about 60 ms for 50 %; complete release program-dependent,
// 0.5...5 s (reissue spec) or 1...15 s (original manual). "Complete" is taken as within 0.5 dB
// of no GR. Driven with a GR target in dB, as the timing network is.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/ControlPath.h"

#include <algorithm>
#include <cmath>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;

namespace
{
constexpr double fs = 48000.0;

int samples(double seconds)
{
    return static_cast<int>(std::lround(seconds * fs));
}

struct Release
{
    double halfSeconds = -1.0;     ///< until the GR is half of where the release started
    double completeSeconds = -1.0; ///< until it is below 0.5 dB
};

/** Holds `gainReductionDb` for `holdSeconds`, then releases to 0 and times the recovery. */
Release release(double gainReductionDb, double holdSeconds)
{
    dsp::TwoStageOpto opto;
    opto.prepare(fs);
    double gr = 0.0;

    for (int n = 0; n < samples(holdSeconds); ++n)
        gr = opto.process(gainReductionDb);

    const double start = gr;
    Release r;

    for (int n = 1; n < samples(30.0); ++n)
    {
        gr = opto.process(0.0);
        const double t = static_cast<double>(n) / fs;

        if (r.halfSeconds < 0.0 && gr <= 0.5 * start)
            r.halfSeconds = t;

        if (gr < 0.5)
        {
            r.completeSeconds = t;
            break;
        }
    }

    return r;
}
} // namespace

TEST_CASE("Two-stage opto: attack about 10 ms", "[opto2]")
{
    // A one-pole of 10 ms reaches 1 - 1/e = 63 % after 10 ms.
    dsp::TwoStageOpto opto;
    opto.prepare(fs);
    double gr = 0.0;

    for (int n = 0; n < samples(0.010); ++n)
        gr = opto.process(10.0);

    CHECK_THAT(gr / 10.0, WithinAbs(1.0 - std::exp(-1.0), 0.03));
}

TEST_CASE("Two-stage opto: steady GR equals the target", "[opto2]")
{
    dsp::TwoStageOpto opto;
    opto.prepare(fs);
    double gr = 0.0;

    for (int n = 0; n < samples(10.0); ++n)
        gr = opto.process(12.0);

    CHECK_THAT(gr, WithinAbs(12.0, 0.01));

    for (int n = 0; n < samples(60.0); ++n)
        gr = opto.process(0.0);

    CHECK_THAT(gr, WithinAbs(0.0, 1e-6));
}

TEST_CASE("Two-stage opto: half the GR back in about 60 ms", "[opto2]")
{
    // "Approximately 0.06 s for 50 % release", whatever came before, as long as the memory holds
    // less than half the GR.
    for (const auto& [db, hold] :
         {std::pair{10.0, 0.05}, std::pair{6.0, 0.3}, std::pair{10.0, 1.0}, std::pair{20.0, 10.0}})
    {
        INFO(db << " dB held " << hold << " s");
        const auto r = release(db, hold);
        CHECK_THAT(r.halfSeconds, WithinAbs(0.060, 0.002));
    }
}

TEST_CASE("Two-stage opto: never above the target", "[opto2]")
{
    // Under steady compression the memory hands over without overshoot.
    dsp::TwoStageOpto opto;
    opto.prepare(fs);
    double largest = 0.0;

    for (int n = 0; n < samples(20.0); ++n)
        largest = std::max(largest, opto.process(n < samples(10.0) ? 10.0 : 20.0));

    CHECK(largest <= 20.0 + 1e-12);
}

TEST_CASE("Two-stage opto: complete release is program-dependent, within the published ranges",
          "[opto2]")
{
    const auto peak = release(10.0, 0.05);    // a brief peak
    const auto phrase = release(10.0, 1.0);   // a second of moderate compression
    const auto heavy = release(20.0, 10.0);   // long, heavy compression
    INFO("peak " << peak.completeSeconds << " s, phrase " << phrase.completeSeconds
                 << " s, heavy " << heavy.completeSeconds << " s");

    // Both published ranges cover 1...5 s for ordinary material, and up to 15 s.
    CHECK(phrase.completeSeconds >= 0.5);
    CHECK(phrase.completeSeconds <= 5.0);
    CHECK(heavy.completeSeconds >= 1.0);
    CHECK(heavy.completeSeconds <= 15.0);

    // The longer and harder, the slower.
    CHECK(peak.completeSeconds < phrase.completeSeconds);
    CHECK(heavy.completeSeconds > 2.0 * phrase.completeSeconds);
}

TEST_CASE("Two-stage opto: the two stages differ by an order of magnitude", "[opto2]")
{
    // From half to complete takes far longer than the first half.
    for (const auto& [db, hold] : {std::pair{10.0, 1.0}, std::pair{20.0, 10.0}})
    {
        INFO(db << " dB held " << hold << " s");
        const auto r = release(db, hold);
        CHECK(r.completeSeconds - r.halfSeconds > 10.0 * r.halfSeconds);
    }
}
