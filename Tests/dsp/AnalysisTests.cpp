// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The analysis drawer's DSP: AudioPath's clean twin and residual (Source/dsp/AudioPath.h),
// LinearTubeStage (Source/dsp/TubeStage.h) and the rings (Source/dsp/AnalysisRings.h).
// Expected values come from linear-systems theory (a linear, time-varying gain path creates no
// harmonics of a steady sine; a nonlinearity's harmonics shrink with the level) and from the
// rings' own definitions, never from re-running the code under test.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "dsp/AnalysisRings.h"
#include "dsp/AudioPath.h"
#include "dsp/TubeStage.h"

#include <array>
#include <cmath>
#include <complex>
#include <vector>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dsp = lustreopto::dsp;
namespace test = lustreopto::dsptest;

namespace
{
constexpr double fs = 192000.0;

/** A time-varying opto gain (between 0.3 and 1 at 3 Hz), so the twin must follow the gain. */
double movingGain(long n)
{
    return 0.65 + 0.35 * std::sin(2.0 * test::pi * 3.0 * static_cast<double>(n) / fs);
}

struct RunResult
{
    double outputRms = 0.0;
    double residualRms = 0.0;
};

/** A sine through the path with analysis on from the start: RMS of the output and of the
    residual over the second half second. */
RunResult runSine(double amplitude, double hz, double makeup, double heat)
{
    dsp::AudioPath path;
    path.prepare(fs);
    path.setAnalysis(true);
    const auto settle = static_cast<long>(0.5 * fs);
    const auto count = static_cast<long>(0.5 * fs);
    double out2 = 0.0, res2 = 0.0;

    for (long n = 0; n < settle + count; ++n)
    {
        path.inputStage(amplitude * std::sin(2.0 * test::pi * hz * static_cast<double>(n) / fs));
        const double y = path.outputStages(movingGain(n), makeup, heat);

        if (n >= settle)
        {
            out2 += y * y;
            res2 += path.getResidual() * path.getResidual();
        }
    }

    return {std::sqrt(out2 / static_cast<double>(count)),
            std::sqrt(res2 / static_cast<double>(count))};
}

/** Complex amplitude of harmonic k of hz in x (a whole number of periods). */
std::complex<double> harmonic(const std::vector<double>& x, double hz, int k)
{
    std::complex<double> sum{};
    const double w = 2.0 * test::pi * hz * static_cast<double>(k) / fs;

    for (std::size_t n = 0; n < x.size(); ++n)
        sum += x[n] * std::polar(1.0, -w * static_cast<double>(n));

    return 2.0 * sum / static_cast<double>(x.size());
}
} // namespace

TEST_CASE("Analysis twin: a small signal leaves (almost) no residual, with the gain moving")
{
    // At -60 dBFS every stage is far inside its linear range (the transformer's H3 goes with the
    // square of the level, the ECC83 stays on one plate-table segment), so the residual must be
    // at least 80 dB below the output: the twin follows the opto gain, makeup and Heat exactly.
    for (const double hz : {40.0, 1000.0})
        for (const double heat : {0.0, 0.7})
        {
            const auto r = runSine(1.0e-3, hz, 4.0, heat);
            INFO(hz << " Hz, heat " << heat << ": output " << r.outputRms << ", residual "
                    << r.residualRms);
            REQUIRE(r.outputRms > 1.0e-4);
            CHECK(r.residualRms < 1.0e-4 * r.outputRms);
        }
}

TEST_CASE("Analysis twin: the residual grows with the level, as the saturation does")
{
    // A nonlinearity's products rise faster than the signal: 20 dB more level gives the residual
    // well over 20 dB more (H3 of the soft cores goes with the cube of the level).
    const auto quiet = runSine(0.03, 40.0, 1.0, 0.0);
    const auto loud = runSine(0.3, 40.0, 1.0, 0.0);
    INFO("quiet " << test::toDb(quiet.residualRms / quiet.outputRms) << " dB, loud "
                  << test::toDb(loud.residualRms / loud.outputRms) << " dB re output");
    CHECK(loud.residualRms / loud.outputRms > 5.0 * quiet.residualRms / quiet.outputRms);
}

TEST_CASE("Analysis twin: the residual holds the output's harmonics exactly")
{
    // The twin is linear, so a steady sine gives it no harmonics: harmonics 2...5 of the output
    // must all be in the residual, and nowhere else. Steady gain, +20 dBu at 100 Hz.
    constexpr double hz = 100.0;
    dsp::AudioPath path;
    path.prepare(fs);
    path.setAnalysis(true);
    const auto settle = static_cast<long>(2.0 * fs);
    const auto count = static_cast<long>(fs); // 100 whole periods
    std::vector<double> out, res;

    for (long n = 0; n < settle + count; ++n)
    {
        path.inputStage(1.0 * std::sin(2.0 * test::pi * hz * static_cast<double>(n) / fs));
        const double y = path.outputStages(0.5, 2.0, 0.0);

        if (n >= settle)
        {
            out.push_back(y);
            res.push_back(path.getResidual());
        }
    }

    const double h1 = std::abs(harmonic(out, hz, 1));

    for (int k = 2; k <= 5; ++k)
    {
        const auto ho = harmonic(out, hz, k), hr = harmonic(res, hz, k);
        INFO("H" << k << ": output " << test::toDb(std::abs(ho) / h1) << " dB, residual "
                 << test::toDb(std::abs(hr) / h1) << " dB re H1");
        CHECK(std::abs(ho - hr) < 1.0e-9 * h1);
    }

    // And harmonics there are (the spec's THD at this level is well above -80 dB).
    CHECK(std::abs(harmonic(res, hz, 3)) > 1.0e-4 * h1);
}

TEST_CASE("Analysis twin: switching on mid-stream continues from the path's state")
{
    // Without taking over the filter and capacitor states, the twin would start from rest and
    // its 2 Hz coupling high-passes would leave an error of the order of the signal for a second.
    dsp::AudioPath path;
    path.prepare(fs);
    constexpr double amplitude = 1.0e-3;
    double worst = 0.0;

    for (long n = 0; n < static_cast<long>(fs); ++n)
    {
        if (n == static_cast<long>(0.5 * fs))
            path.setAnalysis(true);

        path.inputStage(amplitude * std::sin(2.0 * test::pi * 40.0 * static_cast<double>(n) / fs));
        path.outputStages(movingGain(n), 1.0, 0.0);
        worst = std::max(worst, std::abs(path.getResidual()));
    }

    INFO("largest residual " << worst);
    CHECK(worst < 1.0e-4 * amplitude);
}

TEST_CASE("Analysis twin: off means no residual")
{
    dsp::AudioPath path;
    path.prepare(fs);
    path.setAnalysis(true);

    for (int n = 0; n < 1000; ++n)
    {
        path.inputStage(0.5 * std::sin(0.01 * n));
        path.outputStages(1.0, 1.0, 0.0);
    }

    REQUIRE(std::abs(path.getResidual()) > 0.0);
    path.setAnalysis(false);
    CHECK(test::exactlyEqual(path.getResidual(), 0.0));
    path.inputStage(0.5);
    path.outputStages(1.0, 1.0, 0.0);
    CHECK(test::exactlyEqual(path.getResidual(), 0.0));
}

TEST_CASE("LinearTubeStage is the ECC83 stage's small-signal response")
{
    // 10 uV at the grid stays on the rest point's plate-table segment, where TubeStage is linear;
    // the twin must match it (the coupling cap, cathode shelf and blocker included) to rounding.
    dsp::TubeStage tube;
    dsp::LinearTubeStage twin;
    tube.prepare(fs);
    twin.prepare(fs);
    double worst = 0.0, peak = 0.0;

    for (long n = 0; n < static_cast<long>(fs); ++n)
    {
        const double x = 1.0e-5 * std::sin(2.0 * test::pi * 20.0 * static_cast<double>(n) / fs);
        const double a = tube.process(x), b = twin.process(x);
        worst = std::max(worst, std::abs(a - b));
        peak = std::max(peak, std::abs(a));
    }

    INFO("peak " << peak << ", largest difference " << worst);
    REQUIRE(peak > 5.0e-6);
    CHECK(worst < 1.0e-9 * peak);
}

TEST_CASE("ScopeRing: the newest samples, oldest first, once published")
{
    dsp::ScopeRing ring;
    std::array<float, 4> out{}, add{};

    for (int i = 1; i <= 100; ++i)
        ring.push(static_cast<float>(i), static_cast<float>(-i));

    // Not published yet: the reader still sees the silence before.
    REQUIRE(ring.readLatest(out.data(), add.data(), 4) == 4);
    CHECK(test::exactlyEqual(out[3], 0.0f));

    ring.publish();
    REQUIRE(ring.readLatest(out.data(), add.data(), 4) == 4);

    for (int i = 0; i < 4; ++i)
    {
        CHECK(test::exactlyEqual(out[static_cast<std::size_t>(i)], static_cast<float>(97 + i)));
        CHECK(test::exactlyEqual(add[static_cast<std::size_t>(i)], static_cast<float>(-97 - i)));
    }

    CHECK(ring.readLatest(out.data(), add.data(), dsp::ScopeRing::size + 1) == 0);
}

TEST_CASE("GainReductionHistory: per 5 ms segment, the largest GR and the input's peak")
{
    dsp::GainReductionHistory history;
    history.prepare(48000.0); // 240 samples a segment
    CHECK_THAT(history.getSegmentSeconds(), WithinAbs(0.005, 1.0e-12));

    for (int i = 0; i < 2 * 240 + 100; ++i)
    {
        // The smallest gain and largest peak fall mid-segment; the rest is milder.
        const bool middle = i % 240 == 120;
        history.push(middle ? 0.5 : 0.9, middle ? 0.25 : 1.0, middle ? 0.8 : 0.1);
    }

    history.publish();
    CHECK(history.getWritten() == 2); // the third segment is not complete

    std::array<dsp::GainReductionHistory::Entry, 2> entries{};
    REQUIRE(history.readLatest(entries.data(), 2) == 2);

    for (const auto& entry : entries)
    {
        CHECK_THAT(entry.grDb[0], WithinAbs(20.0 * std::log10(2.0), 1.0e-5));
        CHECK_THAT(entry.grDb[1], WithinAbs(20.0 * std::log10(4.0), 1.0e-5));
        CHECK_THAT(entry.inputPeak, WithinRel(0.8f, 1.0e-6f));
    }

    // No gain reduction reads exactly 0 dB (380 samples: the open segment, then a whole one).
    for (int i = 0; i < 380; ++i)
        history.push(1.0, 1.0, 0.0);

    history.publish();
    REQUIRE(history.readLatest(entries.data(), 1) == 1);
    CHECK(test::exactlyEqual(entries[0].grDb[0], 0.0f));
}
