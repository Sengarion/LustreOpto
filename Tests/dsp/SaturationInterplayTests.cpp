// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Saturation interplay (docs/RESEARCH_AND_PLAN.md §3, §9.6, §9.7): Input Drive, compression and
// Heat produce different saturation, at different points. The control path and the audio path run
// together as the plugin runs them (one oversampled pipeline, 192 kHz). Expectations come from the
// plan's mechanisms: transformer = odd and LF-weighted; FIXED's fast release ripples the gain on
// LF and adds AM products that a slower MANUAL setting doesn't; the ECC83 sees transients before
// the opto catches them; Heat moves the tubes' operating point with the GR, not the level.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "dsp/AudioPath.h"
#include "dsp/Calibration.h"
#include "dsp/ControlPath.h"

#include <array>
#include <cmath>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;
namespace test = lustreopto::dsptest;

namespace
{
constexpr double fs = 192000.0;

double amplitudeForDbu(double dbu)
{
    return std::sqrt(2.0) * test::fromDb(dsp::dbuToDbfs(dbu));
}

/** One mono channel of the plugin's pipeline: input transformer -> control path -> the rest. */
struct Chain
{
    dsp::ControlPath control;
    dsp::AudioPath path;
    double heat = 0.0;

    Chain(dsp::TimingMode mode, double attackMs, double releaseSeconds, double thresholdDbu,
          double heatAmount = 0.0)
        : heat(heatAmount)
    {
        dsp::ControlSettings s;
        s.thresholdDbfs = dsp::dbuToDbfs(thresholdDbu);
        s.ratio = 4.0;
        s.attackSeconds = attackMs * 1.0e-3;
        s.releaseSeconds = releaseSeconds;
        s.timing = mode;
        control.setSettings(s);
        control.prepare(fs);
        path.prepare(fs);
    }

    double process(double x)
    {
        const double key = path.inputStage(x);
        double gain = 1.0;
        control.process(&key, 1, &gain, 1);
        return path.outputStages(gain, 1.0, heat);
    }

    double gainReductionDb() const { return control.getGainReductionDb(0); }
};

/** Harmonic magnitudes 1...4 of y over [from, from + count), against a sine of `hz` that started
    at sample 0. */
std::array<double, 5> harmonics(const std::vector<double>& y, double hz, long from, long count)
{
    std::array<double, 5> re{}, im{}, mag{};

    for (long n = from; n < from + count; ++n)
    {
        const double phase = 2.0 * test::pi * hz * static_cast<double>(n) / fs;

        for (std::size_t k = 1; k < re.size(); ++k)
        {
            re[k] += y[static_cast<std::size_t>(n)] * std::cos(static_cast<double>(k) * phase);
            im[k] += y[static_cast<std::size_t>(n)] * std::sin(static_cast<double>(k) * phase);
        }
    }

    for (std::size_t k = 1; k < re.size(); ++k)
        mag[k] = 2.0 * std::hypot(re[k], im[k]) / static_cast<double>(count);

    return mag;
}

std::vector<double> run(Chain& chain, double amplitude, double hz, double seconds,
                        double startSeconds = 0.0)
{
    const auto total = static_cast<long>(seconds * fs);
    const auto start = static_cast<long>(startSeconds * fs);
    std::vector<double> y(static_cast<std::size_t>(total));

    for (long n = 0; n < total; ++n)
    {
        const double x =
            n < start ? 0.0
                      : amplitude * std::sin(2.0 * test::pi * hz * static_cast<double>(n) / fs);
        y[static_cast<std::size_t>(n)] = chain.process(x);

        if (n % 4096 == 4095)
        {
            chain.control.flushDenormals();
            chain.path.flushDenormals();
        }
    }

    return y;
}

long samples(double seconds)
{
    return static_cast<long>(std::lround(seconds * fs));
}
} // namespace

TEST_CASE("Drive with GR held off: odd, LF-weighted transformer saturation", "[interplay]")
{
    // Plan §9.6, first item. Threshold at the top (+20 dBu) and a +30 dBu tone (as from Input
    // Drive): the input transformer dominates.
    const auto measure = [](double hz)
    {
        dsp::AudioPath path;
        path.prepare(fs);
        std::vector<double> y(static_cast<std::size_t>(samples(2.0)));

        for (long n = 0; n < samples(2.0); ++n)
        {
            path.inputStage(amplitudeForDbu(30.0) *
                            std::sin(2.0 * test::pi * hz * static_cast<double>(n) / fs));
            y[static_cast<std::size_t>(n)] = path.outputStages(1.0, 1.0);
        }

        return harmonics(y, hz, samples(1.0), samples(1.0));
    };

    const auto low = measure(40.0);
    const auto mid = measure(1000.0);
    const auto thd = [](const std::array<double, 5>& h)
    { return std::sqrt(h[2] * h[2] + h[3] * h[3] + h[4] * h[4]) / h[1]; };
    INFO("40 Hz: H2 " << low[2] / low[1] << ", H3 " << low[3] / low[1] << "; THD 40 Hz "
                      << thd(low) << ", 1 kHz " << thd(mid));
    CHECK(low[3] > low[2]);
    CHECK(thd(low) > thd(mid));
}

TEST_CASE("FIXED's fast release ripples on LF; a slower MANUAL setting doesn't", "[interplay]")
{
    // Plan §9.6, second item: a 50 Hz tone with about 12 dB of GR. FIXED (attack 0.06 ms,
    // release 3 ms plus the cell's 10 ms) follows each half cycle, so the gain ripples at 100 Hz
    // and puts AM products on H3. MANUAL with Attack 30 ms and Release 0.5 s (markings) holds.
    const auto distortion = [](dsp::TimingMode mode, double& gr)
    {
        Chain chain(mode, 30.0, 0.5, -10.0);
        const auto y = run(chain, amplitudeForDbu(14.0), 50.0, 3.0);
        gr = chain.gainReductionDb();
        const auto h = harmonics(y, 50.0, samples(2.0), samples(1.0));
        return h[3] / h[1];
    };

    double grFixed = 0.0, grManual = 0.0;
    const double fixed = distortion(dsp::TimingMode::Fixed, grFixed);
    const double manual = distortion(dsp::TimingMode::Manual, grManual);
    INFO("H3/H1: FIXED " << fixed << " (GR " << grFixed << " dB), MANUAL " << manual << " (GR "
                         << grManual << " dB)");
    REQUIRE(grManual > 11.0);
    REQUIRE(grManual < 14.0);
    CHECK(fixed > 3.0 * manual);
}

TEST_CASE("A slow-attack burst hits the ECC83 at its onset; H2 falls as GR settles",
          "[interplay]")
{
    // Plan §9.6, third item. Attack marked 300 ms (51 ms), a hot 1 kHz burst from silence. H2
    // (ECC83 plus push-pull imbalance, both after the opto) in the first 10 ms against 0.6 s in.
    Chain chain(dsp::TimingMode::Manual, 300.0, 10.0, -10.0);
    const auto y = run(chain, amplitudeForDbu(20.0), 1000.0, 0.7, 0.1);
    const auto onset = harmonics(y, 1000.0, samples(0.102), samples(0.010));
    const auto settled = harmonics(y, 1000.0, samples(0.680), samples(0.010));
    INFO("H2/H1 onset " << onset[2] / onset[1] << ", settled " << settled[2] / settled[1]
                        << "; GR settled " << chain.gainReductionDb() << " dB");
    REQUIRE(chain.gainReductionDb() > 10.0);
    CHECK(onset[2] / onset[1] > 3.0 * settled[2] / settled[1]);
}

TEST_CASE("Heat 0 is bit-identical to the path without Heat", "[interplay][heat]")
{
    // Plan §9.7.
    dsp::AudioPath a, b;
    a.prepare(fs);
    b.prepare(fs);
    test::DeterministicNoise noise(11u);

    for (long n = 0; n < samples(1.0); ++n)
    {
        const double x = 0.8 * noise.next();
        const double gain = 0.1 + 0.9 * (0.5 + 0.5 * std::sin(static_cast<double>(n) * 1.0e-4));
        a.inputStage(x);
        b.inputStage(x);
        REQUIRE(test::exactlyEqual(a.outputStages(gain, 2.0), b.outputStages(gain, 2.0, 0.0)));
    }
}

TEST_CASE("Heat drives the tubes with the GR, keeps the level, and leaves the detector alone",
          "[interplay][heat]")
{
    // The same burst as above, Heat 0 against 100 %.
    Chain cool(dsp::TimingMode::Manual, 300.0, 10.0, -10.0, 0.0);
    Chain hot(dsp::TimingMode::Manual, 300.0, 10.0, -10.0, 1.0);
    const auto yCool = run(cool, amplitudeForDbu(20.0), 1000.0, 0.7, 0.1);
    const auto yHot = run(hot, amplitudeForDbu(20.0), 1000.0, 0.7, 0.1);
    const auto onset = harmonics(yHot, 1000.0, samples(0.102), samples(0.010));
    const auto hotSettled = harmonics(yHot, 1000.0, samples(0.680), samples(0.010));
    const auto coolSettled = harmonics(yCool, 1000.0, samples(0.680), samples(0.010));
    INFO("H2/H1: hot onset " << onset[2] / onset[1] << ", hot settled "
                             << hotSettled[2] / hotSettled[1] << ", cool settled "
                             << coolSettled[2] / coolSettled[1]);

    // The detector hears the input transformer, before Heat: identical GR.
    CHECK(test::exactlyEqual(hot.gainReductionDb(), cool.gainReductionDb()));

    // Heat 100 %: the tubes still see the uncompressed level, so H2 stays near its onset value,
    // far above the cool path's.
    CHECK(hotSettled[2] / hotSettled[1] > 0.5 * onset[2] / onset[1]);
    CHECK(hotSettled[2] / hotSettled[1] > 3.0 * coolSettled[2] / coolSettled[1]);

    // ...and the level stays put (fundamental within 0.5 dB).
    CHECK_THAT(test::toDb(hotSettled[1] / coolSettled[1]), WithinAbs(0.0, 0.5));
}
