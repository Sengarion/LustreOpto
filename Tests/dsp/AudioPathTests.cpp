// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// CL 1B audio path (Source/dsp/AudioPath.h; docs/RESEARCH_AND_PLAN.md §1.1, §3, §4, §9.6).
// Expected values come from the Lydkraft spec sheet (-3 dB at 5 Hz; THD+N 0.15 % at 40 Hz
// for 0 and +10 dBu; < 1 % at +21 dBu in and +26 dBu out) and from the plan's saturation
// signatures (transformers odd and LF-weighted; ECC83 H2; push-pull odd). The top end comes from
// the dataset's sine sweeps instead of the spec's -3 dB at 25 kHz: two coincident poles at
// 31.8 kHz (tools/dataset/response.py; DECISIONS 2026-12-09).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "dsp/AudioPath.h"
#include "dsp/Calibration.h"

#include <array>
#include <cmath>
#include <functional>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;
namespace test = lustreopto::dsptest;

namespace
{
constexpr double fs = 192000.0; // 4x oversampling at 48 kHz, the default

/** Peak amplitude in signal units of a sine at dbu (RMS). */
double amplitudeForDbu(double dbu)
{
    return std::sqrt(2.0) * test::fromDb(dsp::dbuToDbfs(dbu));
}

struct Harmonics
{
    std::array<double, 10> magnitude{}; ///< index k = harmonic k (1 = fundamental)

    double thd() const
    {
        double sum = 0.0;

        for (std::size_t k = 2; k < magnitude.size(); ++k)
            sum += magnitude[k] * magnitude[k];

        return std::sqrt(sum) / magnitude[1];
    }
};

/** Runs a sine of the given amplitude and frequency through `stage` for `settle` seconds, then
    measures harmonics 1...9 over a whole number of periods (about 0.5 s). */
Harmonics measure(const std::function<double(double)>& stage, double amplitude, double hz,
                  double settle = 1.0)
{
    const auto settleSamples = static_cast<long>(settle * fs);
    const long periods = std::max(1L, std::lround(0.5 * hz));
    const auto count = static_cast<long>(std::lround(static_cast<double>(periods) * fs / hz));
    std::array<double, 10> re{}, im{};

    for (long n = 0; n < settleSamples + count; ++n)
    {
        const double phase = 2.0 * test::pi * hz * static_cast<double>(n) / fs;
        const double y = stage(amplitude * std::sin(phase));

        if (n >= settleSamples)
            for (std::size_t k = 1; k < re.size(); ++k)
            {
                re[k] += y * std::cos(static_cast<double>(k) * phase);
                im[k] += y * std::sin(static_cast<double>(k) * phase);
            }
    }

    Harmonics h;

    for (std::size_t k = 1; k < re.size(); ++k)
        h.magnitude[k] = 2.0 * std::hypot(re[k], im[k]) / static_cast<double>(count);

    return h;
}

/** The whole audio path at a fixed opto gain and makeup. */
std::function<double(double)> wholePath(dsp::AudioPath& path, double optoGain = 1.0,
                                        double makeupDb = 0.0)
{
    path.prepare(fs);
    const double makeup = dsp::dbToGain(makeupDb);
    return [&path, optoGain, makeup](double x)
    {
        path.inputStage(x);
        return path.outputStages(optoGain, makeup);
    };
}
} // namespace

TEST_CASE("Audio path: unity gain mid-band, -3 dB near 5 Hz and 20.4 kHz", "[audiopath]")
{
    const double a = amplitudeForDbu(-20.0);
    const auto gainDb = [&](double hz)
    {
        dsp::AudioPath path;
        return test::toDb(measure(wholePath(path), a, hz, 2.0).magnitude[1] / a);
    };

    CHECK_THAT(gainDb(1000.0), WithinAbs(0.0, 0.05));
    CHECK_THAT(gainDb(100.0), WithinAbs(0.0, 0.1));
    CHECK_THAT(gainDb(20.0), WithinAbs(0.0, 0.5));
    // Two poles at 31.8 kHz: -20 log10(1 + (f / 31.8 kHz)^2), so -0.82 dB at 10 kHz, -2.90 dB at
    // 20 kHz, and -3 dB at 31.8 kHz x sqrt(sqrt(2) - 1) = 20.4 kHz.
    const auto twoPoles = [](double hz) { return -20.0 * std::log10(1.0 + std::pow(hz / 31800.0, 2.0)); };
    CHECK_THAT(gainDb(10000.0), WithinAbs(twoPoles(10000.0), 0.03));
    CHECK_THAT(gainDb(20000.0), WithinAbs(twoPoles(20000.0), 0.03));
    CHECK_THAT(gainDb(20420.0), WithinAbs(-3.0, 0.05));
    CHECK_THAT(gainDb(5.0), WithinAbs(-3.0, 1.5));
}

TEST_CASE("Audio path: silence in gives exactly silence out", "[audiopath]")
{
    dsp::AudioPath path;
    auto stage = wholePath(path);

    for (int n = 0; n < 48000; ++n)
        REQUIRE(test::exactlyEqual(stage(0.0), 0.0));
}

TEST_CASE("Audio path THD at 40 Hz is about 0.15 % for 0 and +10 dBu (spec)", "[audiopath]")
{
    dsp::AudioPath quiet, nominal;
    const double at0 = measure(wholePath(quiet), amplitudeForDbu(0.0), 40.0, 2.0).thd();
    const double at10 = measure(wholePath(nominal), amplitudeForDbu(10.0), 40.0, 2.0).thd();
    INFO("THD 40 Hz: 0 dBu " << 100.0 * at0 << " %, +10 dBu " << 100.0 * at10 << " %");

    // The spec gives 0.15 % at both levels. The model's distortion grows with level, so it is
    // calibrated to about 0.15 % at +10 dBu and stays below that at 0 dBu.
    CHECK(at10 > 0.0010);
    CHECK(at10 < 0.0020);
    CHECK(at0 < 0.0015);
}

TEST_CASE("Audio path stays under 1 % THD at the spec's maximum levels", "[audiopath]")
{
    // Max input +21 dBu (1 kHz, no GR, Gain 0 dB) and max output +26 dBu (+6 dBu in, Gain 20 dB).
    dsp::AudioPath in, out;
    const double maxIn = measure(wholePath(in), amplitudeForDbu(21.0), 1000.0).thd();
    const double maxOut = measure(wholePath(out, 1.0, 20.0), amplitudeForDbu(6.0), 1000.0).thd();
    INFO("THD 1 kHz: +21 dBu in " << 100.0 * maxIn << " %, +26 dBu out " << 100.0 * maxOut
                                  << " %");
    CHECK(maxIn < 0.01);
    CHECK(maxOut < 0.01);
    CHECK(maxOut > 0.003); // the output stage is near its limit there
}

TEST_CASE("Transformer saturation is odd and LF-weighted", "[audiopath][saturation]")
{
    // Plan §9.6: H3 > H2, and THD at 40 Hz > THD at 1 kHz, for the same level.
    const auto transformer = [](dsp::TransformerStage& t)
    {
        t.prepare(dsp::AudioPathConstants::inputTransformer, fs);
        return [&t](double x)
        {
            return t.process(x * dsp::AudioPathConstants::voltsPerUnit) /
                   dsp::AudioPathConstants::voltsPerUnit;
        };
    };

    dsp::TransformerStage low, high;
    const double a = amplitudeForDbu(30.0); // driven hard, as by Input Drive
    const auto h40 = measure(transformer(low), a, 40.0, 2.0);
    const auto h1k = measure(transformer(high), a, 1000.0);
    INFO("40 Hz: H2 " << h40.magnitude[2] << ", H3 " << h40.magnitude[3] << ", THD " << h40.thd()
                      << "; 1 kHz THD " << h1k.thd());
    CHECK(h40.magnitude[3] > 100.0 * h40.magnitude[2]);
    CHECK(h40.thd() > 10.0 * h1k.thd());
}

TEST_CASE("ECC83 stage adds mostly H2; the push-pull stage mostly H3", "[audiopath][saturation]")
{
    dsp::TubeStage ecc83;
    ecc83.prepare(fs);
    ecc83.setDrive(0.0);
    const double grid = 0.5; // volts peak, a hot transient at the grid
    const auto tube = measure([&](double x) { return ecc83.process(x); }, grid, 1000.0);
    INFO("ECC83: H2 " << tube.magnitude[2] / tube.magnitude[1] << ", H3 "
                      << tube.magnitude[3] / tube.magnitude[1]);
    CHECK(tube.magnitude[2] > 3.0 * tube.magnitude[3]);

    dsp::PushPullStage pushPull;
    pushPull.prepare(fs);
    const double volts = 40.0;
    const auto pp = measure([&](double x) { return pushPull.process(x); }, volts, 1000.0);
    INFO("push-pull: H2 " << pp.magnitude[2] / pp.magnitude[1] << ", H3 "
                          << pp.magnitude[3] / pp.magnitude[1]);
    CHECK(pp.magnitude[3] > 3.0 * pp.magnitude[2]);
    CHECK(pp.magnitude[2] > 0.0); // the imbalance leaves some even order
}

TEST_CASE("Gain sits before the tubes: their H2 follows the output level", "[audiopath][saturation]")
{
    // Service manual schematic (DECISIONS 2026-11-26): the Gain pot is a passive attenuator between
    // the gain-reduction element and the first ECC83, ahead of a fixed-gain tube amplifier. So:
    // - the same output level gives the same tube colour, whether it comes from no GR and Gain 0
    //   or from 12 dB of GR made up by Gain +12 dB;
    // - at a fixed GR, Gain +12 dB drives the tubes 4x harder, and the ECC83's H2 (proportional to
    //   its grid swing, as is the push-pull imbalance's) grows 4x relative to the fundamental.
    const double a = amplitudeForDbu(4.0);
    const auto h2 = [&](double optoDb, double gainDb)
    {
        dsp::AudioPath path;
        const auto h = measure(wholePath(path, dsp::dbToGain(optoDb), gainDb), a, 1000.0);
        return h.magnitude[2] / h.magnitude[1];
    };

    const double plain = h2(0.0, 0.0);
    const double madeUp = h2(-12.0, 12.0);
    const double driven = h2(0.0, 12.0);
    INFO("H2/H1: plain " << plain << ", 12 dB GR + 12 dB Gain " << madeUp << ", Gain +12 dB "
                         << driven);
    CHECK_THAT(madeUp / plain, WithinAbs(1.0, 0.01));
    CHECK_THAT(driven / plain, WithinAbs(4.0, 0.6));
}

