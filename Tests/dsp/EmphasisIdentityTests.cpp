// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §9.5, "Emphasis identity": pre-emphasis -> de-emphasis with a linear core gives a
// null better than -100 dB. Contract for the filters: §5.1 (shelving pair, core table, one shared
// bilinear constant K).
//
// Pass criterion: for each of the four §5.1 cores, at fs = base x factor with
// base in {32000, 44100, 48000, 96000} and factor in {1, 2, 4, 8}:
//
//     null = 10 log10( sum (y - x)^2 / sum x^2 )  <  -100 dB
//
// where x is 1 s of seeded white noise (-12 dBFS RMS) plus a 30 Hz sine (amplitude 0.25), and
// y = de( k * pre(x) / k ) with the "linear core" gain k = 3.7. Every case goes to
// build/measurements/emphasis_identity.csv.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
constexpr double nullLimitDb = -100.0;
constexpr double linearCoreGain = 3.7;

/** 1 s of white noise at -12 dBFS RMS plus a 30 Hz sine, at the processing rate. */
std::vector<double> makeIdentitySignal(double rate)
{
    const auto count = static_cast<std::size_t>(std::llround(rate));

    // Uniform noise on [-1, 1) has RMS 1/sqrt(3).
    const double noiseScale = std::sqrt(3.0) * tst::fromDb(-12.0);

    tst::DeterministicNoise noise(0x5EED0F5A7ULL);
    std::vector<double> x(count);

    for (std::size_t n = 0; n < count; ++n)
    {
        const double sine = 0.25 * std::sin(2.0 * tst::pi * 30.0 * static_cast<double>(n) / rate);
        x[n] = noiseScale * noise.next() + sine;
    }

    return x;
}

/** x -> pre -> *k -> /k -> de, returns 10 log10(error energy / signal energy). */
double identityNullDb(const dsp::FirstOrderCoeffs& preCoeffs, const dsp::FirstOrderCoeffs& deCoeffs,
                      const std::vector<double>& x)
{
    auto pre = tst::makeSection(preCoeffs);
    auto de = tst::makeSection(deCoeffs);

    double errorEnergy = 0.0;
    double signalEnergy = 0.0;

    for (const double sample : x)
    {
        double v = pre.process(sample);
        v *= linearCoreGain; // the "linear core": f(g x) / g with f linear
        v /= linearCoreGain;
        const double y = de.process(v);

        errorEnergy += (y - sample) * (y - sample);
        signalEnergy += sample * sample;
    }

    // An exactly-zero error would give -inf; floor it far below anything physical.
    return 10.0 * std::log10(std::max(errorEnergy, 1.0e-300) / signalEnergy);
}
} // namespace

TEST_CASE("DSP 9.5 emphasis identity: null < -100 dB for every core at every rate",
          "[dsp][spec9]")
{
    const double baseRates[] = {32000.0, 44100.0, 48000.0, 96000.0};
    const int factors[] = {1, 2, 4, 8};
    const auto models = tst::shelfModels();

    auto csv = tst::openMeasurementCsv("emphasis_identity.csv", "model,base,factor,fs,null_dB");
    REQUIRE(csv.is_open());

    double worstNullDb = -1.0e9;
    std::string worstCase;
    int caseCount = 0;

    for (const double base : baseRates)
    {
        for (const int factor : factors)
        {
            const double rate = base * factor;
            const auto x = makeIdentitySignal(rate);

            for (const auto& model : models)
            {
                const auto pair = model.design(rate);
                const double nullDb = identityNullDb(pair.pre, pair.de, x);

                csv << model.name << ',' << static_cast<long long>(base) << ',' << factor << ','
                    << static_cast<long long>(rate) << ',' << nullDb << '\n';

                ++caseCount;

                if (nullDb > worstNullDb)
                {
                    worstNullDb = nullDb;
                    worstCase = model.name + " base " +
                                std::to_string(static_cast<long long>(base)) + " x" +
                                std::to_string(factor);
                }

                CAPTURE(model.name, base, factor, rate, nullDb);
                CHECK(nullDb < nullLimitDb);
            }
        }
    }

    csv.close();

    INFO("worst null " << worstNullDb << " dB (" << worstCase << ") over " << caseCount
                       << " cases; limit " << nullLimitDb << " dB");
    CHECK(caseCount == 4 * 4 * 4); // four cores x four base rates x four factors
    CHECK(worstNullDb < nullLimitDb);
}

TEST_CASE("DSP 9.5 emphasis identity: the null metric does detect a mismatched pair",
          "[dsp][spec9]")
{
    // Self-check of the measurement: a de-emphasis that is not the exact inverse of the
    // pre-emphasis must fail the -100 dB limit by a wide margin. Otherwise the test above could
    // pass for the wrong reason (e.g. a signal too quiet or a metric blind to small errors).
    const double rate = 96000.0;
    const auto x = makeIdentitySignal(rate);

    const double zeroHz = 120.0;
    const double gain = tst::fromDb(18.0);
    const auto reference = dsp::makeLowFrequencyEmphasis(zeroHz, gain, rate);

    SECTION("de designed with a 0.01 dB different shelf gain")
    {
        const auto wrong = dsp::makeLowFrequencyEmphasis(zeroHz, gain * tst::fromDb(0.01), rate);
        const double nullDb = identityNullDb(reference.pre, wrong.de, x);
        INFO("null with 0.01 dB gain mismatch: " << nullDb << " dB");
        CHECK(nullDb > nullLimitDb + 20.0);
    }

    SECTION("de designed for the wrong sample rate (88.2 kHz instead of 96 kHz)")
    {
        const auto wrong = dsp::makeLowFrequencyEmphasis(zeroHz, gain, 88200.0);
        const double nullDb = identityNullDb(reference.pre, wrong.de, x);
        INFO("null with sample-rate mismatch: " << nullDb << " dB");
        CHECK(nullDb > nullLimitDb + 20.0);
    }

    SECTION("pre and de taken from two different cores")
    {
        const auto wrong = dsp::makeLowFrequencyEmphasis(80.0, tst::fromDb(12.0), rate);
        const double nullDb = identityNullDb(reference.pre, wrong.de, x);
        INFO("null with core mismatch: " << nullDb << " dB");
        CHECK(nullDb > nullLimitDb + 20.0);
    }
}
