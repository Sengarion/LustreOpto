// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// MatchedOnePole (Source/dsp/DSPCommon.h): the transformers' HF pole (DECISIONS 2026-12-09).
//
// Expected values come from the analog prototype H(s) = 1 / (1 + s / wp): |H(f)|^2 = 1 / (1 +
// (f / fp)^2), unity at DC. The design places the pole at exp(-wp / fs) and solves the zero so the
// magnitude is exact at matchHz.
//
// Pass criteria, with the transformers' pole (31.8 kHz) and match frequency (20 kHz), at every
// processing rate where the pole is used (88.2 kHz and up):
//   * DC gain 1 within 1e-12, and |H(matchHz)| the analog value within 1e-9 dB;
//   * from 20 Hz to 20 kHz, within 0.02 dB of the analog pole (the design's worst case is
//     0.017 dB at 88.2 kHz; a bilinear design prewarped at 20 kHz is 0.13 dB off there);
//   * the pole is exp(-2 pi fp / fs) within 1e-14 and the zero is inside the unit circle;
//   * process() has this response: its impulse response's DFT matches the closed form.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "DSPTestSupport.h"
#include "dsp/AudioPath.h"
#include "dsp/DSPCommon.h"

#include <cmath>
#include <complex>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
constexpr double poleHz = dsp::AudioPathConstants::hfPoleHz;
constexpr double matchHz = dsp::AudioPathConstants::hfMatchHz;

double analogDb(double hz)
{
    return -10.0 * std::log10(1.0 + (hz / poleHz) * (hz / poleHz));
}

std::complex<double> response(const dsp::MatchedOnePoleCoeffs& c, double hz, double rate)
{
    const auto z1 = std::polar(1.0, -2.0 * tst::pi * hz / rate);
    return c.gain * (1.0 + c.q * z1) / (1.0 - c.p * z1);
}
} // namespace

TEST_CASE("MatchedOnePole: the analog pole's magnitude across the audio band", "[dsp][models]")
{
    const double rate = GENERATE(88200.0, 96000.0, 176400.0, 192000.0, 352800.0, 384000.0);
    INFO(rate << " Hz");
    REQUIRE(poleHz <= dsp::maxDesignFrequencyRatio * rate);

    const auto c = dsp::makeMatchedOnePole(poleHz, matchHz, rate);
    CHECK(std::abs(c.p - std::exp(-2.0 * tst::pi * poleHz / rate)) < 1.0e-14);
    CHECK(std::abs(c.q) < 1.0);
    CHECK(std::abs(std::abs(response(c, 0.0, rate)) - 1.0) < 1.0e-12);
    CHECK(std::abs(tst::toDb(std::abs(response(c, matchHz, rate))) - analogDb(matchHz)) < 1.0e-9);

    double worst = 0.0;

    for (double hz = 20.0; hz <= 20000.0; hz *= 1.02)
        worst = std::max(worst, std::abs(tst::toDb(std::abs(response(c, hz, rate))) - analogDb(hz)));

    INFO("worst error " << worst << " dB");
    CHECK(worst < 0.02);
}

TEST_CASE("MatchedOnePole: process() has the designed response", "[dsp][models]")
{
    constexpr double rate = 96000.0;
    dsp::MatchedOnePole filter;
    filter.setCoefficients(dsp::makeMatchedOnePole(poleHz, matchHz, rate));
    std::vector<double> impulse(4096);

    for (std::size_t n = 0; n < impulse.size(); ++n)
        impulse[n] = filter.process(n == 0 ? 1.0 : 0.0);

    for (const double hz : {100.0, 1000.0, 10000.0, 20000.0, 40000.0})
    {
        std::complex<double> sum{};

        for (std::size_t n = 0; n < impulse.size(); ++n)
            sum += impulse[n] * std::polar(1.0, -2.0 * tst::pi * hz * static_cast<double>(n) / rate);

        INFO(hz << " Hz");
        CHECK(std::abs(sum - response(filter.coeffs, hz, rate)) < 1.0e-12);
    }

    filter.reset();
    CHECK(tst::exactlyEqual(filter.process(0.0), 0.0));
}
