// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The oversampler against its definition: zero-stuffing or decimation by 2 and a plain FIR
// convolution, in double, with a half-band filter designed here (a windowed sinc).

#include "dsp/HalfBandOversampler.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;

namespace
{
/** 4 m + 3 taps, cutoff at a quarter of the high rate: every second tap 0 except the middle, 1/2. */
std::vector<float> halfBand(int m)
{
    const int length = 4 * m + 3, middle = length / 2;
    std::vector<float> taps(static_cast<std::size_t>(length));

    for (int i = 0; i < length; ++i)
    {
        const int k = i - middle;
        const double window = 0.5 + 0.5 * std::cos(std::numbers::pi * k / (middle + 1.0));
        const double sinc = k == 0 ? 0.5 : std::sin(0.5 * std::numbers::pi * k) / (std::numbers::pi * k);
        taps[static_cast<std::size_t>(i)] = static_cast<float>(k != 0 && k % 2 == 0 ? 0.0 : sinc * window);
    }

    return taps;
}

/** y[i] = sum taps[k] x[i - k] in double. */
std::vector<double> convolve(const std::vector<double>& x, const std::vector<float>& taps)
{
    std::vector<double> y(x.size(), 0.0);

    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t k = 0; k < std::min(taps.size(), i + 1); ++k)
            y[i] += static_cast<double>(taps[k]) * x[i - k];

    return y;
}

std::vector<double> stuffed(const std::vector<double>& x)
{
    std::vector<double> y(2 * x.size(), 0.0);

    for (std::size_t i = 0; i < x.size(); ++i)
        y[2 * i] = 2.0 * x[i];

    return y;
}

std::vector<double> decimated(const std::vector<double>& x)
{
    std::vector<double> y(x.size() / 2);

    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = x[2 * i];

    return y;
}
} // namespace

TEST_CASE("DSP HalfBandOversampler: both directions are the plain FIR convolution, for any block sizes",
          "[oversampler]")
{
    const std::vector<dsp::HalfBandTaps> taps{{halfBand(29), halfBand(19)}, {halfBand(12), halfBand(8)}};
    dsp::HalfBandOversampler oversampler;
    oversampler.prepare(taps, 128);
    REQUIRE(oversampler.getFactor() == 4);

    std::mt19937 random(11);
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    std::vector<double> in[2], up[2], down[2];

    for (int run = 0; run < 40; ++run)
    {
        const int n = 1 + static_cast<int>(random() % 128);

        for (int ch = 0; ch < 2; ++ch)
        {
            std::vector<float> x(static_cast<std::size_t>(n)), y(x.size());

            for (auto& v : x)
            {
                v = noise(random);
                in[ch].push_back(static_cast<double>(v));
            }

            oversampler.up(ch, x.data(), n);
            up[ch].insert(up[ch].end(), oversampler.samples(ch), oversampler.samples(ch) + 4 * n);
            oversampler.down(ch, y.data(), n);
            down[ch].insert(down[ch].end(), y.begin(), y.end());
        }
    }

    // The latency is (118 + 78) / 2 / 2 + (50 + 34) / 2 / 4 = 49 + 10.5 samples; the all-pass's
    // 1.5 (0.5 is below 0.618) make it 61.
    CHECK(oversampler.getLatency() == 61);

    for (int ch = 0; ch < 2; ++ch)
    {
        const auto high = convolve(stuffed(convolve(stuffed(in[ch]), taps[0].up)), taps[1].up);
        const auto low =
            decimated(convolve(decimated(convolve(high, taps[1].down)), taps[0].down));
        double worstUp = 0.0, worstDown = 0.0;

        for (std::size_t i = 0; i < high.size(); ++i)
            worstUp = std::max(worstUp, std::abs(up[ch][i] - high[i]));

        // First-order Thiran all-pass for a delay D: (a + z^-1) / (1 + a z^-1), a = (1 - D) / (1 + D).
        const double a = (1.0 - 1.5) / (1.0 + 1.5);
        double x1 = 0.0, y1 = 0.0;

        for (std::size_t i = 0; i < low.size(); ++i)
        {
            const double y = a * low[i] + x1 - a * y1;
            x1 = low[i];
            y1 = y;
            worstDown = std::max(worstDown, std::abs(down[ch][i] - y));
        }

        // Float rounding over some 40 products of numbers up to 1.
        CHECK(worstUp < 1.0e-6);
        CHECK(worstDown < 1.0e-6);
    }
}

TEST_CASE("DSP HalfBandOversampler: no stages is a plain copy, and reset() empties every line",
          "[oversampler]")
{
    dsp::HalfBandOversampler direct;
    direct.prepare({}, 16);
    const std::vector<float> x{0.1f, -0.2f, 0.3f};
    std::vector<float> y(3);
    direct.up(1, x.data(), 3);
    direct.down(1, y.data(), 3);
    CHECK(y == x);
    CHECK(direct.getLatency() == 0);
    CHECK(direct.getFactor() == 1);

    dsp::HalfBandOversampler one;
    one.prepare({{halfBand(5), halfBand(3)}}, 16);
    std::vector<float> loud(16, 1.0f), silent(16, 0.0f), out(16);
    one.up(0, loud.data(), 16);
    one.down(0, out.data(), 16);
    one.reset();
    one.up(0, silent.data(), 16);
    one.down(0, out.data(), 16);
    CHECK(out == silent);
}
