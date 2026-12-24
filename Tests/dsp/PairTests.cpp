// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The two-channel sample type (Source/dsp/Pair.h): its polynomials against the maths library, and
// the two-channel engine against the one-channel model it must reproduce.

#include "dsp/AudioPath.h"
#include "dsp/BlockDelay.h"
#include "dsp/ControlPath.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;
using dsp::Pair;

TEST_CASE("DSP Pair: log10, 10^x and x^y match the maths library to 1e-13", "[pair]")
{
    double worstLog = 0.0, worstGain = 0.0, worstPower = 0.0;

    // -240...+60 dB, both lanes different.
    for (double db = -240.0; db <= 60.0; db += 0.0137)
    {
        const double x = std::pow(10.0, db / 20.0), y = x * 1.37;
        const Pair logs = dsp::log10Of(Pair{x, y});
        // Absolute below |log| = 1, where the result itself goes through 0.
        worstLog = std::max({worstLog, std::abs(logs[0] - std::log10(x)) / std::max(1.0, std::abs(db / 20.0)),
                             std::abs(logs[1] - std::log10(y)) / std::max(1.0, std::abs(db / 20.0))});

        const Pair gains = dsp::dbToGain(Pair{db, -db});
        worstGain = std::max({worstGain, std::abs(gains[0] / std::pow(10.0, db / 20.0) - 1.0),
                              std::abs(gains[1] / std::pow(10.0, -db / 20.0) - 1.0)});

        const Pair powers = dsp::powerOf(Pair{x, y}, -0.37);
        worstPower = std::max({worstPower, std::abs(powers[0] / std::pow(x, -0.37) - 1.0),
                               std::abs(powers[1] / std::pow(y, -0.37) - 1.0)});
    }

    CHECK(worstLog < 1.0e-13);
    CHECK(worstGain < 1.0e-13);
    CHECK(worstPower < 1.0e-13);

    // Exactly 1 for 0 dB, so no gain reduction is no change at all.
    CHECK_THAT(dsp::dbToGain(Pair{})[0], WithinAbs(1.0, 0.0));
}

TEST_CASE("DSP Pair: a NaN lane stays a NaN through the tube stage and leaves the other lane alone",
          "[pair]")
{
    dsp::BasicTubeStage<Pair> stage;
    dsp::TubeStage one;
    stage.prepare(192000.0);
    one.prepare(192000.0);

    for (int i = 0; i < 100; ++i)
    {
        const double x = 0.05 * std::sin(0.1 * i);
        const Pair y = stage.process(Pair{i < 50 ? x : std::numeric_limits<double>::quiet_NaN(), x});
        const double expected = one.process(x);
        CHECK(std::isnan(y[0]) == (i >= 50));
        CHECK_THAT(y[1], WithinAbs(expected, 1.0e-13));
    }
}

TEST_CASE("DSP Pair: ControlPath::processBlock() gives process()'s gains in every timing mode, "
          "linked or not, across changes",
          "[pair][control]")
{
    std::mt19937 random(5);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);

    for (const int detectorCount : {1, 2})
        for (const int outputs : {1, 2})
            for (const auto timing : {dsp::TimingMode::Fixed, dsp::TimingMode::Manual,
                                      dsp::TimingMode::FixedManual, dsp::TimingMode::FixedOpto})
            {
                dsp::ControlPath single, block;
                double worst = 0.0;

                for (auto* path : {&single, &block})
                {
                    path->prepare(96000.0);
                    path->setCellStrength(0, 1.03);
                    path->setCellStrength(1, 0.98);
                    path->setTimeScales(0, 1.1, 0.9);
                    path->setTimeScales(1, 0.9, 1.12);
                }

                for (int run = 0; run < 60; ++run)
                {
                    // Relinking, a mode change and the high-pass all happen on the way.
                    dsp::ControlSettings s;
                    s.thresholdDbfs = -25.0;
                    s.ratio = 6.0;
                    s.releaseSeconds = 0.1;
                    s.timing = run == 40 ? dsp::TimingMode::Manual : timing;
                    s.linked = run < 20 || run >= 30;
                    s.sidechainHighpassHz = run >= 50 ? 90.0 : 0.0;
                    single.setSettings(s);
                    block.setSettings(s);

                    const int n = 1 + static_cast<int>(random() % 256);
                    std::vector<Pair> in(static_cast<std::size_t>(n)), gains(in.size());
                    const double level = run % 7 == 0 ? 0.0 : 0.6 * (run % 5);

                    for (auto& x : in)
                        x = Pair{level * noise(random), 0.3 * level * noise(random)};

                    block.processBlock(in.data(), detectorCount, gains.data(), outputs, n);

                    for (std::size_t i = 0; i < in.size(); ++i)
                    {
                        const double x[2] = {in[i][0], in[i][1]};
                        double g[2] = {1.0, 1.0};
                        single.process(x, detectorCount, g, outputs);

                        for (std::size_t ch = 0; ch < static_cast<std::size_t>(outputs); ++ch)
                            worst = std::max(worst, std::abs(gains[i][ch] - g[ch]));
                    }
                }

                INFO("detectors " << detectorCount << ", outputs " << outputs << ", timing "
                                  << static_cast<int>(timing));
                CHECK(worst < 1.0e-12);
            }
}

TEST_CASE("DSP Pair: StereoAudioPath's blocks are two AudioPaths, each its own unit", "[pair][audio]")
{
    constexpr int factor = 4, base = 32, n = factor * base;
    const auto a = dsp::unitCharacter(2, 1.0), b = dsp::unitCharacter(16, 1.0);

    for (const bool analysis : {false, true})
        for (const double heat : {0.0, 0.6})
        {
            dsp::StereoAudioPath both;
            dsp::AudioPath left, right;
            both.prepare(192000.0);
            both.setUnits(a, b);
            both.setAnalysis(analysis);
            left.prepare(192000.0);
            left.setUnit(a);
            left.setAnalysis(analysis);
            right.prepare(192000.0);
            right.setUnit(b);
            right.setAnalysis(analysis);

            std::vector<Pair> x(n), volts(n), clean(n), gains(n), out(n), residual(n);
            const std::vector<double> makeup(base, 20.0), heats(base, heat);
            double worst = 0.0, worstResidual = 0.0, peak = 0.0;

            for (int run = 0; run < 200; ++run)
            {
                // Loud enough on the left to draw grid current (up to +18 dBFS and 26 dB of Gain).
                for (int i = 0; i < n; ++i)
                {
                    const auto j = static_cast<std::size_t>(i);
                    const double t = (run * n + i) / 192000.0;
                    x[j] = Pair{(run % 50) * 0.16 * std::sin(2.0 * dsp::pi * 110.0 * t),
                                0.4 * std::sin(2.0 * dsp::pi * 1310.0 * t)};
                    gains[j] = Pair{0.9 - 0.3 * std::sin(9.0 * t), 0.5};
                }

                both.inputBlock(x.data(), volts.data(), clean.data(), n);
                both.outputBlock(volts.data(), clean.data(), gains.data(), makeup.data(), heats.data(),
                                 base, factor, out.data(), residual.data());

                for (std::size_t i = 0; i < x.size(); ++i)
                {
                    const double key = left.inputStage(x[i][0]);
                    right.inputStage(x[i][1]);
                    worst = std::max(worst, std::abs(volts[i][0] * dsp::AudioPathConstants::unitsPerVolt - key));
                    const double l = left.outputStages(gains[i][0], 20.0, heat);
                    const double r = right.outputStages(gains[i][1], 20.0, heat);
                    peak = std::max(peak, std::abs(l));
                    worst = std::max({worst, std::abs(out[i][0] - l), std::abs(out[i][1] - r)});

                    if (analysis)
                        worstResidual = std::max({worstResidual, std::abs(residual[i][0] - left.getResidual()),
                                                  std::abs(residual[i][1] - right.getResidual())});
                }
            }

            INFO("analysis " << analysis << ", heat " << heat << ", peak " << peak);
            CHECK(worst < 1.0e-10 * peak);
            CHECK(worstResidual < 1.0e-10 * peak);
        }
}

TEST_CASE("DSP BlockDelay: whole samples, any block size, and a new delay keeps the past", "[delay]")
{
    dsp::BlockDelay delay;
    delay.prepare(70, 64);
    std::mt19937 random(3);
    std::vector<float> in, out;
    int current = 49;
    delay.setDelay(current);
    bool exact = true;

    for (int run = 0; run < 200; ++run)
    {
        if (run == 100)
            delay.setDelay(current = 61);
        if (run == 150)
            delay.setDelay(current = 0);

        const int n = 1 + static_cast<int>(random() % 64);
        const auto start = in.size();

        for (int i = 0; i < n; ++i)
            in.push_back(static_cast<float>(in.size() + 1));

        out.resize(in.size());
        std::copy(in.begin() + static_cast<std::ptrdiff_t>(start), in.end(),
                  out.begin() + static_cast<std::ptrdiff_t>(start));
        delay.process(out.data() + start, out.data() + start, n); // in place

        // Sample k holds k + 1, so the delayed one holds k + 1 - delay (0 before the start).
        for (std::size_t k = start; k < in.size(); ++k)
            exact = exact && std::lround(out[k]) == std::max(0L, static_cast<long>(k) + 1 - current);
    }

    CHECK(exact);
}
