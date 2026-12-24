// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Static gain computer (Source/dsp/GainComputer.h; docs/RESEARCH_AND_PLAN.md §4.3, §9.1-9.2).
// Expected values come from the hardware's threshold definition (1 dB of GR), the knee formula
// written out by hand, and GR points measured from the dataset by tools/dataset/static_curve.py,
// typed in here. None are produced by the code under test.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/GainComputer.h"

#include <cmath>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;

TEST_CASE("Threshold is the level with exactly 1 dB of GR, for every ratio and knee",
          "[gaincomputer]")
{
    for (double ratio = 2.0; ratio <= 10.0; ratio += 0.5)
        for (double knee : {0.0, 1.0, 3.0, 10.0, 26.95, 40.0})
            for (double threshold : {-62.0, -30.0, -2.0})
            {
                INFO("ratio " << ratio << ", knee " << knee << ", threshold " << threshold);
                dsp::GainComputer computer;
                computer.set(threshold, ratio, knee);
                CHECK_THAT(computer.gainReductionDb(threshold), WithinAbs(1.0, 1e-12));
            }
}

TEST_CASE("Ratio law: the slope far above the knee follows the dataset fit", "[gaincomputer]")
{
    // s(m) = 0.577639 + 0.0399964 (m - 2) (fit, DECISIONS 2026-12-23): markings 2 / 6 / 10 ->
    // 0.57764 / 0.73762 / 0.89761, i.e. real ratios 2.37 / 3.81 / 9.77.
    struct Case
    {
        double marking, slope, ratio;
    };

    for (const auto& c : {Case{2.0, 0.577639, 2.3676}, Case{6.0, 0.7376246, 3.8113},
                          Case{10.0, 0.8976102, 9.7666}})
    {
        INFO("marking " << c.marking);
        CHECK_THAT(dsp::ratioSlope(c.marking), WithinAbs(c.slope, 1e-12));
        CHECK_THAT(1.0 / (1.0 - dsp::ratioSlope(c.marking)), WithinAbs(c.ratio, 0.01));

        dsp::GainComputer computer;
        computer.set(-40.0, c.marking);
        const double a = computer.gainReductionDb(10.0);
        const double b = computer.gainReductionDb(20.0);
        CHECK_THAT((b - a) / 10.0, WithinAbs(c.slope, 1e-12));
    }

    // Out-of-range markings clamp to the knob's ends.
    CHECK_THAT(dsp::ratioSlope(0.5), WithinAbs(0.577639, 1e-12));
    CHECK_THAT(dsp::ratioSlope(20.0), WithinAbs(0.8976102, 1e-12));
}

TEST_CASE("Hard knee: GR = 1 + s (x - threshold) above threshold, 0 well below", "[gaincomputer]")
{
    dsp::GainComputer computer;
    computer.set(-20.0, 2.0, 0.0); // s = 0.577639; with no knee the curve starts 1 / s below

    CHECK_THAT(computer.gainReductionDb(-10.0), WithinAbs(1.0 + 0.577639 * 10.0, 1e-12));
    CHECK_THAT(computer.gainReductionDb(-20.0 - 1.0 / 0.577639), WithinAbs(0.0, 1e-12));
    CHECK_THAT(computer.gainReductionDb(-40.0), WithinAbs(0.0, 0.0));
}

TEST_CASE("Soft knee: written-out quadratic, zero below and C1 at both edges", "[gaincomputer]")
{
    // Knee 27 dB, marking 2 (s = 0.577639): 2 / s = 3.4 < 27, so the 1 dB point is inside the
    // knee, sqrt(2 * 27 / 0.577639) - 13.5 = -3.831 dB from the centre.
    const double threshold = -20.0;
    const double s = 0.577639;
    const double w = 27.0;
    const double centre = threshold - (std::sqrt(2.0 * w / s) - w / 2.0);

    dsp::GainComputer computer;
    computer.set(threshold, 2.0, w);
    CHECK_THAT(computer.kneeStartDb(), WithinAbs(centre - w / 2.0, 1e-12));

    for (double x = -60.0; x <= 20.0; x += 0.25)
    {
        const double v = x - centre;
        const double expected = v <= -w / 2.0  ? 0.0
                                : v >= w / 2.0 ? s * v
                                               : s * (v + w / 2.0) * (v + w / 2.0) / (2.0 * w);
        CHECK_THAT(computer.gainReductionDb(x), WithinAbs(expected, 1e-12));
    }

    // C1: the one-sided slopes agree at both knee edges.
    const double h = 1.0e-6;

    for (double edge : {centre - w / 2.0, centre + w / 2.0})
    {
        const auto gr = [&](double x) { return computer.gainReductionDb(x); };
        const double left = (gr(edge) - gr(edge - h)) / h;
        const double right = (gr(edge + h) - gr(edge)) / h;
        CHECK_THAT(left, WithinAbs(right, 1e-5));
    }
}

TEST_CASE("Soft ceiling: identity below, constant above, C1 between", "[gaincomputer]")
{
    CHECK_THAT(dsp::softCeiling(30.0, 40.0, 6.0), WithinAbs(30.0, 0.0));
    CHECK_THAT(dsp::softCeiling(37.0, 40.0, 6.0), WithinAbs(37.0, 0.0));
    CHECK_THAT(dsp::softCeiling(43.0, 40.0, 6.0), WithinAbs(40.0, 1e-12));
    CHECK_THAT(dsp::softCeiling(100.0, 40.0, 6.0), WithinAbs(40.0, 0.0));
    // Middle of the blend: u = 3, v - u^2 / (2 w) = 40 - 9 / 12 = 39.25.
    CHECK_THAT(dsp::softCeiling(40.0, 40.0, 6.0), WithinAbs(39.25, 1e-12));
    CHECK_THAT(dsp::softCeiling(0.0, 40.0, 6.0), WithinAbs(0.0, 0.0));

    double previous = dsp::softCeiling(30.0, 40.0, 6.0);

    for (double v = 30.001; v < 50.0; v += 0.001)
    {
        const double y = dsp::softCeiling(v, 40.0, 6.0);
        CHECK(y >= previous); // monotonic
        CHECK(y - previous <= 0.001 + 1e-12); // slope <= 1
        previous = y;
    }
}

TEST_CASE("Static curve matches the dataset's measured sine GR", "[gaincomputer][dataset]")
{
    // Measured with tools/dataset/static_curve.py (fastest timing, steady sine-like frames, GR
    // against the threshold-0 quiet gain). Levels are dBFS RMS in the dataset's own reference,
    // where 0 dBFS = +13.06 dBu in the joint fit. Each row: threshold dBu, ratio marking, then
    // (input dBFS, GR dB) pairs.
    struct Point
    {
        double level, gr;
    };

    struct Setting
    {
        double thresholdDbu, ratio;
        std::vector<Point> points;
    };

    const std::vector<Setting> data{
        {0.0, 2.0, {{-13.5, 0.34}, {-11.5, 1.04}, {-9.5, 1.90}, {-7.5, 2.85}, {-6.5, 3.30}}},
        {-10.0, 10.0, {{-26.5, 0.36}, {-23.5, 0.81}, {-20.5, 1.78}, {-17.5, 2.39}, {-14.5, 3.65},
                       {-11.5, 6.55}, {-8.5, 8.87}}},
        {-20.0, 6.0, {{-33.5, 0.87}, {-29.5, 1.91}, {-25.5, 3.68}, {-21.5, 5.65}, {-17.5, 7.13},
                      {-13.5, 10.45}, {-9.5, 13.57}}},
        {-30.0, 2.0, {{-35.5, 3.61}, {-31.5, 5.24}, {-27.5, 7.39}, {-23.5, 9.38}, {-19.5, 11.23},
                      {-15.5, 13.19}, {-11.5, 15.84}, {-7.5, 17.92}}},
        {-30.0, 10.0, {{-35.5, 4.60}, {-31.5, 7.09}, {-27.5, 10.19}, {-23.5, 13.31},
                       {-19.5, 16.42}, {-15.5, 18.88}, {-11.5, 24.27}, {-7.5, 27.68}}},
    };

    double sumSquares = 0.0;
    int count = 0;

    for (const auto& setting : data)
    {
        dsp::GainComputer computer;
        computer.set(setting.thresholdDbu - dsp::StaticFit::datasetDbuAtZeroDbfs, setting.ratio);

        for (const auto& p : setting.points)
        {
            INFO("threshold " << setting.thresholdDbu << " dBu, ratio " << setting.ratio
                              << ", input " << p.level << " dBFS");
            const double error = computer.gainReductionDb(p.level) - p.gr;
            CHECK(std::abs(error) <= 2.0);
            sumSquares += error * error;
            ++count;
        }
    }

    // Phase 2 targeted 0.5 dB RMS here, and its steady-sine-only fit met it (0.48). The constants
    // are now the joint fit over all programme, which is better on held-out material (0.818 vs
    // 0.938 dB envelope error) and a little worse on these steady points (0.606 dB RMS):
    // docs/DECISIONS.md 2026-11-21, "Open items", and 2026-12-23.
    CHECK(std::sqrt(sumSquares / count) <= 0.65);
}

TEST_CASE("Output-to-input inverse undoes the curve everywhere", "[gaincomputer]")
{
    // A feedback detector needs the input level behind an output level: x - GR(x) = y.
    for (double ratio : {2.0, 6.0, 10.0})
        for (double knee : {0.0, 3.0, 26.95})
        {
            INFO("ratio " << ratio << ", knee " << knee);
            dsp::GainComputer computer;
            computer.set(-30.0, ratio, knee);

            for (double x = -80.0; x <= 20.0; x += 0.125)
            {
                const double y = x - computer.gainReductionDb(x);
                CHECK_THAT(computer.inputForOutputDb(y), WithinAbs(x, 1e-9));
                CHECK_THAT(computer.gainReductionFromOutputDb(y),
                           WithinAbs(computer.gainReductionDb(x), 1e-9));
            }
        }
}
