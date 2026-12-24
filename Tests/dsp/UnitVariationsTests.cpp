// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The 25 units (Source/dsp/UnitVariations.h): the table keeps its promises (the average is the fitted
// model, no two alike), Tolerance 0 is the fitted model exactly, and each characteristic does what
// it says. Expected values come from the table's definition and from closed forms.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/AudioPath.h"
#include "dsp/ControlPath.h"
#include "dsp/UnitVariations.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dsp = lustreopto::dsp;
using Variations = dsp::UnitVariations;

namespace
{
constexpr double fs = 48000.0;

dsp::ControlPath makeControl(double releaseSeconds, bool linked)
{
    dsp::ControlPath path;
    path.prepare(fs);
    dsp::ControlSettings s;
    s.thresholdDbfs = -40.0;
    s.ratio = 10.0;
    s.attackSeconds = 0.01;
    s.releaseSeconds = releaseSeconds;
    s.linked = linked;
    path.setSettings(s);
    path.reset();
    return path;
}

double toDb(double gain)
{
    return 20.0 * std::log10(gain);
}
} // namespace

TEST_CASE("25 units: every characteristic averages to the fitted model, no two are alike", "[units]")
{
    STATIC_REQUIRE(Variations::count == 25);

    for (std::size_t c = 0; c < Variations::range.size(); ++c)
    {
        // Each level -12...12 exactly once.
        std::array<int, Variations::count> column{};
        for (std::size_t u = 0; u < column.size(); ++u)
            column[u] = Variations::levels[u][c];
        std::sort(column.begin(), column.end());
        for (int i = 0; i < Variations::count; ++i)
            CHECK(column[static_cast<std::size_t>(i)] == i - Variations::maxLevel);
    }

    // Two units differ by a good part of the range: in level units, each pair is at least as far
    // apart as one characteristic moved from end to middle (12), and so is each from the model.
    for (std::size_t a = 0; a < Variations::levels.size(); ++a)
    {
        const auto distance = [&](const std::array<int, 7>& other)
        {
            double sum = 0.0;
            for (std::size_t c = 0; c < other.size(); ++c)
                sum += std::pow(Variations::levels[a][c] - other[c], 2.0);
            return std::sqrt(sum);
        };
        CHECK(distance({}) >= 12.0);
        for (std::size_t b = 0; b < a; ++b)
            CHECK(distance(Variations::levels[b]) >= 12.0);
    }
}

TEST_CASE("Tolerance 0 is the fitted model, bit for bit, whichever unit", "[units]")
{
    for (int unit = 0; unit < Variations::count; ++unit)
    {
        const auto character = dsp::unitCharacter(unit, 0.0);
        dsp::AudioPath plain, path;
        plain.prepare(fs);
        path.prepare(fs);
        path.setUnit(character);
        auto plainControl = makeControl(0.5, true), control = makeControl(0.5, true);
        control.setCellStrength(0, character.cellStrength);
        control.setTimeScales(0, character.attackTime, character.releaseTime);
        bool same = true;

        for (int n = 0; n < 4800; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * std::numbers::pi * 100.0 * n / fs);
            double g[2]{}, h[2]{};
            const double a = plain.inputStage(x), b = path.inputStage(x);
            plainControl.process(&a, 1, g, 2);
            control.process(&b, 1, h, 2);
            same = same && !(g[0] < h[0] || g[0] > h[0]);
            const double y = plain.outputStages(g[0], 1.0), z = path.outputStages(h[0], 1.0);
            same = same && !(y < z || y > z);
        }

        CHECK(same);
    }
}

TEST_CASE("Units: a linked pair settles apart by its cells' strength", "[units]")
{
    // g = 1 / (1 + strength u), with 1 + u = the fitted cell's attenuation.
    auto fitted = makeControl(1.0, true), pair = makeControl(1.0, true);
    pair.setCellStrength(0, 1.03);
    pair.setCellStrength(1, 0.97);
    double g[2]{}, f[2]{};
    const double x = 0.3; // held level: no ripple

    for (int n = 0; n < static_cast<int>(3.0 * fs); ++n)
    {
        pair.process(&x, 1, g, 2);
        fitted.process(&x, 1, f, 2);
    }

    const double u = 1.0 / f[0] - 1.0;
    REQUIRE(u > 3.0); // over 12 dB of GR
    CHECK_THAT(g[0], WithinRel(1.0 / (1.0 + 1.03 * u), 1.0e-9));
    CHECK_THAT(g[1], WithinRel(1.0 / (1.0 + 0.97 * u), 1.0e-9));
    CHECK_THAT(pair.getGainReductionDb(0), WithinAbs(-toDb(g[0]), 1.0e-9)); // the meter agrees
    // Never more than the ratio of the strengths, 0.52 dB.
    CHECK(toDb(g[1] / g[0]) < 20.0 * std::log10(1.03 / 0.97));
}

TEST_CASE("Units: attack and release times scale in every timing mode", "[units][timing]")
{
    // Timing every coefficient by k is the same as running the network k times slower: the scaled
    // one at sample k n equals the plain one at sample n, up to the sampling of the step.
    constexpr double k = 1.25;

    for (auto mode : {dsp::TimingMode::Manual, dsp::TimingMode::Fixed, dsp::TimingMode::FixedOpto})
    {
        CAPTURE(static_cast<int>(mode));
        dsp::TimingNetwork plain, scaled;
        for (auto* t : {&plain, &scaled})
        {
            t->prepare(fs);
            t->setFixedTimes(1.0e-3, 20.0e-3);
            t->setManualTimes(5.0e-3, 50.0e-3);
            t->setMode(mode);
            t->reset();
        }
        scaled.setTimeScales(k, k);
        double a = 0.0, b = 0.0;
        for (const double target : {10.0, 0.0})
        {
            for (int n = 0; n < 1200; ++n) // 25 ms
                a = plain.process(target);
            for (int n = 0; n < 1500; ++n) // k x 25 ms
                b = scaled.process(target);
            REQUIRE(a > 0.05);
            CHECK_THAT(b, WithinRel(a, 2.0e-3));
        }
    }
}

TEST_CASE("Units: attack and release are independent", "[units][timing]")
{
    dsp::TimingNetwork plain, slowRelease;
    for (auto* t : {&plain, &slowRelease})
    {
        t->prepare(fs);
        t->setManualTimes(5.0e-3, 50.0e-3);
    }
    slowRelease.setTimeScales(1.0, 1.15);
    double a = 0.0, b = 0.0;
    for (int n = 0; n < 480; ++n)
    {
        a = plain.process(10.0);
        b = slowRelease.process(10.0);
    }
    CHECK_THAT(b, WithinAbs(a, 1.0e-12));
    for (int n = 0; n < 480; ++n)
    {
        a = plain.process(0.0);
        b = slowRelease.process(0.0);
    }
    CHECK(b > a + 0.01);
}

TEST_CASE("Units: no unit changes the level of a small signal", "[units][audiopath]")
{
    // 1 kHz at -60 dBFS: the saturating stages are linear there, so all units pass it alike.
    for (int unit = 0; unit < Variations::count; ++unit)
    {
        dsp::AudioPath plain, path;
        plain.prepare(fs);
        path.prepare(fs);
        path.setUnit(dsp::unitCharacter(unit, 1.0));
        double a = 0.0, b = 0.0;
        for (int n = 0; n < 9600; ++n)
        {
            const double x = 1.0e-3 * std::sin(2.0 * std::numbers::pi * 1000.0 * n / fs);
            plain.inputStage(x);
            path.inputStage(x);
            const double y = plain.outputStages(1.0, 1.0), z = path.outputStages(1.0, 1.0);
            if (n >= 4800)
            {
                a += y * y;
                b += z * z;
            }
        }
        CHECK_THAT(10.0 * std::log10(b / a), WithinAbs(0.0, 1.0e-3));
    }
}

TEST_CASE("Relinking gives the follower the leader's history, not its unit", "[units][stereo]")
{
    // Dual Mono with only channel `leader` compressing, then Linked. After the 50 ms blend both run on the
    // leader's history, but each through its own cell and times; nothing steps on the way.
    for (int leader : {0, 1})
    {
        CAPTURE(leader);
        auto path = makeControl(10.0, false);
        const double strength[2]{1.03, 0.97};
        path.setCellStrength(0, strength[0]);
        path.setCellStrength(1, strength[1]);
        path.setTimeScales(0, 1.15, 1.15);
        path.setTimeScales(1, 0.85, 0.85);
        double x[2]{}, g[2]{};
        x[leader] = 0.5;
        for (int n = 0; n < static_cast<int>(fs); ++n)
            path.process(x, 2, g, 2);
        REQUIRE(g[leader] < 0.2);

        auto s = path.getSettings();
        s.linked = true;
        path.setSettings(s);
        double largest = 0.0;
        while (path.isRelinking())
        {
            const double before = g[1 - leader];
            path.process(x, 2, g, 2);
            largest = std::max(largest, std::abs(g[1 - leader] - before));
        }
        CHECK(largest < 0.002);

        // The held level keeps both at the target: apart by strength alone.
        const double u = (1.0 / g[leader] - 1.0) / strength[leader];
        CHECK_THAT(g[1 - leader], WithinRel(1.0 / (1.0 + strength[1 - leader] * u), 1.0e-6));

        // In silence each releases at its own speed: the 15 % slower unit holds more.
        x[leader] = 0.0;
        for (int n = 0; n < static_cast<int>(fs); ++n)
            path.process(x, 2, g, 2);
        CHECK(path.getGainReductionDb(0) > path.getGainReductionDb(1) + 0.5);
    }
}
