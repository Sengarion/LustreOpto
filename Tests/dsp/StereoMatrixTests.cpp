// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Stereo Mode's matrix (Source/dsp/StereoMatrix.h). Expected values follow from the definitions:
// mid = (L + R) / 2, side = (R - L) / 2 (the sign the matrix uses), Mono = the mid with no side,
// and the decoder inverts the encoder exactly, also while a mode change is moving.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "dsp/StereoMatrix.h"

#include <cmath>
#include <numbers>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace dsp = lustreopto::dsp;

namespace
{
constexpr double fs = 48000.0;
constexpr int moveSamples = 2400; // 50 ms at 48 kHz

dsp::StereoMatrix settled(dsp::StereoMode mode, int maxDelay = 64)
{
    dsp::StereoMatrix matrix;
    matrix.setMode(mode);
    matrix.prepare(fs, maxDelay, 512);
    return matrix;
}
} // namespace

TEST_CASE("Stereo matrix: Linked and Dual Mono pass L/R through unchanged", "[stereo]")
{
    for (auto mode : {dsp::StereoMode::Linked, dsp::StereoMode::DualMono})
    {
        auto matrix = settled(mode);
        CHECK(matrix.isIdentity());
        float l = 0.3f, r = -0.7f;
        matrix.encode(l, r);
        CHECK_THAT(l, WithinAbs(0.3f, 0.0)); // exactly
        CHECK_THAT(r, WithinAbs(-0.7f, 0.0));
    }
}

TEST_CASE("Stereo matrix: Mid/Side encodes (L + R) / 2 and (R - L) / 2", "[stereo]")
{
    auto matrix = settled(dsp::StereoMode::MidSide);
    CHECK_FALSE(matrix.isIdentity());
    float a = 1.0f, b = 0.5f;
    matrix.encode(a, b);
    CHECK_THAT(a, WithinAbs(0.75, 1e-7));
    CHECK_THAT(b, WithinAbs(-0.25, 1e-7));

    matrix.decode(a, b, 0);
    CHECK_THAT(a, WithinAbs(1.0, 1e-7));
    CHECK_THAT(b, WithinAbs(0.5, 1e-7));
}

TEST_CASE("Stereo matrix: Mono keeps the mid, drops the side, and decodes it to both", "[stereo]")
{
    auto matrix = settled(dsp::StereoMode::Mono);
    float a = 0.8f, b = 0.2f;
    matrix.encode(a, b);
    CHECK_THAT(a, WithinAbs(0.5, 1e-7));
    CHECK_THAT(b, WithinAbs(0.0, 0.0));

    matrix.decode(a, b, 0);
    CHECK_THAT(a, WithinAbs(0.5, 1e-7));
    CHECK_THAT(b, WithinAbs(0.5, 1e-7));
}

TEST_CASE("Stereo matrix: a mode change moves over 50 ms", "[stereo]")
{
    auto matrix = settled(dsp::StereoMode::Linked);
    matrix.setMode(dsp::StereoMode::MidSide);
    CHECK_FALSE(matrix.isIdentity());
    float a = 0.0f, b = 0.0f;

    for (int n = 1; n <= moveSamples + 1; ++n)
    {
        a = 1.0f;
        b = 0.0f;
        matrix.encode(a, b);

        if (n == moveSamples / 2)
        {
            // Half way: 22.5 degrees, so a = cos / (cos + sin) for L = 1, R = 0.
            const double c = std::cos(std::numbers::pi / 8.0), s = std::sin(std::numbers::pi / 8.0);
            CHECK_THAT(a, WithinAbs(c / (c + s), 1e-3));
        }
    }

    CHECK_THAT(a, WithinAbs(0.5, 1e-7));
    CHECK_THAT(b, WithinAbs(-0.5, 1e-7));

    // Back to Linked: the identity is only reported once nothing encoded with M/S is in reach.
    // (The move takes 2400 steps of 1 / 2400, plus one when the sum rounds just short of 1.)
    matrix.setMode(dsp::StereoMode::Linked);

    for (int n = 0; n < moveSamples + 1; ++n)
        matrix.encode(a, b);

    CHECK_FALSE(matrix.isIdentity());

    for (int n = 0; n < 64 + 512 + 1; ++n)
        matrix.encode(a, b);

    CHECK(matrix.isIdentity());
}

TEST_CASE("Stereo matrix: centred material keeps its level through a move", "[stereo]")
{
    // g (cos + sin) = 1, so L = R = x encodes to a = x at every angle (b = x (cos - sin) / (cos +
    // sin) shrinks to 0 at 45 degrees).
    auto matrix = settled(dsp::StereoMode::DualMono);
    matrix.setMode(dsp::StereoMode::MidSide);

    for (int n = 0; n < moveSamples + 10; ++n)
    {
        float a = 0.6f, b = 0.6f;
        matrix.encode(a, b);
        REQUIRE_THAT(a, WithinAbs(0.6, 1e-6));

        if (n >= moveSamples + 1)
            REQUIRE_THAT(b, WithinAbs(0.0, 1e-6));
    }
}

TEST_CASE("Stereo matrix: decoding after a delay inverts the encode, also mid-move", "[stereo]")
{
    constexpr int delay = 37;
    auto matrix = settled(dsp::StereoMode::Linked, delay);
    std::vector<float> inL, inR, encA, encB;

    for (int n = 0; n < 3 * moveSamples; ++n)
    {
        if (n == 100)
            matrix.setMode(dsp::StereoMode::MidSide);
        if (n == 100 + moveSamples + 500)
            matrix.setMode(dsp::StereoMode::DualMono);

        const auto l = static_cast<float>(std::sin(0.01 * n));
        const auto r = static_cast<float>(0.5 * std::cos(0.023 * n));
        float a = l, b = r;
        matrix.encode(a, b);
        inL.push_back(l);
        inR.push_back(r);
        encA.push_back(a);
        encB.push_back(b);

        // A process with `delay` samples of latency: decode what was encoded `delay` ago.
        if (n >= delay)
        {
            float x = encA[static_cast<std::size_t>(n - delay)];
            float y = encB[static_cast<std::size_t>(n - delay)];
            matrix.decode(x, y, delay);
            REQUIRE_THAT(x, WithinAbs(inL[static_cast<std::size_t>(n - delay)], 1e-6));
            REQUIRE_THAT(y, WithinAbs(inR[static_cast<std::size_t>(n - delay)], 1e-6));
        }
    }
}
