// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// Stereo Mode (DECISIONS 2026-11-24): Linked / Dual Mono / Mid/Side / Mono. The two channels of the
// plugin are encoded before anything else runs and decoded at the end, so the two compressor
// channels see L/R, M/S or a mono sum. No JUCE in Source/dsp/.
//
// The encoder is a rotation by theta (0 = L/R, 45 degrees = M/S) scaled by g = 1 / (cos + sin):
//     a = g ( cos L + sin R)        at 45 degrees: a = (L + R) / 2   (mid)
//     b = g (-sin L + cos R)                       b = (R - L) / 2   (side, sign flipped)
// and the decoder its exact inverse at every theta:
//     L = (cos a - sin b) / g,   R = (sin a + cos b) / g.
// Since g (cos + sin) = 1, a centred signal (L = R = x) gives a = x at every theta, so switching
// to or from M/S never changes the level the compressor sees for centred material. Mono is M/S
// with the side multiplied by sideGain = 0 on the way in, so both outputs carry the processed mid.
// A mode change moves theta and sideGain linearly over switchSeconds (click-free). The decoder
// uses the matrix the samples were encoded with, read back from a history `delay` samples deep
// (the processing latency), so the round trip is exact during the move too.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace lustreopto::dsp
{
/** Same order as params::StereoMode. */
enum class StereoMode
{
    Linked = 0,
    DualMono,
    MidSide,
    Mono
};

/** The two compressor channels share one GR only in Linked. */
constexpr bool isLinked(StereoMode mode) noexcept
{
    return mode == StereoMode::Linked;
}

class StereoMatrix
{
public:
    static constexpr double switchSeconds = 0.05;

    /** Not real-time: allocates the history for decoding up to maxDelay samples after the encode
        that is furthest back in a chunk of maxChunk samples. */
    void prepare(double sampleRate, int maxDelay, int maxChunk)
    {
        step = 1.0 / std::max(1.0, switchSeconds * sampleRate);
        history.assign(static_cast<std::size_t>(std::max(0, maxDelay) + std::max(1, maxChunk) + 1),
                       State{});
        reset();
    }

    /** Jumps to the current mode (no move) and fills the history with it. */
    void reset() noexcept
    {
        rotation = targetRotation();
        side = targetSide();
        const State state = stateFor(rotation, side);
        std::fill(history.begin(), history.end(), state);
        writeIndex = 0;
        steadyCount = history.size();
    }

    void setMode(StereoMode newMode) noexcept { mode = newMode; }
    StereoMode getMode() const noexcept { return mode; }

    /** True while the mode is Linked or Dual Mono and every sample in the history was encoded with
        the identity: encode() and decode() may then be skipped (decode would be exact anyway,
        since every slot a decode can reach holds the identity). */
    bool isIdentity() const noexcept
    {
        return !rotates(mode) && !mutesSide(mode) && rotation <= 0.0 && side >= 1.0 &&
               steadyCount >= history.size();
    }

    /** One sample pair, in place: advances the move and records the matrix used. */
    void encode(float& left, float& right) noexcept
    {
        advance();
        const State& s = history[writeIndex];
        const double l = left, r = right;
        left = static_cast<float>(s.g * (s.c * l + s.s * r));
        right = static_cast<float>(s.side * s.g * (s.c * r - s.s * l));
    }

    /** Encodes an external key pair with the same matrix as the main pair just encoded, without
        the Mono side gain (the key is only listened to). Call after encode(). */
    void encodeKey(float& left, float& right) const noexcept
    {
        const State& s = history[writeIndex];
        const double l = left, r = right;
        left = static_cast<float>(s.g * (s.c * l + s.s * r));
        right = static_cast<float>(s.g * (s.c * r - s.s * l));
    }

    /** Decodes a pair with the matrix of the encode `samplesBack` calls ago (0 = the latest).
        samplesBack must be below the history size given to prepare(). */
    void decode(float& a, float& b, int samplesBack) const noexcept
    {
        const auto size = history.size();
        const auto back = static_cast<std::size_t>(std::clamp(samplesBack, 0,
                                                              static_cast<int>(size) - 1));
        const State& s = history[(writeIndex + size - back) % size];
        const double x = a / s.g, y = b / s.g;
        a = static_cast<float>(s.c * x - s.s * y);
        b = static_cast<float>(s.s * x + s.c * y);
    }

private:
    struct State
    {
        double c = 1.0, s = 0.0, g = 1.0, side = 1.0;
    };

    static constexpr bool rotates(StereoMode m) noexcept
    {
        return m == StereoMode::MidSide || m == StereoMode::Mono;
    }

    static constexpr bool mutesSide(StereoMode m) noexcept { return m == StereoMode::Mono; }

    double targetRotation() const noexcept { return rotates(mode) ? 1.0 : 0.0; }
    double targetSide() const noexcept { return mutesSide(mode) ? 0.0 : 1.0; }

    static bool differs(double a, double b) noexcept { return a < b || a > b; }

    static State stateFor(double rotationAmount, double sideGain) noexcept
    {
        const double theta = rotationAmount * std::numbers::pi / 4.0;
        State s;
        s.c = std::cos(theta);
        s.s = std::sin(theta);
        s.g = 1.0 / (s.c + s.s);
        s.side = sideGain;
        return s;
    }

    static double towards(double value, double target, double amount) noexcept
    {
        return value < target ? std::min(target, value + amount) : std::max(target, value - amount);
    }

    void advance() noexcept
    {
        const double rTarget = targetRotation(), sTarget = targetSide();
        const bool moving = differs(rotation, rTarget) || differs(side, sTarget);
        writeIndex = (writeIndex + 1) % history.size();

        if (moving)
        {
            rotation = towards(rotation, rTarget, step);
            side = towards(side, sTarget, step);
            history[writeIndex] = stateFor(rotation, side);
            steadyCount = 0;
        }
        else
        {
            // The previous slot holds the settled state; copy it rather than recompute.
            history[writeIndex] = history[(writeIndex + history.size() - 1) % history.size()];
            steadyCount = std::min(steadyCount + 1, history.size());
        }
    }

    StereoMode mode = StereoMode::Linked;
    double step = 1.0;
    double rotation = 0.0; ///< 0 = L/R, 1 = M/S (45 degrees)
    double side = 1.0;     ///< the side's input gain: 0 in Mono
    std::vector<State> history{State{}};
    std::size_t writeIndex = 0;
    std::size_t steadyCount = 1;
};
} // namespace lustreopto::dsp
