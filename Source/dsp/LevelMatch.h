// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// Level Match (DECISIONS 2026-11-24): holds the output at the input's loudness, so a comparison
// with bypass isn't won by level alone. No JUCE in Source/dsp/.

#include "DSPCommon.h"

#include <algorithm>
#include <cmath>

namespace lustreopto::dsp
{
struct LevelMatchConstants
{
    /** Time constant of both power trackers: slow, like a loudness reading, so the gain doesn't
        follow the compression's own movement. */
    static constexpr double seconds = 1.5;

    /** Below this input power (-70 dBFS) the gain holds: silence says nothing about loudness. */
    static constexpr double floorPower = 1.0e-7;

    /** The gain stays within +-24 dB. */
    static constexpr double maxGainDb = 24.0;
};

/** Mean-square power of the input and of the output before matching, each through a one-pole
    smoother; the gain is sqrt(input / output), held while the input is below the floor and
    clamped to +-maxGainDb. Unweighted: a plain power match. */
class LevelMatcher
{
public:
    void prepare(double sampleRate) noexcept
    {
        coefficient = 1.0 - std::exp(-1.0 / (LevelMatchConstants::seconds * sampleRate));
        limit = std::pow(10.0, LevelMatchConstants::maxGainDb / 20.0);
        startupSamples = std::max(1, static_cast<int>(std::lround(0.010 * sampleRate)));
        reset();
    }

    void reset() noexcept
    {
        inputPower = outputPower = 0.0;
        validSamples = 0;
    }

    /** One sample: the input's and the unmatched output's power (mean square over channels).
        Returns the gain for this sample. */
    double process(double inPower, double outPower) noexcept
    {
        follow(inPower, outPower);
        return getGain();
    }

    /** process() without working out the gain, for while nobody uses it. */
    void follow(double inPower, double outPower) noexcept
    {
        inputPower += coefficient * (inPower - inputPower);
        outputPower += coefficient * (outPower - outputPower);

        if (inputPower > LevelMatchConstants::floorPower && outputPower > 0.0)
        {
            validInput = inputPower;
            validOutput = outputPower;
            validSamples = std::min(validSamples + 1, 3 * startupSamples);
        }
    }

    /** The gain for the last sample. */
    double getGain() const noexcept
    {
        // Start counting only with signal present. Allow 10 ms for the filters to settle, then fade
        // the correction in over 20 ms, including after reset.
        if (validSamples <= startupSamples)
            return 1.0;

        const double target = std::clamp(std::sqrt(validInput / validOutput), 1.0 / limit, limit);
        const double amount = (validSamples - startupSamples) / (2.0 * startupSamples);
        return validSamples < 3 * startupSamples ? 1.0 + amount * (target - 1.0) : target;
    }

    void flushDenormals() noexcept
    {
        flushDenormal(inputPower);
        flushDenormal(outputPower);
    }

private:
    int startupSamples = 1, validSamples = 0;
    double coefficient = 0.0;
    double limit = 1.0;
    double inputPower = 0.0;
    double outputPower = 0.0;
    double validInput = 1.0, validOutput = 1.0; ///< the powers when the input was last above the floor
};
} // namespace lustreopto::dsp
