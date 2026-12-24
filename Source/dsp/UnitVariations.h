// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// 25 variations of the unit (DECISIONS 2026-12-23): a stereo CL 1B is two mono boxes, and no two opto
// cells or tubes are equal. Every plugin instance owns two of these 25, one per channel, scaled by
// the Tolerance setting. No JUCE in Source/dsp/.
//
// These are design values, not a fit: the dataset has one unit, so it can't show how two differ.
// The table is fixed, so a given pair of units renders the same every time. Each column holds the
// levels -12...12 once each, so the average of the 25 is the fitted model; the order was searched
// for units far apart and columns uncorrelated. The table is part of the session format (the state
// stores unit numbers): never reorder or change it after the first real session.

#include <array>
#include <cstddef>

namespace lustreopto::dsp
{
/** One unit's scale factors on the fitted model; all 1 is the fitted model itself. */
struct UnitCharacter
{
    double cellStrength = 1.0;      ///< the opto cell's conductance for the same light
    double attackTime = 1.0;        ///< attack times, the cell's on time included
    double releaseTime = 1.0;       ///< release times, the cell's off time included
    double tubeDrive = 1.0;         ///< the ECC83's grid drive (its H2 goes with it)
    double coreVolts = 1.0;         ///< both transformers' cores (lower saturates sooner)
    double pushPullVolts = 1.0;     ///< the push-pull stage's saturation voltage
    double pushPullImbalance = 1.0; ///< and its imbalance (H2)
};

struct UnitVariations
{
    static constexpr int count = 25;
    static constexpr int maxLevel = 12;

    /** The most a unit differs from the fitted model, as a fraction, in UnitCharacter's order. Two
        units picked at random are 0.72 x this x 2 apart on average. At high GR the cell's strength
        is the gain ratio itself: at most 20 log10(1.03 / 0.97) = 0.52 dB between two units. The
        audio-path entries leave the small-signal gain alone, so channels stay balanced while
        nothing compresses. */
    static constexpr std::array<double, 7> range{0.03, 0.15, 0.15, 0.15, 0.15, 0.15, 0.45};

    static constexpr std::array<std::array<int, 7>, count> levels{{
        {5, -12, -4, 7, 9, -9, 4},
        {7, -10, -3, -8, -12, 1, -1},
        {-10, -2, 1, 3, -2, -10, 11},
        {-4, 8, -9, -1, -6, 7, 10},
        {10, 6, 6, 10, 7, -8, -4},
        {9, 2, -12, 4, 11, 11, 5},
        {8, -11, 11, 2, -7, -1, -10},
        {-8, 11, -11, 0, -3, -3, -9},
        {3, 3, 0, 12, -10, -6, -2},
        {-1, -1, -5, 1, 1, 9, -12},
        {12, 12, -1, -2, -1, 4, -7},
        {-7, -9, -6, -7, 2, 2, 6},
        {2, -4, -10, -9, 10, -4, -11},
        {0, -5, 12, -11, 0, 6, -5},
        {-12, -8, 3, 5, -8, 10, -3},
        {-9, 5, 4, -6, 5, 12, 3},
        {6, -7, -7, 9, -5, 5, 8},
        {-3, -6, 9, -3, 12, -2, 9},
        {-11, -3, -2, 6, 6, -7, -8},
        {-2, 0, -8, -4, -11, -12, 0},
        {4, 7, 7, 8, -4, 3, 12},
        {-6, 4, 10, 11, 4, 8, -6},
        {11, 1, 2, -12, 3, 0, 7},
        {1, 9, 8, -10, -9, -5, 2},
        {-5, 10, 5, -5, 8, -11, 1},
    }};
};

/** Unit `index` (0...24) at Tolerance `amount` (0...1). At 0 every factor is exactly 1. */
constexpr UnitCharacter unitCharacter(int index, double amount) noexcept
{
    using V = UnitVariations;
    const auto& level = V::levels[static_cast<std::size_t>(index)];
    const auto scale = [&](std::size_t i)
    { return 1.0 + amount * V::range[i] * level[i] / static_cast<double>(V::maxLevel); };
    return {scale(0), scale(1), scale(2), scale(3), scale(4), scale(5), scale(6)};
}

/** The two units of a plugin instance: `first` on the left (or mid, or mono) channel, `second` on
    the right (or side). Always two different units. */
struct UnitPair
{
    int first = 0;
    int second = 1;

    constexpr bool isValid() const noexcept
    {
        return first >= 0 && first < UnitVariations::count && second >= 0 &&
               second < UnitVariations::count && first != second;
    }

    constexpr int operator[](std::size_t channel) const noexcept
    {
        return channel == 0 ? first : second;
    }

    friend constexpr bool operator==(const UnitPair&, const UnitPair&) = default;
};
} // namespace lustreopto::dsp
