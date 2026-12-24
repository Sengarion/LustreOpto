// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "dsp/UnitVariations.h"

#include <juce_core/juce_core.h>

#include <array>

/** Deals the 25 units (dsp/UnitVariations.h) to the plugin instances in this process. A new instance
    draws two at random from those the fewest open instances hold, so instances only start sharing
    units once all are taken (from the 13th). Not for the audio thread: it locks. */
class UnitPool
{
public:
    using UnitPair = lustreopto::dsp::UnitPair;

    static UnitPool& get()
    {
        static UnitPool pool;
        return pool;
    }

    /** Two different units at random, now held by the caller. */
    UnitPair draw()
    {
        const juce::ScopedLock guard(lock);
        UnitPair pair;
        pair.first = drawOne(-1);
        pair.second = drawOne(pair.first);
        return pair;
    }

    /** Takes a given pair (a loaded session's), whoever else holds it: recall comes first. */
    void hold(UnitPair pair)
    {
        const juce::ScopedLock guard(lock);
        ++holders[static_cast<std::size_t>(pair.first)];
        ++holders[static_cast<std::size_t>(pair.second)];
    }

    void release(UnitPair pair)
    {
        const juce::ScopedLock guard(lock);
        --holders[static_cast<std::size_t>(pair.first)];
        --holders[static_cast<std::size_t>(pair.second)];
    }

private:
    UnitPool() { random.setSeedRandomly(); }

    int drawOne(int excluded)
    {
        std::array<int, lustreopto::dsp::UnitVariations::count> candidates{};
        int found = 0, fewest = 0;

        for (int unit = 0; unit < static_cast<int>(holders.size()); ++unit)
        {
            const int held = holders[static_cast<std::size_t>(unit)];

            if (unit == excluded || (found > 0 && held > fewest))
                continue;

            if (found == 0 || held < fewest)
            {
                fewest = held;
                found = 0;
            }

            candidates[static_cast<std::size_t>(found++)] = unit;
        }

        const int unit = candidates[static_cast<std::size_t>(random.nextInt(found))];
        ++holders[static_cast<std::size_t>(unit)];
        return unit;
    }

    juce::CriticalSection lock;
    juce::Random random;
    std::array<int, lustreopto::dsp::UnitVariations::count> holders{};
};
