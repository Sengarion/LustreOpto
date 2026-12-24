// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// The oversampling filters' coefficients, from JUCE's design routine with the settings
// juce::dsp::Oversampling uses for filterHalfBandFIREquiripple at maximum quality (which the plugin
// ran until DECISIONS 2026-12-23, performance).

#include "dsp/HalfBandOversampler.h"

#include <juce_dsp/juce_dsp.h>

namespace lustreopto
{
/** The taps of `stages` cascaded 2x stages. The first, next to the audio band, is the steepest. */
inline std::vector<dsp::HalfBandTaps> makeOversamplingTaps(int stages)
{
    const auto design = [](float transition, float stopbandDb)
    {
        const auto filter =
            juce::dsp::FilterDesign<float>::designFIRLowpassHalfBandEquirippleMethod(transition,
                                                                                     stopbandDb);
        const float* taps = filter->getRawCoefficients();
        return std::vector<float>(taps, taps + filter->getFilterOrder() + 1);
    };

    std::vector<dsp::HalfBandTaps> all;

    for (int n = 0; n < stages; ++n)
    {
        const float width = n == 0 ? 0.5f : 1.0f;
        const float relax = 10.0f * static_cast<float>(n);
        all.push_back({design(0.10f * width, -90.0f + relax), design(0.12f * width, -75.0f + relax)});
    }

    return all;
}
} // namespace lustreopto
