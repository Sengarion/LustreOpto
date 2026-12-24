// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The plugin's oversampler is juce::dsp::Oversampling's filter, computed faster (Source/Oversampling.h).

#include "Oversampling.h"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("Oversampling: the same samples and latency as JUCE's equiripple half-band cascade",
          "[oversampling]")
{
    using Juce = juce::dsp::Oversampling<float>;

    for (int stages = 0; stages < 4; ++stages)
    {
        Juce reference(2, static_cast<std::size_t>(stages), Juce::filterHalfBandFIREquiripple, true, true);
        reference.initProcessing(256);
        lustreopto::dsp::HalfBandOversampler oversampler;
        oversampler.prepare(lustreopto::makeOversamplingTaps(stages), 256);
        CHECK(oversampler.getLatency() == juce::roundToInt(reference.getLatencyInSamples()));

        juce::Random random(4);
        float worst = 0.0f;

        for (int run = 0; run < 30; ++run)
        {
            const int n = 1 + random.nextInt(256);
            juce::AudioBuffer<float> buffer(2, n);

            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < n; ++i)
                    buffer.setSample(ch, i, 2.0f * random.nextFloat() - 1.0f);

            for (int ch = 0; ch < 2; ++ch)
                oversampler.up(ch, buffer.getReadPointer(ch), n);

            juce::dsp::AudioBlock<float> block(buffer);
            const auto up = reference.processSamplesUp(block);

            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < n << stages; ++i)
                    worst = std::max(worst, std::abs(up.getSample(ch, i) - oversampler.samples(ch)[i]));

            reference.processSamplesDown(block);
            std::vector<float> down(static_cast<std::size_t>(n));

            for (int ch = 0; ch < 2; ++ch)
            {
                oversampler.down(ch, down.data(), n);

                for (int i = 0; i < n; ++i)
                    worst = std::max(worst, std::abs(buffer.getSample(ch, i) - down[static_cast<std::size_t>(i)]));
            }
        }

        INFO(stages << " stages");
        CHECK(worst < 2.0e-6f); // -114 dBFS: rounding, for full-scale noise
    }
}
