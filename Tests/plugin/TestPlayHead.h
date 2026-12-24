// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// A host transport for the tests: playing or stopped, nothing else.

#include <juce_audio_processors/juce_audio_processors.h>

namespace lustreopto::test
{
struct TestPlayHead final : juce::AudioPlayHead
{
    bool playing = false;

    juce::Optional<PositionInfo> getPosition() const override
    {
        PositionInfo info;
        info.setIsPlaying(playing);
        return info;
    }
};
} // namespace lustreopto::test
