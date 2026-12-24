// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// State save/restore (Source/PluginProcessor.h): APVTS XML round trip, foreign data ignored,
// missing parameters return to their defaults.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "PluginProcessor.h"

#include <string>

using Catch::Matchers::WithinAbs;

namespace
{
void setValue(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

float value(LustreOptoAudioProcessor& processor, const char* id)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    return p->convertFrom0to1(p->getValue());
}

struct Setting
{
    const char* id;
    float value;
};

// One non-default value per parameter (choices by index).
constexpr Setting saved[] = {{"inputDrive", 9.0f}, {"threshold", -25.0f}, {"ratio", 8.0f},
                             {"attack", 75.0f},    {"release", 2.5f},     {"timing", 2.0f},
                             {"gain", 12.0f},      {"mix", 40.0f},        {"scHpf", 3.0f},
                             {"scSource", 1.0f},   {"stereoMode", 2.0f},        {"heat", 30.0f},
                             {"oversampling", 3.0f}, {"meter", 2.0f},     {"outputTrim", -6.0f},
                             {"levelMatch", 1.0f}, {"tolerance", 60.0f}};

/** Tolerance in parameter units: the APVTS stores the normalised value as float. */
float tolerance(const char* id)
{
    return std::string(id) == "release" || std::string(id) == "ratio" ? 1e-4f : 1e-3f;
}
} // namespace

TEST_CASE("State round-trips every parameter", "[state]")
{
    LustreOptoAudioProcessor source;
    for (const auto& s : saved)
        setValue(source, s.id, s.value);

    juce::MemoryBlock block;
    source.getStateInformation(block);

    LustreOptoAudioProcessor target;
    target.setStateInformation(block.getData(), static_cast<int>(block.getSize()));

    for (const auto& s : saved)
    {
        INFO(s.id);
        CHECK_THAT(value(target, s.id), WithinAbs(s.value, tolerance(s.id)));
    }
}

TEST_CASE("State with a foreign root tag is ignored", "[state]")
{
    LustreOptoAudioProcessor processor;
    setValue(processor, "threshold", -30.0f);

    juce::XmlElement foreign("SomethingElse");
    foreign.setAttribute("threshold", 5.0);
    juce::MemoryBlock block;
    juce::AudioProcessor::copyXmlToBinary(foreign, block);
    processor.setStateInformation(block.getData(), static_cast<int>(block.getSize()));

    CHECK_THAT(value(processor, "threshold"), WithinAbs(-30.0f, 1e-3f));
}

TEST_CASE("Parameters missing from the state return to their defaults", "[state]")
{
    LustreOptoAudioProcessor processor;
    setValue(processor, "ratio", 9.0f);
    setValue(processor, "mix", 20.0f);

    // A state holding only the root tag: every parameter falls back to its default.
    juce::XmlElement empty(LustreOptoAudioProcessor::stateType);
    juce::MemoryBlock block;
    juce::AudioProcessor::copyXmlToBinary(empty, block);
    processor.setStateInformation(block.getData(), static_cast<int>(block.getSize()));

    CHECK_THAT(value(processor, "ratio"), WithinAbs(4.0f, 1e-4f));
    CHECK_THAT(value(processor, "mix"), WithinAbs(100.0f, 1e-3f));
}

TEST_CASE("Checked state restore rejects invalid chunks without changing the current preset", "[state]")
{
    LustreOptoAudioProcessor processor;
    setValue(processor, "threshold", -30.0f);

    juce::MemoryBlock savedState;
    processor.getStateInformation(savedState);
    const int size = static_cast<int>(savedState.getSize());
    REQUIRE(size > 10);
    setValue(processor, "threshold", -20.0f);

    juce::MemoryBlock foreign;
    juce::AudioProcessor::copyXmlToBinary(juce::XmlElement("OtherPlugin"), foreign);
    juce::MemoryBlock noise(1024 * 1024);
    juce::Random random(1234);
    random.fillBitsRandomly(noise.getData(), noise.getSize());

    const auto reject = [&](const void* data, int bytes)
    {
        CHECK_FALSE(processor.restoreState(data, bytes));
        CHECK_THAT(value(processor, "threshold"), WithinAbs(-20.0f, 1e-3f));
    };
    reject(nullptr, size);
    reject(savedState.getData(), 0);
    reject(savedState.getData(), 8);
    reject(savedState.getData(), size - 2);
    reject(foreign.getData(), static_cast<int>(foreign.getSize()));
    reject(noise.getData(), static_cast<int>(noise.getSize()));

    // A complete XML document with a declared length beyond the end of the stream.
    auto truncated = savedState;
    auto* bytes = static_cast<char*>(truncated.getData());
    bytes[7] = 1;
    reject(bytes, size);

    REQUIRE(processor.restoreState(savedState.getData(), size));
    CHECK_THAT(value(processor, "threshold"), WithinAbs(-30.0f, 1e-3f));
}
