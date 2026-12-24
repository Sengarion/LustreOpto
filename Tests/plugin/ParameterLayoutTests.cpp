// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Parameter set (docs/RESEARCH_AND_PLAN.md §6): IDs, names, ranges, defaults and choices, typed in
// from the plan's table rather than read back from Parameters.h.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "PluginProcessor.h"

#include <set>
#include <string>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace
{
struct FloatSpec
{
    const char* id;
    float min, max, defaultValue;
};

struct ChoiceSpec
{
    const char* id;
    juce::StringArray choices;
    int defaultIndex;
    bool automatable;
};
} // namespace

TEST_CASE("Every parameter in the plan exists, and nothing else", "[parameters]")
{
    LustreOptoAudioProcessor processor;

    const std::set<std::string> expected{"inputDrive", "threshold", "ratio",   "attack",
                                         "release",    "timing",    "gain",    "mix",
                                         "scHpf",      "scSource",  "stereoMode", "tolerance", "heat",
                                         "oversampling", "meter",   "outputTrim",
                                         "levelMatch"};
    std::set<std::string> actual;

    for (auto* p : processor.getParameters())
        if (auto* ranged = dynamic_cast<juce::RangedAudioParameter*>(p))
            actual.insert(ranged->getParameterID().toStdString());

    CHECK(actual == expected);
}

TEST_CASE("Float parameters have the planned ranges and defaults", "[parameters]")
{
    LustreOptoAudioProcessor processor;
    auto& apvts = processor.getValueTreeState();

    const FloatSpec specs[] = {
        {"inputDrive", -12.0f, 24.0f, 0.0f}, {"threshold", -40.0f, 20.0f, 10.0f},
        {"ratio", 2.0f, 10.0f, 4.0f},        {"attack", 0.5f, 300.0f, 10.0f},
        {"release", 0.05f, 10.0f, 0.5f},     {"gain", 0.0f, 30.0f, 0.0f},
        {"mix", 0.0f, 100.0f, 100.0f},       {"heat", 0.0f, 100.0f, 0.0f},
        {"outputTrim", -24.0f, 24.0f, 0.0f}, {"tolerance", 0.0f, 100.0f, 100.0f},
    };

    for (const auto& spec : specs)
    {
        INFO(spec.id);
        auto* p = dynamic_cast<juce::AudioParameterFloat*>(apvts.getParameter(spec.id));
        REQUIRE(p != nullptr);
        CHECK_THAT(p->range.start, WithinRel(spec.min, 1e-6f));
        CHECK_THAT(p->range.end, WithinRel(spec.max, 1e-6f));
        CHECK_THAT(p->get(), WithinAbs(spec.defaultValue, 1e-4f));
        CHECK(p->isAutomatable());
        CHECK(p->getLabel().isEmpty()); // units live in the value text (CLAP shows only that)
    }
}

TEST_CASE("Ratio, attack and release use a log knob law", "[parameters]")
{
    LustreOptoAudioProcessor processor;
    auto& apvts = processor.getValueTreeState();

    // Half the travel lands on the geometric mean of the range.
    CHECK_THAT(apvts.getParameterRange("ratio").convertFrom0to1(0.5f), WithinRel(4.4721360f, 1e-5f));
    CHECK_THAT(apvts.getParameterRange("attack").convertFrom0to1(0.5f), WithinRel(12.247449f, 1e-5f));
    CHECK_THAT(apvts.getParameterRange("release").convertFrom0to1(0.5f), WithinRel(0.70710678f, 1e-5f));
}

TEST_CASE("Choice parameters have the planned choices and defaults", "[parameters]")
{
    LustreOptoAudioProcessor processor;
    auto& apvts = processor.getValueTreeState();

    const ChoiceSpec specs[] = {
        {"timing", {"Fixed", "Manual", "Fix./Man.", "Fix./2A"}, 1, true},
        {"scHpf", {"Off", "60 Hz", "90 Hz", "150 Hz"}, 0, true},
        {"scSource", {"Internal", "External"}, 0, true},
        {"stereoMode", {"Linked", "Dual Mono", "Mid/Side", "Mono"}, 0, true},
        {"oversampling", {"Off", "2x", "4x", "8x"}, 2, false},
        {"meter", {"Input", "Gain Reduction", "Output"}, 1, false},
        {"levelMatch", {"Off", "On"}, 0, false},
    };

    for (const auto& spec : specs)
    {
        INFO(spec.id);
        auto* p = dynamic_cast<juce::AudioParameterChoice*>(apvts.getParameter(spec.id));
        REQUIRE(p != nullptr);
        CHECK(p->choices == spec.choices);
        CHECK(p->getIndex() == spec.defaultIndex);
        CHECK(p->isAutomatable() == spec.automatable);
    }
}

TEST_CASE("Value text carries the units", "[parameters]")
{
    LustreOptoAudioProcessor processor;
    auto& apvts = processor.getValueTreeState();

    const auto text = [&](const char* id, float value)
    {
        auto* p = apvts.getParameter(id);
        return p->getText(p->convertTo0to1(value), 64);
    };

    CHECK(text("threshold", -20.0f) == "-20.0 dBu");
    CHECK(text("inputDrive", 6.0f) == "+6.0 dB");
    CHECK(text("ratio", 4.0f) == "4.0:1");
    CHECK(text("attack", 0.5f) == "0.50 ms");
    CHECK(text("attack", 300.0f) == "300.0 ms");
    CHECK(text("release", 0.05f) == "50 ms");
    CHECK(text("release", 10.0f) == "10.00 s");
    CHECK(text("mix", 100.0f) == "100 %");
}

TEST_CASE("Value -> text -> value -> text is stable for every parameter", "[parameters]")
{
    // The same check as clap-validator's param-conversions test, at more points.
    LustreOptoAudioProcessor processor;

    for (auto* p : processor.getParameters())
    {
        INFO(p->getName(64));
        // Dense sweep: unit and decimal boundaries (1 s, 10 ms) must round-trip too.
        for (int step = 0; step <= 20000; ++step)
        {
            const float normalised = static_cast<float>(step) / 20000.0f;
            const auto text = p->getText(normalised, 64);
            const auto again = p->getText(p->getValueForText(text), 64);
            if (text != again)
                FAIL_CHECK(text << " -> " << again << " at " << normalised);
        }
    }
}
