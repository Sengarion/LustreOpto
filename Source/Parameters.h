// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "dsp/Calibration.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <functional>

/** LustreOpto parameter IDs, ranges, defaults and the APVTS layout (docs/RESEARCH_AND_PLAN.md §6).

    Never rename an ID, reorder choices or change a version hint after the first real session:
    CLAP hashes the ID strings. Hosts also store choice values in sessions and automation.
    Until then (see CLAUDE.md §0) everything here may still change.
*/
namespace lustreopto::params
{
inline constexpr auto inputDrive = "inputDrive";
inline constexpr auto threshold = "threshold";
inline constexpr auto ratio = "ratio";
inline constexpr auto attack = "attack";
inline constexpr auto release = "release";
inline constexpr auto timing = "timing";
inline constexpr auto gain = "gain";
inline constexpr auto mix = "mix";
inline constexpr auto scHpf = "scHpf";
inline constexpr auto scSource = "scSource";
inline constexpr auto stereoMode = "stereoMode";
inline constexpr auto tolerance = "tolerance";
inline constexpr auto heat = "heat";
inline constexpr auto oversampling = "oversampling";
inline constexpr auto meter = "meter";
inline constexpr auto outputTrim = "outputTrim";
inline constexpr auto levelMatch = "levelMatch";

/** Every ID, in layout (and editor) order. */
inline constexpr const char* allIds[] = {inputDrive, threshold, ratio,    attack,       release,
                                         timing,     gain,      mix,      scHpf,        scSource,
                                         stereoMode, tolerance, heat,         oversampling, meter,
                                         outputTrim, levelMatch};

/** Version hint for every parameter (juce::ParameterID). Parameters added after the first real
    session get 2. */
inline constexpr int versionHint = 1;

/** Choice indices. The order is part of the saved state, so only ever append. */
enum class Timing
{
    Fixed = 0,
    Manual,
    FixedManual,
    FixedOpto ///< the fixed fast timing plus a two-stage opto release (not on the CL 1B)
};

enum class SidechainHpf
{
    Off = 0,
    Hz60,
    Hz90,
    Hz150
};

enum class SidechainSource
{
    Internal = 0,
    External
};

/** How the two channels are compressed (DECISIONS 2026-11-24): one shared GR (Linked), each its
    own (Dual Mono), mid and side each their own (Mid/Side), or the mono sum on both outputs (Mono).
    Same order as dsp::StereoMode. */
enum class StereoMode
{
    Linked = 0,
    DualMono,
    MidSide,
    Mono
};

enum class Oversampling
{
    Off = 0,
    x2,
    x4,
    x8
};

/** Level Match: hold the output at the input's loudness, for fair comparisons with bypass. */
enum class LevelMatch
{
    Off = 0,
    On
};

enum class Meter
{
    Input = 0,
    GainReduction,
    Output
};

using HW = lustreopto::dsp::HardwareRanges;

/** Ranges and defaults (§6). Units: dB, dBu, ms, s, %. */
inline constexpr float inputDriveMinDb = -12.0f;
inline constexpr float inputDriveMaxDb = 24.0f;
inline constexpr float inputDriveDefaultDb = 0.0f;
inline constexpr float thresholdMinDbu = -40.0f;
inline constexpr float thresholdMaxDbu = 20.0f;
inline constexpr float thresholdDefaultDbu = 10.0f;
inline constexpr float ratioMin = 2.0f;
inline constexpr float ratioMax = 10.0f;
inline constexpr float ratioDefault = 4.0f;
inline constexpr float attackMinMs = 0.5f;
inline constexpr float attackMaxMs = 300.0f;
inline constexpr float attackDefaultMs = 10.0f;
inline constexpr float releaseMinSeconds = 0.05f;
inline constexpr float releaseMaxSeconds = 10.0f;
inline constexpr float releaseDefaultSeconds = 0.5f;
inline constexpr Timing timingDefault = Timing::Manual;
inline constexpr float gainMaxDb = 30.0f;
inline constexpr float gainDefaultDb = 0.0f;
inline constexpr float mixDefaultPercent = 100.0f;
inline constexpr SidechainHpf scHpfDefault = SidechainHpf::Off;
inline constexpr SidechainSource scSourceDefault = SidechainSource::Internal;
inline constexpr StereoMode stereoModeDefault = StereoMode::Linked;
inline constexpr float toleranceDefaultPercent = 100.0f; ///< every instance its own
inline constexpr float heatDefaultPercent = 0.0f;
inline constexpr Oversampling oversamplingDefault = Oversampling::x4;
inline constexpr Meter meterDefault = Meter::GainReduction;
inline constexpr LevelMatch levelMatchDefault = LevelMatch::Off;
inline constexpr float outputTrimMaxDb = 24.0f;
inline constexpr float outputTrimDefaultDb = 0.0f;

namespace detail
{
/** The float parameter equals the DSP constant rounded to float (0.05 has no exact float). */
constexpr bool same(float parameter, double dsp) noexcept
{
    return std::equal_to<float>{}(parameter, static_cast<float>(dsp));
}
} // namespace detail

// The parameter ranges are the hardware's (§1.1); keep both sides in step.
static_assert(detail::same(thresholdMinDbu, HW::thresholdMinDbu));
static_assert(detail::same(thresholdMaxDbu, HW::thresholdMaxDbu));
static_assert(detail::same(ratioMin, HW::ratioMin));
static_assert(detail::same(ratioMax, HW::ratioMax));
static_assert(detail::same(attackMinMs, HW::attackMinMs));
static_assert(detail::same(attackMaxMs, HW::attackMaxMs));
static_assert(detail::same(releaseMinSeconds, HW::releaseMinSeconds));
static_assert(detail::same(releaseMaxSeconds, HW::releaseMaxSeconds));
static_assert(detail::same(gainMaxDb, HW::gainMaxDb));

inline juce::StringArray timingChoices()
{
    return {"Fixed", "Manual", "Fix./Man.", "Fix./2A"};
}

inline juce::StringArray scHpfChoices()
{
    return {"Off", "60 Hz", "90 Hz", "150 Hz"};
}

inline juce::StringArray scSourceChoices()
{
    return {"Internal", "External"};
}

inline juce::StringArray stereoModeChoices()
{
    return {"Linked", "Dual Mono", "Mid/Side", "Mono"};
}

inline juce::StringArray oversamplingChoices()
{
    return {"Off", "2x", "4x", "8x"};
}

inline juce::StringArray levelMatchChoices()
{
    return {"Off", "On"};
}

inline juce::StringArray meterChoices()
{
    return {"Input", "Gain Reduction", "Output"};
}

/** A logarithmic range (equal ratio per equal travel), matching dsp::logKnobValue(). */
inline juce::NormalisableRange<float> logRange(float minValue, float maxValue)
{
    return {minValue, maxValue,
            [](float start, float end, float position)
            {
                return static_cast<float>(lustreopto::dsp::logKnobValue(start, end, position));
            },
            [](float start, float end, float value)
            {
                return static_cast<float>(lustreopto::dsp::logKnobPosition(start, end, value));
            }};
}

/** Builds the full §6 parameter set. Units are part of the value text (CLAP shows only the text,
    never the label), so no parameter sets a label. New parameters are appended. */
inline juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout()
{
    using juce::AudioParameterChoice;
    using juce::AudioParameterChoiceAttributes;
    using juce::AudioParameterFloat;
    using juce::AudioParameterFloatAttributes;
    using juce::NormalisableRange;
    using juce::ParameterID;
    using juce::String;

    // Text -> value reads the leading number. Hosts and clap-validator (param-conversions) need
    // value -> text -> value -> text to be stable, and the units differ per parameter.
    const auto leadingNumber = [](const String& text)
    { return text.trimStart().getFloatValue(); };

    const auto withText =
        [leadingNumber](std::function<String(float)> formatter,
                        std::function<float(const String&)> parser = nullptr)
    {
        if (parser == nullptr)
            parser = leadingNumber;

        return AudioParameterFloatAttributes()
            .withStringFromValueFunction([format = std::move(formatter)](float value, int)
                                         { return format(value); })
            .withValueFromStringFunction([parse = std::move(parser)](const String& text)
                                         { return parse(text); });
    };

    const auto signedDb = [](const char* unit)
    {
        return [unit](float value)
        {
            const auto rounded = std::round(value * 10.0f) / 10.0f;
            return (rounded > 0.0f ? "+" : "") + String(rounded == 0.0f ? 0.0f : rounded, 1) + " " +
                   unit;
        };
    };

    const auto decibels = withText(signedDb("dB"));
    const auto dbu = withText(signedDb("dBu"));
    const auto ratioText = withText([](float v) { return String(v, 1) + ":1"; });
    // Units and decimals are chosen from the *rounded* value, so a value just under a boundary
    // that rounds onto it formats the same as the boundary itself (round-trip stability).
    const auto milliseconds = withText(
        [](float v)
        {
            return std::round(v * 100.0f) < 1000.0f ? String(v, 2) + " ms"
                                                     : String(v, 1) + " ms";
        });
    // Release shows ms below 1 s, so its parser must honour the unit.
    const auto seconds = withText(
        [](float v)
        {
            return std::round(v * 1000.0f) < 1000.0f ? String(v * 1000.0f, 0) + " ms"
                                                      : String(v, 2) + " s";
        },
        [leadingNumber](const String& text)
        {
            const float number = leadingNumber(text);
            return text.trimEnd().endsWithIgnoreCase("ms") ? number / 1000.0f : number;
        });
    const auto percent = withText([](float v) { return String(juce::roundToInt(v)) + " %"; });

    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    const auto addFloat = [&](const char* id, const char* name, NormalisableRange<float> range,
                              float defaultValue, const AudioParameterFloatAttributes& attributes)
    {
        layout.add(std::make_unique<AudioParameterFloat>(ParameterID{id, versionHint}, name, range,
                                                         defaultValue, attributes));
    };

    const auto addChoice = [&](const char* id, const char* name, const juce::StringArray& choices,
                               int defaultIndex, bool automatable = true)
    {
        layout.add(std::make_unique<AudioParameterChoice>(
            ParameterID{id, versionHint}, name, choices, defaultIndex,
            AudioParameterChoiceAttributes().withAutomatable(automatable)));
    };

    addFloat(inputDrive, "Input Drive", {inputDriveMinDb, inputDriveMaxDb}, inputDriveDefaultDb,
             decibels);
    addFloat(threshold, "Threshold", {thresholdMinDbu, thresholdMaxDbu}, thresholdDefaultDbu, dbu);
    addFloat(ratio, "Ratio", logRange(ratioMin, ratioMax), ratioDefault, ratioText);
    addFloat(attack, "Attack", logRange(attackMinMs, attackMaxMs), attackDefaultMs, milliseconds);
    addFloat(release, "Release", logRange(releaseMinSeconds, releaseMaxSeconds),
             releaseDefaultSeconds, seconds);
    addChoice(timing, "Timing", timingChoices(), static_cast<int>(timingDefault));
    addFloat(gain, "Gain", {0.0f, gainMaxDb}, gainDefaultDb, decibels);
    addFloat(mix, "Mix", {0.0f, 100.0f}, mixDefaultPercent, percent);
    addChoice(scHpf, "SC Low Cut", scHpfChoices(), static_cast<int>(scHpfDefault));
    addChoice(scSource, "SC Source", scSourceChoices(), static_cast<int>(scSourceDefault));
    addChoice(stereoMode, "Stereo Mode", stereoModeChoices(), static_cast<int>(stereoModeDefault));
    // How far this instance's two units differ from the fitted model (dsp/UnitVariations.h).
    addFloat(tolerance, "Tolerance", {0.0f, 100.0f}, toleranceDefaultPercent, percent);
    addFloat(heat, "Heat", {0.0f, 100.0f}, heatDefaultPercent, percent);
    addChoice(oversampling, "Oversampling", oversamplingChoices(),
              static_cast<int>(oversamplingDefault), false);
    addChoice(meter, "Meter", meterChoices(), static_cast<int>(meterDefault), false);
    addFloat(outputTrim, "Output Trim", {-outputTrimMaxDb, outputTrimMaxDb}, outputTrimDefaultDb,
             decibels);
    // A monitoring aid, like Meter: not automatable.
    addChoice(levelMatch, "Level Match", levelMatchChoices(), static_cast<int>(levelMatchDefault),
              false);

    return layout;
}
} // namespace lustreopto::params
