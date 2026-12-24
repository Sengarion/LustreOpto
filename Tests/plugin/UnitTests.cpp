// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Units through the AudioProcessor (DECISIONS 2026-12-23): every new instance draws its own two of the
// 25, the pair is saved and recalled, mono runs on the first, and a redraw doesn't click.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "Parameters.h"
#include "PluginEditor.h"
#include "PluginProcessor.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <set>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace params = lustreopto::params;
using lustreopto::dsp::UnitPair;
using Processor = LustreOptoAudioProcessor;

namespace
{
constexpr double fs = 48000.0;
constexpr int blockSize = 512;

void set(Processor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

/** Makes `processor` run on the given units, as a saved session would. */
void load(Processor& processor, UnitPair units)
{
    juce::MemoryBlock block;
    processor.getStateInformation(block);
    auto xml = juce::AudioProcessor::getXmlFromBinary(block.getData(), static_cast<int>(block.getSize()));
    xml->setAttribute("unitA", units.first + 1);
    xml->setAttribute("unitB", units.second + 1);
    juce::AudioProcessor::copyXmlToBinary(*xml, block);
    processor.setStateInformation(block.getData(), static_cast<int>(block.getSize()));
}

/** A centred programme with beats, compressed by several dB. */
float programme(long n)
{
    const double t = static_cast<double>(n) / fs;
    const double beat = std::fmod(t, 0.25);
    return static_cast<float>(0.7 * std::exp(-12.0 * beat) * std::sin(2.0 * std::numbers::pi * 60.0 * t) +
                              0.15 * std::sin(2.0 * std::numbers::pi * 700.0 * t));
}

std::vector<std::vector<float>> render(Processor& processor, double seconds, long start = 0)
{
    const int channels = processor.getTotalNumInputChannels();
    juce::AudioBuffer<float> buffer(channels, blockSize);
    juce::MidiBuffer midi;
    std::vector<std::vector<float>> out(static_cast<std::size_t>(channels));
    for (long n = start; n < start + std::lround(seconds * fs); n += blockSize)
    {
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < blockSize; ++i)
                buffer.setSample(ch, i, programme(n + i));
        processor.processBlock(buffer, midi);
        for (int ch = 0; ch < channels; ++ch)
            out[static_cast<std::size_t>(ch)].insert(out[static_cast<std::size_t>(ch)].end(),
                                                    buffer.getReadPointer(ch),
                                                    buffer.getReadPointer(ch) + blockSize);
    }
    return out;
}

std::unique_ptr<Processor> make(bool mono = false)
{
    auto processor = std::make_unique<Processor>();
    if (mono)
    {
        juce::AudioProcessor::BusesLayout layout;
        layout.inputBuses.add(juce::AudioChannelSet::mono());
        layout.inputBuses.add(juce::AudioChannelSet::disabled());
        layout.outputBuses.add(juce::AudioChannelSet::mono());
        REQUIRE(processor->setBusesLayout(layout));
    }
    set(*processor, params::threshold, -10.0f);
    processor->prepareToPlay(fs, blockSize);
    return processor;
}

/** RMS of a - b relative to a, dB. */
double differenceDb(const std::vector<float>& a, const std::vector<float>& b)
{
    double d = 0.0, s = 1.0e-30;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        d += std::pow(static_cast<double>(a[i]) - static_cast<double>(b[i]), 2.0);
        s += std::pow(static_cast<double>(a[i]), 2.0);
    }
    return 10.0 * std::log10(d / s + 1.0e-30);
}
} // namespace

TEST_CASE("Twelve open instances hold 24 different units; a closed one's go back", "[units]")
{
    std::vector<std::unique_ptr<Processor>> open;
    std::set<int> held;
    for (int i = 0; i < 12; ++i)
    {
        open.push_back(std::make_unique<Processor>());
        const auto units = open.back()->getUnits();
        REQUIRE(units.isValid());
        held.insert({units.first, units.second});
    }
    CHECK(held.size() == 24);

    // One unit is free, and closing an instance frees its two: the next draw is from those three.
    const auto freed = open.front()->getUnits();
    std::set<int> available{freed.first, freed.second};
    for (int u = 0; u < 25; ++u)
        if (held.count(u) == 0)
            available.insert(u);
    open.front().reset();
    open.front() = std::make_unique<Processor>();
    const auto next = open.front()->getUnits();
    CHECK(available.count(next.first) == 1);
    CHECK(available.count(next.second) == 1);

    // More instances than units can cover still get two different ones each.
    for (int i = 0; i < 12; ++i)
        open.push_back(std::make_unique<Processor>());
    for (const auto& p : open)
        CHECK(p->getUnits().isValid());
}

TEST_CASE("The draw is random: a lone instance gets many different pairs", "[units]")
{
    // 40 draws from 600 ordered pairs. Fewer than 20 different ones is all but impossible.
    std::set<std::pair<int, int>> pairs;
    for (int i = 0; i < 40; ++i)
    {
        Processor processor;
        pairs.insert({processor.getUnits().first, processor.getUnits().second});
    }
    CHECK(pairs.size() > 20);
}

TEST_CASE("Units are saved and recalled; without valid ones the instance keeps its own", "[units][state]")
{
    Processor source, target;
    REQUIRE_FALSE(source.getUnits() == target.getUnits());
    juce::MemoryBlock block;
    source.getStateInformation(block);
    target.setStateInformation(block.getData(), static_cast<int>(block.getSize()));
    CHECK(target.getUnits() == source.getUnits());

    // Out of range, twice the same, or missing.
    const auto own = target.getUnits();
    for (const auto bad : {UnitPair{-1, 3}, UnitPair{3, 25}, UnitPair{4, 4}})
    {
        load(target, bad);
        CHECK(target.getUnits() == own);
    }
    juce::AudioProcessor::copyXmlToBinary(juce::XmlElement(Processor::stateType), block);
    target.setStateInformation(block.getData(), static_cast<int>(block.getSize()));
    CHECK(target.getUnits() == own);
}

TEST_CASE("The same units render the same; other units, and left and right, don't", "[units]")
{
    auto a = make(), b = make(), c = make();
    load(*a, {0, 1});
    load(*b, {0, 1});
    load(*c, {2, 3});
    for (auto* p : {a.get(), b.get(), c.get()})
        p->prepareToPlay(fs, blockSize);
    const auto outA = render(*a, 2.0), outB = render(*b, 2.0), outC = render(*c, 2.0);
    CHECK(outA == outB);

    // The table's differences reach the output well above the noise of any 24-bit chain, and
    // stay a matter of tolerance: a cell 6 % apart is 0.5 dB, -24 dB as a difference.
    for (const double d : {differenceDb(outA[0], outC[0]), differenceDb(outA[1], outC[1]),
                           differenceDb(outA[0], outA[1])})
    {
        INFO("difference " << d << " dB");
        CHECK(d > -60.0);
        CHECK(d < -20.0);
    }

    // At Tolerance 0 they are all the same machine.
    for (auto* p : {a.get(), c.get()})
    {
        set(*p, params::tolerance, 0.0f);
        p->prepareToPlay(fs, blockSize);
    }
    const auto zeroA = render(*a, 1.0), zeroC = render(*c, 1.0);
    CHECK(zeroA == zeroC);
    CHECK(zeroA[0] == zeroA[1]);
}

TEST_CASE("Mono runs on the first unit, as a mode and as a bus", "[units][stereo]")
{
    auto stereo = make(), mode = make(), bus = make(true), otherSecond = make();
    load(*stereo, {5, 9});
    load(*mode, {5, 9});
    load(*bus, {5, 9});
    load(*otherSecond, {5, 17});
    for (auto* p : {mode.get(), otherSecond.get()})
        set(*p, params::stereoMode, static_cast<float>(params::StereoMode::Mono));
    for (auto* p : {stereo.get(), mode.get(), bus.get(), otherSecond.get()})
        p->prepareToPlay(fs, blockSize);

    const auto s = render(*stereo, 1.0), m = render(*mode, 1.0), b = render(*bus, 1.0),
               o = render(*otherSecond, 1.0);
    CHECK(differenceDb(m[0], m[1]) < -120.0); // no left and right in mono
    // Centred material on the stereo instance's left is the same unit with the same input.
    CHECK(differenceDb(s[0], m[0]) < -120.0);
    CHECK(differenceDb(s[0], b[0]) < -120.0);
    CHECK(differenceDb(m[0], o[0]) < -120.0); // the second unit has no say
}

TEST_CASE("Redrawing the units while playing gives two others and doesn't click", "[units]")
{
    auto processor = make();
    set(*processor, params::threshold, -30.0f);
    set(*processor, params::release, 5.0f);

    // A quiet high sine on heavy, settled GR: a step in gain or character would stand out.
    juce::AudioBuffer<float> buffer(2, blockSize);
    juce::MidiBuffer midi;
    long n = 0;
    const auto largestError = [&](int blocks)
    {
        // Second difference of a sine, beyond what the sine itself has.
        const double w = 2.0 * std::numbers::pi * 200.0 / fs;
        double largest = 0.0;
        for (int b = 0; b < blocks; ++b)
        {
            for (int i = 0; i < blockSize; ++i, ++n)
                for (int ch = 0; ch < 2; ++ch)
                    buffer.setSample(ch, i, static_cast<float>(0.3 * std::sin(w * static_cast<double>(n))));
            processor->processBlock(buffer, midi);
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 2; i < blockSize; ++i)
                {
                    const double y0 = static_cast<double>(buffer.getSample(ch, i - 2));
                    const double y1 = static_cast<double>(buffer.getSample(ch, i - 1));
                    const double y2 = static_cast<double>(buffer.getSample(ch, i));
                    largest = std::max(largest, std::abs(y2 - 2.0 * std::cos(w) * y1 + y0));
                }
        }
        return largest;
    };

    largestError(300);
    const double steady = largestError(50);
    const auto before = processor->getUnits();
    processor->redrawUnits();
    const auto after = processor->getUnits();
    const double during = largestError(30);
    INFO("steady " << steady << ", during the change " << during);
    CHECK(during < 2.0 * steady);
    for (const int unit : {after.first, after.second})
    {
        CHECK(unit != before.first);
        CHECK(unit != before.second);
    }
}

TEST_CASE("The settings menu shows the unit numbers; REDRAW draws two others", "[units][editor]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    load(processor, {6, 18});
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditorAndMakeActive());
    auto& menu = dynamic_cast<LustreOptoAudioProcessorEditor&>(*editor).getSettingsMenu();
    CHECK(menu.getUnitsText() == juce::String::fromUTF8("UNITS 7 \xc2\xb7 19"));

    auto* redraw = dynamic_cast<juce::TextButton*>(menu.findChildWithID("redraw"));
    REQUIRE(redraw != nullptr);
    redraw->onClick();
    CHECK_FALSE(processor.getUnits() == UnitPair{6, 18});
    CHECK(menu.getUnitsText().contains(juce::String(processor.getUnits().first + 1)));
}
