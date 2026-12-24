// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Signal path at low level (docs/RESEARCH_AND_PLAN.md §2, §5): below the knee the plugin is unity
// gain, delayed by exactly the latency it reports, for mono and stereo, with or without a
// sidechain, at any block size, sample rate and oversampling choice.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "PluginProcessor.h"
#include "FittedProcessor.h"
#include "TestPlayHead.h"

#include <cmath>
#include <functional>
#include <numbers>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace
{
bool setLayout(LustreOptoAudioProcessor& processor, const juce::AudioChannelSet& main,
               const juce::AudioChannelSet& sidechain)
{
    juce::AudioProcessor::BusesLayout layout;
    layout.inputBuses.add(main);
    layout.inputBuses.add(sidechain);
    layout.outputBuses.add(main);
    return processor.setBusesLayout(layout);
}

/** A 1 kHz sine at -40 dBFS peak on every channel: far below the default threshold's knee
    (threshold +10 dBu = -12 dBFS, knee from about -21 dBFS), so the opto passes unity. */
double probe(long n, double sampleRate)
{
    return 0.01 * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(n) / sampleRate);
}

/** Runs 0.5 s of the probe in blocks and returns channel 0's output. */
std::vector<float> runProbe(LustreOptoAudioProcessor& processor, double sampleRate, int blockSize)
{
    const int channels = processor.getTotalNumInputChannels();
    const auto total = static_cast<long>(0.5 * sampleRate);
    juce::AudioBuffer<float> buffer(channels, blockSize);
    juce::MidiBuffer midi;
    std::vector<float> out;

    for (long start = 0; start < total; start += blockSize)
    {
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < blockSize; ++i)
                buffer.setSample(ch, i, static_cast<float>(probe(start + i, sampleRate)));

        processor.processBlock(buffer, midi);

        for (int i = 0; i < blockSize; ++i)
            out.push_back(buffer.getSample(0, i));
    }

    return out;
}

/** RMS difference between the output and the input delayed by `delay`, over the last 0.2 s. */
double misalignment(const std::vector<float>& out, double sampleRate, int delay)
{
    const auto from = static_cast<long>(out.size()) - static_cast<long>(0.2 * sampleRate);
    double sum = 0.0;

    for (auto n = static_cast<std::size_t>(from); n < out.size(); ++n)
    {
        const double e = out[n] - probe(static_cast<long>(n) - delay, sampleRate);
        sum += e * e;
    }

    return std::sqrt(sum / (0.2 * sampleRate));
}

/** Checks that the output is the probe, delayed by the reported latency plus the audio path's
    own group delay: the transformers' two 31.8 kHz poles delay 1 kHz by 2 / (2 pi 31.8 kHz) =
    10 us, which is 0.5 samples at 48 kHz but 1.9 at 192 kHz (none at 44.1/48 kHz with
    oversampling Off, where the poles are left out). So the best
    alignment must fall between the latency and the latency plus that delay (rounded up), and
    there the output must match within the path's level and phase tolerance. */
void checkUnityAtLatency(LustreOptoAudioProcessor& processor, double sampleRate, int blockSize)
{
    const int latency = processor.getLatencySamples();
    const auto out = runProbe(processor, sampleRate, blockSize);
    const int groupDelay = static_cast<int>(std::ceil(1.0e-5 * sampleRate));
    int best = latency - 3;

    for (int d = latency - 3; d <= latency + groupDelay + 3; ++d)
        if (misalignment(out, sampleRate, d) < misalignment(out, sampleRate, best))
            best = d;

    CHECK(best >= latency);
    CHECK(best <= latency + groupDelay);
    CHECK(misalignment(out, sampleRate, best) < 0.07 * 0.01 / std::sqrt(2.0));
}

} // namespace

TEST_CASE("Below the knee: unity gain at the reported latency, every layout and block size",
          "[passthrough]")
{
    const auto main = GENERATE(juce::AudioChannelSet::mono(), juce::AudioChannelSet::stereo());
    const auto sidechain = GENERATE(juce::AudioChannelSet::disabled(),
                                    juce::AudioChannelSet::mono(), juce::AudioChannelSet::stereo());
    const int blockSize = GENERATE(1, 7, 64, 511, 512, 513, 4096);
    const double sampleRate = GENERATE(44100.0, 48000.0, 96000.0);
    INFO("main " << main.size() << ", sidechain " << sidechain.size() << ", block " << blockSize
                 << ", " << sampleRate << " Hz");

    FittedProcessor processor;
    REQUIRE(setLayout(processor, main, sidechain));
    processor.prepareToPlay(sampleRate, blockSize);
    REQUIRE(processor.getTotalNumInputChannels() == main.size() + sidechain.size());
    CHECK(processor.getActivePipeline() == 2); // default 4x
    checkUnityAtLatency(processor, sampleRate, blockSize);
    processor.releaseResources();
}

TEST_CASE("Below the knee: unity gain at the reported latency, every oversampling choice",
          "[passthrough][oversampling]")
{
    const double sampleRate = GENERATE(44100.0, 48000.0, 96000.0, 192000.0);
    const int choice = GENERATE(0, 1, 2, 3);
    INFO(sampleRate << " Hz, oversampling choice " << choice);

    FittedProcessor processor;
    auto* p = processor.getValueTreeState().getParameter("oversampling");
    p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(choice)));
    processor.prepareToPlay(sampleRate, 512);
    CHECK(processor.getActivePipeline() ==
          LustreOptoAudioProcessor::effectivePipeline(sampleRate, choice));
    constexpr int delays[]{0, 49, 61, 65}; // measured FIR group delays, DECISIONS 2026-11-21
    CHECK(processor.getLatencySamples() == delays[processor.getActivePipeline()]);
    checkUnityAtLatency(processor, sampleRate, 512);
}

TEST_CASE("Oversampling is capped at a 384 kHz processing rate", "[oversampling]")
{
    // DynSat's table (its CLAUDE.md §6): choice Off / 2x / 4x / 8x -> pipeline index.
    using P = LustreOptoAudioProcessor;
    const struct
    {
        double rate;
        int expected[4];
    } table[] = {{44100.0, {0, 1, 2, 3}}, {48000.0, {0, 1, 2, 3}},  {88200.0, {0, 1, 2, 2}},
                 {96000.0, {0, 1, 2, 2}}, {192000.0, {0, 1, 1, 1}}, {384000.0, {0, 0, 0, 0}}};

    for (const auto& row : table)
        for (int choice = 0; choice < 4; ++choice)
        {
            INFO(row.rate << " Hz, choice " << choice);
            CHECK(P::effectivePipeline(row.rate, choice) == row.expected[choice]);
        }
}

TEST_CASE("Oversampling waits while the transport plays and commits when it stops",
          "[oversampling]")
{
    const bool bypass = GENERATE(false, true);
    const int requested = GENERATE(0, 1, 3);
    constexpr int delays[]{0, 49, 61, 65}; // measured FIR group delays, DECISIONS 2026-11-21
    FittedProcessor processor;
    lustreopto::test::TestPlayHead transport;
    transport.playing = true;
    processor.setPlayHead(&transport);
    auto& state = processor.getValueTreeState();
    state.getParameter("mix")->setValueNotifyingHost(0.0f);
    auto* p = state.getParameter("oversampling");
    processor.prepareToPlay(48000.0, 256);
    juce::AudioBuffer<float> buffer(2, 256);
    juce::MidiBuffer midi;

    // An impulse at the block's start comes out exactly `delay` samples later, nothing else.
    const auto checkImpulse = [&](int delay)
    {
        buffer.clear();
        buffer.setSample(0, 0, 0.1f);
        if (bypass)
            processor.processBlockBypassed(buffer, midi);
        else
            processor.processBlock(buffer, midi);
        for (int i = 0; i < 256; ++i)
            REQUIRE_THAT(buffer.getSample(0, i), WithinAbs(i == delay ? 0.1 : 0.0, 1e-7));
    };

    checkImpulse(61);
    p->setValueNotifyingHost(p->convertTo0to1(static_cast<float>(requested)));
    CHECK(processor.isOversamplingPending());

    // Playing: the delay and the reported latency stay together at 4x, through a host reset too.
    for (int n = 0; n < 20; ++n)
    {
        checkImpulse(61);
        processor.updateFromMessageThread();
        REQUIRE(processor.getLatencySamples() == 61);
    }
    processor.reset();
    checkImpulse(61);
    REQUIRE(processor.isOversamplingPending());

    // Stopped: the next block already runs at the new factor; the message thread reports it.
    transport.playing = false;
    checkImpulse(delays[requested]);
    CHECK_FALSE(processor.isOversamplingPending());
    CHECK(processor.getActivePipeline() == requested);
    processor.updateFromMessageThread();
    CHECK(processor.getLatencySamples() == delays[requested]);

    // And it stays there when playback starts again.
    transport.playing = true;
    checkImpulse(delays[requested]);
}

TEST_CASE("A host that stops calling process gets the change from the message thread",
          "[oversampling]")
{
    constexpr int delays[]{0, 49, 61, 65};
    const bool offline = GENERATE(false, true);
    CAPTURE(offline);
    FittedProcessor processor;
    lustreopto::test::TestPlayHead transport;
    transport.playing = true; // the last block the host sent was playing
    processor.setPlayHead(&transport);
    processor.getValueTreeState().getParameter("mix")->setValueNotifyingHost(0.0f);
    processor.setNonRealtime(offline);
    processor.prepareToPlay(48000.0, 256);
    juce::AudioBuffer<float> buffer(2, 256);
    juce::MidiBuffer midi;
    buffer.clear();
    processor.processBlock(buffer, midi);

    auto* p = processor.getValueTreeState().getParameter("oversampling");
    p->setValueNotifyingHost(p->convertTo0to1(1.0f));
    processor.updateFromMessageThread(); // a block arrived since the last tick: not idle
    REQUIRE(processor.isOversamplingPending());

    for (int n = 0; n < LustreOptoAudioProcessor::idleTicksToCommit; ++n)
        processor.updateFromMessageThread();

    if (offline)
    {
        // An offline render can pause between blocks: it never commits mid-render.
        CHECK(processor.isOversamplingPending());
        CHECK(processor.getLatencySamples() == delays[2]);
        return;
    }

    CHECK_FALSE(processor.isOversamplingPending());
    CHECK(processor.getLatencySamples() == delays[1]);
    buffer.clear();
    buffer.setSample(0, 0, 0.1f);
    processor.processBlock(buffer, midi);
    for (int i = 0; i < 256; ++i)
        REQUIRE_THAT(buffer.getSample(0, i), WithinAbs(i == delays[1] ? 0.1 : 0.0, 1e-7));
}

TEST_CASE("Main bus layouts: mono or stereo, input matching output; sidechain optional",
          "[passthrough]")
{
    FittedProcessor processor;
    using Set = juce::AudioChannelSet;

    const auto supported = [&](const Set& in, const Set& out, const Set& sc)
    {
        juce::AudioProcessor::BusesLayout layout;
        layout.inputBuses.add(in);
        layout.inputBuses.add(sc);
        layout.outputBuses.add(out);
        return processor.checkBusesLayoutSupported(layout);
    };

    CHECK(supported(Set::mono(), Set::mono(), Set::disabled()));
    CHECK(supported(Set::stereo(), Set::stereo(), Set::disabled()));
    CHECK(supported(Set::stereo(), Set::stereo(), Set::mono()));
    CHECK(supported(Set::mono(), Set::mono(), Set::stereo()));

    CHECK_FALSE(supported(Set::mono(), Set::stereo(), Set::disabled()));
    CHECK_FALSE(supported(Set::stereo(), Set::mono(), Set::disabled()));
    CHECK_FALSE(supported(Set::create5point1(), Set::create5point1(), Set::disabled()));
    CHECK_FALSE(supported(Set::stereo(), Set::stereo(), Set::create5point1()));
}

TEST_CASE("Default layout is stereo in/out with the sidechain off", "[passthrough]")
{
    FittedProcessor processor;
    CHECK(processor.getMainBusNumInputChannels() == 2);
    CHECK(processor.getMainBusNumOutputChannels() == 2);
    REQUIRE(processor.getBusCount(true) == 2);
    CHECK_FALSE(processor.getBus(true, 1)->isEnabled());
}

TEST_CASE("CPU: real-time load per oversampling choice (hidden; run by name)", "[.][cpu]")
{
    // Stereo, 48 kHz, 512-sample blocks, programme-like noise compressed by about 10 dB.
    // LUSTREOPTO_CPU_DRAWER=1 measures with the Harmonics view open (the clean twins running).
    const int drawer =
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_CPU_DRAWER", "0").getIntValue();

    for (int choice = 0; choice < 4; ++choice)
    {
        LustreOptoAudioProcessor processor; // as shipped: Tolerance 100 %
        processor.drawerView.store(drawer);
        auto& apvts = processor.getValueTreeState();

        for (const auto& [id, v] : {std::pair{"oversampling", static_cast<float>(choice)},
                                    std::pair{"threshold", -20.0f}})
        {
            auto* p = apvts.getParameter(id);
            p->setValueNotifyingHost(p->convertTo0to1(v));
        }

        processor.prepareToPlay(48000.0, 512);
        juce::AudioBuffer<float> buffer(2, 512);
        juce::MidiBuffer midi;
        juce::Random random(1);
        const int blocks = 48000 * 10 / 512; // 10 s of audio
        const auto start = juce::Time::getHighResolutionTicks();

        for (int b = 0; b < blocks; ++b)
        {
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 512; ++i)
                    buffer.setSample(ch, i, 0.3f * (random.nextFloat() * 2.0f - 1.0f));

            processor.processBlock(buffer, midi);
        }

        const double seconds = juce::Time::highResolutionTicksToSeconds(
            juce::Time::getHighResolutionTicks() - start);
        std::printf("oversampling choice %d: %.1f %% of real time (one core)\n", choice,
                    100.0 * seconds / (blocks * 512.0 / 48000.0));
    }
}
