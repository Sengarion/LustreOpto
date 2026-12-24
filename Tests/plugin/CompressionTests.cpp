// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Phase 2 through the AudioProcessor (docs/RESEARCH_AND_PLAN.md §2, §4.3, §6): the parameters
// reach the control path with the right units and calibration, and the linear audio path applies
// Input Drive, Gain, Mix and Output Trim. Expected values come from the spec (1 dB of GR at
// threshold; 0 dBFS = +22 dBu) and from the gains' dB values.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "PluginProcessor.h"
#include "FittedProcessor.h"
#include "TestPlayHead.h"

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <vector>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace
{
constexpr double fs = 48000.0;
constexpr int blockSize = 512;

void set(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    REQUIRE(p != nullptr);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

bool setLayout(LustreOptoAudioProcessor& processor, const juce::AudioChannelSet& main,
               const juce::AudioChannelSet& sidechain)
{
    juce::AudioProcessor::BusesLayout layout;
    layout.inputBuses.add(main);
    layout.inputBuses.add(sidechain);
    layout.outputBuses.add(main);
    return processor.setBusesLayout(layout);
}

/** 750 Hz fits exactly 8 periods in a 512-sample block, so a block's RMS is the sine's RMS. */
constexpr double blockHz = 750.0;

/** A sine with the given RMS level. */
float sine(double rmsDbfs, double hz, long n)
{
    return static_cast<float>(std::sqrt(2.0) * std::pow(10.0, rmsDbfs / 20.0) *
                              std::sin(2.0 * std::numbers::pi * hz * static_cast<double>(n) / fs));
}

/** Runs `seconds` of audio. fill(channel, sampleIndex) gives each input channel (main, then
    sidechain); the output of the last block is left in `last`. */
void run(LustreOptoAudioProcessor& processor, double seconds,
         const std::function<float(int, long)>& fill, juce::AudioBuffer<float>& last)
{
    const int channels = processor.getTotalNumInputChannels();
    juce::AudioBuffer<float> buffer(channels, blockSize);
    juce::MidiBuffer midi;
    const long total = std::lround(seconds * fs);

    for (long start = 0; start < total; start += blockSize)
    {
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < blockSize; ++i)
                buffer.setSample(ch, i, fill(ch, start + i));

        processor.processBlock(buffer, midi);
    }

    last.makeCopyOf(buffer);
}

double rmsDb(const juce::AudioBuffer<float>& buffer, int channel)
{
    return 20.0 * std::log10(static_cast<double>(buffer.getRMSLevel(channel, 0, blockSize)));
}

/** Gain (dB) from the input RMS to the output RMS of the last block of a steady sine. */
double steadyGainDb(LustreOptoAudioProcessor& processor, double inputRmsDbfs, double seconds = 3.0)
{
    juce::AudioBuffer<float> out;
    run(processor, seconds, [&](int, long n) { return sine(inputRmsDbfs, blockHz, n); }, out);
    return rmsDb(out, 0) - inputRmsDbfs;
}

/** Index of the first sample of the last block run() processes. */
long lastBlockStart(double seconds)
{
    return (std::lround(seconds * fs) - 1) / blockSize * blockSize;
}
} // namespace

TEST_CASE("Threshold in dBu: a sine at the threshold level gets 1 dB of GR", "[compression]")
{
    // 0 dBFS = +22 dBu, so threshold -10 dBu is a sine at -32 dBFS RMS. Plan §9.1: 1.0 +- 0.2 dB.
    for (float ratio : {2.0f, 6.0f, 10.0f})
    {
        INFO("ratio " << ratio);
        FittedProcessor processor;
        set(processor, "threshold", -10.0f);
        set(processor, "ratio", ratio);
        set(processor, "attack", 0.5f);
        set(processor, "release", 1.0f);
        processor.prepareToPlay(fs, blockSize);

        juce::AudioBuffer<float> out;
        run(processor, 12.0, [](int, long n) { return sine(-32.0, 1000.0, n); }, out);
        CHECK_THAT(processor.getGainReductionDb(), WithinAbs(1.0f, 0.2f));

        // The same at 750 Hz, measured on the output level.
        CHECK_THAT(steadyGainDb(processor, -32.0, 1.0), WithinAbs(-1.0, 0.2));
    }
}

TEST_CASE("Input Drive and Gain don't move the compression", "[compression]")
{
    // Drive is colour only (DECISIONS 2026-11-24): the detector hears the transformer with
    // Drive's gain divided back out. At 1 kHz the transformer is linear at these levels
    // (0.001 % THD at +21 dBu), so the GR must not change with Drive at all.
    const auto grWith = [](float driveDb, float gainDb)
    {
        FittedProcessor processor;
        set(processor, "threshold", -10.0f);
        set(processor, "inputDrive", driveDb);
        set(processor, "gain", gainDb);
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 3.0, [](int, long n) { return sine(-30.0, 1000.0, n); }, out);
        return processor.getGainReductionDb();
    };

    const float plain = grWith(0.0f, 0.0f);
    CHECK(plain > 0.5f);
    CHECK_THAT(grWith(6.0f, 0.0f), WithinAbs(plain, 0.02f));
    CHECK_THAT(grWith(18.0f, 0.0f), WithinAbs(plain, 0.05f));
    CHECK_THAT(grWith(-12.0f, 0.0f), WithinAbs(plain, 0.02f));
    CHECK_THAT(grWith(0.0f, 20.0f), WithinAbs(plain, 1e-6f));
}

TEST_CASE("Below the knee: Drive, Gain and Output Trim are plain gains", "[compression]")
{
    // -60 dBFS is far below the default knee, so the opto passes unity and only the gains remain.
    struct Case
    {
        float drive, gain, trim;
    };

    for (const auto& c : {Case{6.0f, 0.0f, 0.0f}, Case{0.0f, 12.0f, 0.0f}, Case{0.0f, 0.0f, -9.0f},
                          Case{-6.0f, 20.0f, 3.0f}})
    {
        INFO("drive " << c.drive << ", gain " << c.gain << ", trim " << c.trim);
        FittedProcessor processor;
        set(processor, "inputDrive", c.drive);
        set(processor, "gain", c.gain);
        set(processor, "outputTrim", c.trim);
        processor.prepareToPlay(fs, blockSize);
        CHECK_THAT(steadyGainDb(processor, -60.0, 0.5),
                   WithinAbs(static_cast<double>(c.drive + c.gain + c.trim), 0.01));
        CHECK_THAT(processor.getGainReductionDb(), WithinAbs(0.0f, 0.0f));
    }
}

TEST_CASE("Mix 0 % is the dry input after Drive, even under heavy compression", "[compression]")
{
    FittedProcessor processor;
    set(processor, "threshold", -30.0f);
    set(processor, "inputDrive", 12.0f);
    set(processor, "gain", 10.0f);
    set(processor, "mix", 0.0f);
    processor.prepareToPlay(fs, blockSize);

    juce::AudioBuffer<float> out;
    run(processor, 1.0, [](int, long n) { return sine(-10.0, 1000.0, n); }, out);
    CHECK(processor.getGainReductionDb() > 10.0f);

    // The dry side is the input raised by Drive (+12 dB) and delayed by the reported latency, so
    // Mix blends at Drive's level; none of Drive's colour is on it.
    const long first = lastBlockStart(1.0) - processor.getLatencySamples();
    const auto drive = static_cast<float>(std::pow(10.0, 12.0 / 20.0));

    for (int i = 0; i < blockSize; ++i)
        REQUIRE_THAT(out.getSample(0, i),
                     WithinAbs(drive * sine(-10.0, 1000.0, first + i), 2.0e-6));
}

TEST_CASE("Mix 50 % is the average of dry and compressed", "[compression]")
{
    const auto lastBlock = [](float mixPercent)
    {
        FittedProcessor processor;
        set(processor, "threshold", -30.0f);
        set(processor, "mix", mixPercent);
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 2.0, [](int, long n) { return sine(-10.0, 1000.0, n); }, out);
        return out;
    };

    const auto wet = lastBlock(100.0f);
    const auto half = lastBlock(50.0f);
    const auto dry = lastBlock(0.0f);

    for (int i = 0; i < blockSize; ++i)
        CHECK_THAT(half.getSample(0, i),
                   WithinAbs(0.5f * (wet.getSample(0, i) + dry.getSample(0, i)), 1e-6f));
}

TEST_CASE("External sidechain keys the compression; Internal ignores the sidechain bus",
          "[compression]")
{
    const auto gr = [](int source, float mainDb, float keyDb)
    {
        FittedProcessor processor;
        REQUIRE(setLayout(processor, juce::AudioChannelSet::stereo(),
                          juce::AudioChannelSet::mono()));
        set(processor, "threshold", -20.0f);
        set(processor, "scSource", static_cast<float>(source));
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(
            processor, 2.0,
            [&](int ch, long n) { return sine(ch < 2 ? mainDb : keyDb, 1000.0, n); }, out);
        return processor.getGainReductionDb();
    };

    // Internal: the loud key is ignored, the quiet main signal isn't compressed, and vice versa.
    CHECK_THAT(gr(0, -70.0f, -10.0f), WithinAbs(0.0f, 0.0f));
    CHECK(gr(0, -10.0f, -70.0f) > 5.0f);
    // External: the key decides.
    CHECK(gr(1, -70.0f, -10.0f) > 5.0f);
    CHECK_THAT(gr(1, -10.0f, -70.0f), WithinAbs(0.0f, 0.0f));
}

TEST_CASE("External sidechain with the bus disabled falls back to the main input", "[compression]")
{
    FittedProcessor processor;
    set(processor, "threshold", -20.0f);
    set(processor, "scSource", 1.0f);
    processor.prepareToPlay(fs, blockSize);
    juce::AudioBuffer<float> out;
    run(processor, 2.0, [](int, long n) { return sine(-10.0, 1000.0, n); }, out);
    CHECK(processor.getGainReductionDb() > 5.0f);
}

TEST_CASE("Stereo Mode: Dual Mono leaves a quiet channel alone; Linked doesn't", "[compression][stereo]")
{
    for (int mode : {0, 1})
    {
        INFO((mode == 0 ? "linked" : "dual mono"));
        FittedProcessor processor;
        set(processor, "threshold", -20.0f);
        set(processor, "stereoMode", static_cast<float>(mode));
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 2.0,
            [](int ch, long n)
            { return ch == 0 ? sine(-10.0, 1000.0, n) : sine(-60.0, blockHz, n); },
            out);

        const double rightGain = rmsDb(out, 1) - -60.0;

        if (mode == 0)
            CHECK(rightGain < -5.0); // the right channel follows the left's GR
        else
            CHECK_THAT(rightGain, WithinAbs(0.0, 0.05));
    }
}

TEST_CASE("Stereo Mode: Mid/Side leaves a quiet side alone under a loud mid", "[compression][stereo]")
{
    // L = m + s, R = m - s: the mid is loud (compressed), the side 50 dB lower. In Mid/Side the
    // side has its own GR, below the knee, so it keeps its level; Linked gives it the mid's GR.
    for (int mode : {0, 2})
    {
        INFO((mode == 0 ? "linked" : "mid/side"));
        FittedProcessor processor;
        set(processor, "threshold", -20.0f);
        set(processor, "stereoMode", static_cast<float>(mode));
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 2.0,
            [](int ch, long n)
            {
                const float m = sine(-10.0, 1000.0, n), s = sine(-60.0, blockHz, n);
                return ch == 0 ? m + s : m - s;
            },
            out);

        juce::AudioBuffer<float> side(1, blockSize);

        for (int i = 0; i < blockSize; ++i)
            side.setSample(0, i, 0.5f * (out.getSample(0, i) - out.getSample(1, i)));

        CHECK(processor.getGainReductionDb() > 5.0f); // the mid is compressed in both
        const double sideGain = rmsDb(side, 0) - -60.0;

        if (mode == 0)
            CHECK(sideGain < -5.0);
        else
            CHECK_THAT(sideGain, WithinAbs(0.0, 0.05));
    }
}

namespace
{
/** Runs `seconds` with each channel's input from fill() and returns the whole output. */
std::vector<std::array<float, 2>> render(LustreOptoAudioProcessor& processor, double seconds,
                                         const std::function<float(int, long)>& fill)
{
    juce::AudioBuffer<float> buffer(2, blockSize);
    juce::MidiBuffer midi;
    std::vector<std::array<float, 2>> out;

    for (long start = 0; start < std::lround(seconds * fs); start += blockSize)
    {
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < blockSize; ++i)
                buffer.setSample(ch, i, fill(ch, start + i));

        processor.processBlock(buffer, midi);

        for (int i = 0; i < blockSize; ++i)
            out.push_back({buffer.getSample(0, i), buffer.getSample(1, i)});
    }

    return out;
}

/** Largest |a - b| over both channels. */
double largestDifference(const std::vector<std::array<float, 2>>& a,
                         const std::vector<std::array<float, 2>>& b)
{
    double largest = 0.0;

    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        for (std::size_t ch = 0; ch < 2; ++ch)
            largest = std::max(largest, static_cast<double>(std::abs(a[i][ch] - b[i][ch])));

    return largest;
}
} // namespace

TEST_CASE("Stereo Mode: centred material comes out of Mid/Side as out of Linked",
          "[compression][stereo]")
{
    // L = R: the side is silent and the mid is the input itself, so Mid/Side compresses exactly
    // what Linked does and decodes it to both sides.
    const auto fill = [](int, long n) { return sine(-6.0, 1000.0, n) + sine(-14.0, 90.0, n); };
    std::vector<std::array<float, 2>> outputs[2];

    for (int k = 0; k < 2; ++k)
    {
        FittedProcessor processor;
        set(processor, "threshold", -20.0f);
        set(processor, "stereoMode", static_cast<float>(k == 0 ? 0 : 2));
        processor.prepareToPlay(fs, blockSize);
        outputs[k] = render(processor, 1.0, fill);
    }

    CHECK(largestDifference(outputs[0], outputs[1]) < 1.0e-5);
}

TEST_CASE("Stereo Mode: Mono puts the compressed (L + R) / 2 on both outputs",
          "[compression][stereo]")
{
    // Mono with L = x, R = 0 is Linked with L = R = x / 2.
    FittedProcessor mono, linked;
    set(mono, "threshold", -20.0f);
    set(linked, "threshold", -20.0f);
    set(mono, "stereoMode", 3.0f);
    mono.prepareToPlay(fs, blockSize);
    linked.prepareToPlay(fs, blockSize);
    const auto x = [](long n) { return sine(-4.0, 1000.0, n) + sine(-12.0, 220.0, n); };
    const auto monoOut = render(mono, 1.0, [&](int ch, long n) { return ch == 0 ? x(n) : 0.0f; });
    const auto linkedOut = render(linked, 1.0, [&](int, long n) { return 0.5f * x(n); });

    CHECK(mono.getGainReductionDb() > 5.0f);
    CHECK(largestDifference(monoOut, linkedOut) < 1.0e-5);

    double sides = 0.0;

    for (const auto& frame : monoOut)
        sides = std::max(sides, static_cast<double>(std::abs(frame[0] - frame[1])));

    CHECK(sides < 1.0e-6);
}

TEST_CASE("Stereo Mode: switching mid-stream doesn't click", "[compression][stereo]")
{
    // Two different 200 Hz sines below the knee, so each mode's output is close to its input
    // (Mono: to the average). A sine of amplitude A steps by at most A 2 pi f / fs per sample;
    // a 50 ms move between two such signals adds at most their difference / 2400 per sample.
    FittedProcessor processor;
    processor.prepareToPlay(fs, 256);
    auto* p = processor.getValueTreeState().getParameter("stereoMode");
    juce::AudioBuffer<float> buffer(2, 256);
    juce::MidiBuffer midi;
    const double hz = 200.0, amplitude = 0.1;
    std::array<float, 2> last{};
    double largestJump = 0.0;

    for (long block = 0; block < 500; ++block)
    {
        if (block == 100)
            p->setValueNotifyingHost(p->convertTo0to1(2.0f)); // Linked -> Mid/Side
        if (block == 200)
            p->setValueNotifyingHost(p->convertTo0to1(3.0f)); // -> Mono
        if (block == 300)
            p->setValueNotifyingHost(p->convertTo0to1(1.0f)); // -> Dual Mono
        if (block == 400)
            p->setValueNotifyingHost(p->convertTo0to1(3.0f)); // -> Mono, from L/R directly

        for (int i = 0; i < 256; ++i)
        {
            const double t = static_cast<double>(block * 256 + i) / fs;
            buffer.setSample(0, i, static_cast<float>(amplitude * std::sin(2.0 * std::numbers::pi * hz * t)));
            buffer.setSample(1, i, static_cast<float>(0.5 * amplitude *
                                                      std::cos(2.0 * std::numbers::pi * hz * t)));
        }

        processor.processBlock(buffer, midi);

        for (int i = 0; i < 256; ++i)
            for (int ch = 0; ch < 2; ++ch)
            {
                const auto sample = buffer.getSample(ch, i);

                if (block > 10)
                    largestJump = std::max(
                        largestJump,
                        static_cast<double>(std::abs(sample - last[static_cast<std::size_t>(ch)])));

                last[static_cast<std::size_t>(ch)] = sample;
            }
    }

    CHECK(largestJump < amplitude * 2.0 * std::numbers::pi * hz / fs * 1.2 + 2.0 * amplitude / 2400.0);
}

TEST_CASE("Non-finite input never reaches the output", "[compression]")
{
    FittedProcessor processor;
    processor.prepareToPlay(fs, blockSize);
    juce::AudioBuffer<float> out;
    run(processor, 0.1,
        [](int, long n)
        {
            if (n % 97 == 0)
                return std::numeric_limits<float>::quiet_NaN();
            if (n % 89 == 0)
                return std::numeric_limits<float>::infinity();
            return sine(-6.0, 1000.0, n);
        },
        out);

    for (int ch = 0; ch < out.getNumChannels(); ++ch)
        for (int i = 0; i < blockSize; ++i)
            REQUIRE(std::isfinite(out.getSample(ch, i)));

    // And the state recovers: a clean signal afterwards is still processed normally.
    run(processor, 1.0, [](int, long n) { return sine(-60.0, 1000.0, n); }, out);
    CHECK(std::isfinite(processor.getGainReductionDb()));
}

TEST_CASE("Heat changes the tone, not the GR or the level", "[compression][heat]")
{
    const auto runWith = [](float heatPercent, float& gr)
    {
        FittedProcessor processor;
        set(processor, "threshold", -30.0f);
        set(processor, "heat", heatPercent);
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 2.0, [](int, long n) { return sine(-5.0, blockHz, n); }, out);
        gr = processor.getGainReductionDb();
        return out;
    };

    float grCool = 0.0f, grHot = 0.0f;
    const auto cool = runWith(0.0f, grCool);
    const auto hot = runWith(100.0f, grHot);
    REQUIRE(grCool > 10.0f);
    CHECK_THAT(grHot, WithinAbs(grCool, 1e-6f)); // the detector is before Heat
    CHECK_THAT(rmsDb(hot, 0), WithinAbs(rmsDb(cool, 0), 0.5));

    double difference = 0.0;

    for (int i = 0; i < blockSize; ++i)
        difference = std::max(difference, static_cast<double>(std::abs(hot.getSample(0, i) -
                                                                       cool.getSample(0, i))));

    CHECK(difference > 1.0e-4); // ...but the waveform changes
}

TEST_CASE("Level Match holds the output at the input's level; off, it does nothing",
          "[compression][levelmatch]")
{
    // Heavy compression with Gain +10 dB and Drive +6 dB: a clearly different output level.
    // With Level Match on, after a few time constants (1.5 s) the output RMS equals the input
    // RMS of a steady sine.
    const auto outputDb = [](bool matched)
    {
        FittedProcessor processor;
        set(processor, "threshold", -30.0f);
        set(processor, "gain", 10.0f);
        set(processor, "inputDrive", 6.0f);
        set(processor, "levelMatch", matched ? 1.0f : 0.0f);
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> out;
        run(processor, 12.0, [](int, long n) { return sine(-12.0, blockHz, n); }, out);
        return rmsDb(out, 0);
    };

    const double input = -12.0;
    const double unmatched = outputDb(false);
    INFO("unmatched output " << unmatched << " dBFS");
    REQUIRE(std::abs(unmatched - input) > 3.0);
    CHECK_THAT(outputDb(true), WithinAbs(input, 0.1));
}

TEST_CASE("Level Match starts at unity on the first transient, including after silence",
          "[levelmatch]")
{
    FittedProcessor processor;
    set(processor, "levelMatch", 1);
    juce::AudioBuffer<float> buffer(2, 256), empty(2, 0);
    juce::MidiBuffer midi;
    for (float os : {0.f, 1.f, 2.f, 3.f})
        for (double rate : {44100., 48000., 96000., 192000.})
            for (float mix : {0.f, 100.f})
            {
                CAPTURE(os, rate, mix);
                set(processor, "mix", mix);
                set(processor, "oversampling", os);
                processor.prepareToPlay(rate, 256);
                processor.processBlock(empty, midi);
                for (int n = 0; n < 25; ++n)
                {
                    buffer.clear();
                    processor.processBlock(buffer, midi);
                }
                for (int i = 0; i < 256; ++i)
                    for (int ch = 0; ch < 2; ++ch)
                        buffer.setSample(ch, i, 0.25f * std::cos(static_cast<float>(i) * 0.13f));
                processor.processBlock(buffer, midi);
                CHECK(buffer.getMagnitude(0, 256) < 0.30f);
                if (mix < 1.f)
                    CHECK_THAT(buffer.getSample(0, processor.getLatencySamples()),
                               WithinAbs(0.25, 1.e-6));
            }
}

TEST_CASE("Reset and bypass cannot replay stored audio", "[bypass]")
{
    juce::AudioBuffer<float> buffer(2, 256);
    juce::MidiBuffer midi;
    for (float mix : {0.f, 100.f})
        for (bool reset : {false, true})
        {
            CAPTURE(mix, reset);
            FittedProcessor processor;
            set(processor, "mix", mix);
            set(processor, "outputTrim", -12.f);
            processor.prepareToPlay(fs, 256);
            buffer.clear();
            buffer.setSample(0, 255, 0.1f);
            processor.processBlock(buffer, midi);
            if (reset)
                processor.reset();
            else
                for (int n = 0; n < 188; ++n)
                {
                    buffer.clear();
                    processor.processBlockBypassed(buffer, midi);
                }
            buffer.clear();
            processor.processBlock(buffer, midi);
            CHECK(buffer.getMagnitude(0, 256) < 1.e-6f);

            buffer.clear();
            buffer.setSample(0, 255, 0.1f);
            processor.processBlockBypassed(buffer, midi);
            processor.reset();
            buffer.clear();
            buffer.setSample(0, 0, 0.25f);
            processor.processBlockBypassed(buffer, midi);
            const int latency = processor.getLatencySamples();
            CHECK_THAT(buffer.getSample(0, latency - 1), WithinAbs(0., 1.e-7));
            CHECK_THAT(buffer.getSample(0, latency), WithinAbs(0.25, 1.e-7));
        }
}

TEST_CASE("Bypass and pending oversampling preserve the running release", "[bypass][oversampling]")
{
    juce::AudioBuffer<float> buffer(2, 256);
    juce::MidiBuffer midi;
    float reference = 0.f;
    for (int mode : {0, 1, 2})
    {
        CAPTURE(mode);
        FittedProcessor processor;
        lustreopto::test::TestPlayHead transport;
        transport.playing = true;
        processor.setPlayHead(&transport);
        set(processor, "threshold", -30);
        set(processor, "ratio", 6);
        set(processor, "release", 10);
        set(processor, "attack", 0.5f);
        processor.prepareToPlay(fs, 256);
        for (int n = 0; n < 220; ++n)
        {
            if (mode == 1 && n == 200)
                set(processor, "oversampling", 1);
            for (int i = 0; i < 256; ++i)
                for (int ch = 0; ch < 2; ++ch)
                    buffer.setSample(ch, i, (n < 200 ? 0.5f : 0.0001f) *
                                              static_cast<float>(std::cos((n * 256 + i) *
                                                                          std::numbers::pi / 24)));
            if (mode == 2 && n >= 200 && n < 219)
                processor.processBlockBypassed(buffer, midi);
            else
                processor.processBlock(buffer, midi);
        }
        if (mode == 0)
        {
            reference = processor.getGainReductionDb();
            REQUIRE(reference > 25.f);
        }
        CHECK_THAT(processor.getGainReductionDb(), WithinAbs(reference, 0.001));
        if (mode == 1)
        {
            // Stopping commits 2x at the next block and carries the envelope over: a 10 s
            // release moves well under 0.2 dB in one 5 ms block.
            REQUIRE(processor.isOversamplingPending());
            transport.playing = false;
            buffer.clear();
            processor.processBlock(buffer, midi);
            CHECK(processor.getActivePipeline() == 1);
            CHECK_THAT(processor.getGainReductionDb(), WithinAbs(reference, 0.2));
            processor.reset();
            buffer.clear();
            processor.processBlock(buffer, midi);
            CHECK_THAT(processor.getGainReductionDb(), WithinAbs(0., 1.e-6));
        }
    }
}

TEST_CASE("Returning to Linked from Dual Mono or Mid/Side centres gain within 50 ms",
          "[compression][stereo]")
{
    for (int mode : {1, 2})
    {
        CAPTURE(mode);
        FittedProcessor processor;
        set(processor, "stereoMode", static_cast<float>(mode));
        set(processor, "threshold", -30);
        set(processor, "ratio", 6);
        set(processor, "attack", 0.5f);
        set(processor, "release", 10);
        processor.prepareToPlay(fs, blockSize);
        juce::AudioBuffer<float> buffer(2, blockSize);
        run(processor, 1.0, [mode](int ch, long i)
            { return mode == 1 && ch == 1 ? 0.f : sine(-9, blockHz, i); }, buffer);
        lustreopto::dsp::GainReductionHistory::Entry entry;
        const auto& history = processor.getGainReductionHistory();
        history.readLatest(&entry, 1);
        REQUIRE(entry.grDb[0] - entry.grDb[1] > 20.f);
        set(processor, "stereoMode", 0);
        run(processor, 0.060, [](int, long i) { return sine(-40, blockHz, i); }, buffer);
        history.readLatest(&entry, 1);
        CHECK(entry.grDb[0] > 20.f);
        CHECK_THAT(entry.grDb[0], WithinAbs(entry.grDb[1], 0.01));
    }
}

TEST_CASE("Host bypass fades between processed and raw levels in both directions", "[bypass]")
{
    FittedProcessor processor;
    set(processor, "mix", 0);
    set(processor, "outputTrim", -12);
    processor.prepareToPlay(fs, 1024);
    juce::AudioBuffer<float> buffer(2, 1024);
    juce::MidiBuffer midi;
    const auto send = [&](bool bypass)
    {
        for (int ch = 0; ch < 2; ++ch)
            std::fill_n(buffer.getWritePointer(ch), 1024, 0.25f);
        if (bypass)
            processor.processBlockBypassed(buffer, midi);
        else
            processor.processBlock(buffer, midi);
    };
    send(false);
    const auto trimmed = buffer.getSample(0, 1023);
    REQUIRE(trimmed < 0.07f);
    for (bool bypass : {true, false})
    {
        send(bypass);
        CHECK_THAT(buffer.getSample(0, 0), WithinAbs(bypass ? trimmed : 0.25f, 0.001));
        CHECK_THAT(buffer.getSample(0, 479), WithinAbs((trimmed + 0.25f) / 2, 0.001));
        CHECK_THAT(buffer.getSample(0, 959), WithinAbs(bypass ? 0.25f : trimmed, 1.e-6));
    }
}
