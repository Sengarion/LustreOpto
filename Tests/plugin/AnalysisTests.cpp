// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The analysis drawer's data through the AudioProcessor (PluginProcessor.h: drawerView, the scope
// ring and the gain-reduction history). Expected values come from what the views claim to show:
// "clean" is a clean, linear twin of the circuit and "added" the circuit's output minus it, both
// taken at the circuit's output, before Mix, Output Trim and Level Match. So the added signal
// carries the plugin's harmonics, nothing leaks into it at low level, only the drive moves it, and
// the audio doesn't change when it is measured. The history holds the gain reduction the meter
// shows, per channel, every 5 ms. Tests (a)-(f) follow LustreTX's Harmonics-drawer fix notes.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "Parameters.h"
#include "PluginProcessor.h"
#include "FittedProcessor.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <memory>
#include <numbers>
#include <vector>

using Catch::Matchers::WithinAbs;
namespace params = lustreopto::params;

namespace
{
constexpr double fs = 48000.0;
constexpr int blockSize = 512;
using View = LustreOptoAudioProcessor::DrawerView;

void set(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    REQUIRE(p != nullptr);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

/** A processor with the given main layout and settings, prepared at `rate` (settings before
    prepareToPlay, so nothing ramps). */
std::unique_ptr<LustreOptoAudioProcessor>
makeProcessor(double rate, const std::vector<std::pair<const char*, float>>& settings,
              bool mono = false)
{
    auto processor = std::make_unique<FittedProcessor>();

    if (mono)
    {
        juce::AudioProcessor::BusesLayout layout;
        layout.inputBuses.add(juce::AudioChannelSet::mono());
        layout.inputBuses.add(juce::AudioChannelSet::disabled());
        layout.outputBuses.add(juce::AudioChannelSet::mono());
        REQUIRE(processor->setBusesLayout(layout));
    }

    for (const auto& [id, value] : settings)
        set(*processor, id, value);

    processor->prepareToPlay(rate, blockSize);
    return processor;
}

/** `seconds` of source(n, channel) through the processor, from sample `start`; returns the output
    summed to mono (the scope's own mono sum), one value per sample. */
std::vector<float> run(LustreOptoAudioProcessor& processor, double rate, double seconds,
                       const std::function<double(long, int)>& source, long start = 0,
                       bool bypassed = false)
{
    const int channels = processor.getMainBusNumInputChannels();
    juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
    juce::MidiBuffer midi;
    std::vector<float> output;
    long n = start;

    for (long done = 0; done < std::lround(seconds * rate); done += blockSize)
    {
        buffer.clear();

        for (int i = 0; i < blockSize; ++i)
            for (int ch = 0; ch < channels; ++ch)
                buffer.setSample(ch, i, static_cast<float>(source(n + i, ch)));

        n += blockSize;

        if (bypassed)
            processor.processBlockBypassed(buffer, midi);
        else
            processor.processBlock(buffer, midi);

        for (int i = 0; i < blockSize; ++i)
        {
            float sum = 0.0f;

            for (int ch = 0; ch < channels; ++ch)
                sum += buffer.getSample(ch, i);

            output.push_back(sum / static_cast<float>(channels));
        }
    }

    return output;
}

double sine(long n, double hz, double amplitude, double rate = fs)
{
    return amplitude * std::sin(2.0 * std::numbers::pi * hz * static_cast<double>(n) / rate);
}

/** Hann-windowed amplitude of hz in x (a sine of amplitude A reads A). */
std::complex<double> component(const std::vector<float>& x, double hz, double rate = fs)
{
    std::complex<double> sum{};
    const auto size = static_cast<double>(x.size());

    for (std::size_t n = 0; n < x.size(); ++n)
    {
        const double w =
            0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * static_cast<double>(n) / size);
        sum += static_cast<double>(x[n]) * w *
               std::polar(1.0, -2.0 * std::numbers::pi * hz * static_cast<double>(n) / rate);
    }

    return 4.0 * sum / size;
}

double rms(const std::vector<float>& x)
{
    double sum = 0.0;

    for (const float v : x)
        sum += static_cast<double>(v) * static_cast<double>(v);

    return std::sqrt(sum / static_cast<double>(x.size()));
}

double toDb(double ratio)
{
    return 20.0 * std::log10(ratio);
}

struct Scope
{
    std::vector<float> clean, added;

    /** clean + added: what the circuit put out. */
    std::vector<float> circuit() const
    {
        std::vector<float> sum(clean.size());

        for (std::size_t i = 0; i < sum.size(); ++i)
            sum[i] = clean[i] + added[i];

        return sum;
    }
};

Scope latest(const LustreOptoAudioProcessor& processor, int n)
{
    Scope s{std::vector<float>(static_cast<std::size_t>(n)),
            std::vector<float>(static_cast<std::size_t>(n))};
    REQUIRE(processor.getScope().readLatest(s.clean.data(), s.added.data(), n) == n);
    return s;
}

std::vector<float> lastOf(const std::vector<float>& x, std::size_t n)
{
    return {x.end() - static_cast<std::ptrdiff_t>(n), x.end()};
}

float largestDifference(const std::vector<float>& a, const std::vector<float>& b)
{
    float d = 0.0f;

    for (std::size_t i = 0; i < a.size(); ++i)
        d = std::max(d, std::abs(a[i] - b[i]));

    return d;
}

/** The most samples, up to 32768, that hold a whole number of 50 Hz periods (at 44.1, 48 and
    96 kHz a period is a whole number of samples). The Hann window then puts every harmonic on a
    bin and the fundamental leaks nothing into them; over 34.13 periods its sidelobes put about
    -100 dB of the fundamental on H2, which a clean curve must not be blamed for. */
int wholePeriods(double rate)
{
    const int period = static_cast<int>(std::lround(rate / 50.0));
    return period * (32768 / period);
}

/** Hard drive, no gain reduction: Drive +24 dB saturates the input transformer at 50 Hz while the
    detector, which hears Drive divided back out, stays far below the highest threshold. */
const std::vector<std::pair<const char*, float>> drivenNoGr{{params::threshold, 20.0f},
                                                            {params::inputDrive, 24.0f}};

/** Checks that harmonics 2, 3 and 5 of 50 Hz in `added`, relative to the circuit's fundamental,
    are the plugin output's own to 0.1 dB, and that `clean` has none. */
void checkHarmonics(const Scope& s, const std::vector<float>& output, double rate)
{
    const auto circuit = s.circuit();
    const double h1Circuit = std::abs(component(circuit, 50.0, rate));
    const double h1Output = std::abs(component(output, 50.0, rate));

    for (const int k : {2, 3, 5})
    {
        const double added = std::abs(component(s.added, 50.0 * k, rate)) / h1Circuit;
        const double real = std::abs(component(output, 50.0 * k, rate)) / h1Output;
        const double clean = std::abs(component(s.clean, 50.0 * k, rate)) / h1Circuit;
        INFO("H" << k << ": added " << toDb(added) << " dB, plugin output " << toDb(real)
                 << " dB, clean " << toDb(clean) << " dB re H1");
        CHECK_THAT(toDb(added), WithinAbs(toDb(real), 0.1));
        CHECK(clean < 1.0e-6); // below -120 dB
    }

    CHECK(std::abs(component(output, 150.0, rate)) > 1.0e-3 * h1Output); // it does saturate
}
} // namespace

TEST_CASE("Harmonics (a): a quiet signal leaks nothing into the added curve")
{
    // At -80 dBFS every stage is linear far beyond what float shows: the transformers' H3 goes
    // with the square of the level, and the ECC83 stays on one plate-table segment.
    auto processor = makeProcessor(fs, {});
    processor->drawerView.store(static_cast<int>(View::Harmonics));
    run(*processor, fs, 1.0, [](long n, int) { return sine(n, 1000.0, 1.0e-4); });
    const auto s = latest(*processor, 16384);
    INFO("added " << toDb(rms(s.added) / rms(s.clean)) << " dB re clean");
    REQUIRE(rms(s.clean) > 1.0e-5);
    CHECK(rms(s.added) < 1.0e-6 * rms(s.clean));
}

TEST_CASE("Harmonics (b): the added harmonics are the plugin's own; clean has none")
{
    auto processor = makeProcessor(fs, drivenNoGr);
    processor->drawerView.store(static_cast<int>(View::Harmonics));
    const auto output = run(*processor, fs, 1.5, [](long n, int) { return sine(n, 50.0, 0.1); });
    REQUIRE(processor->getGainReductionDb() < 0.01f);
    const int n = wholePeriods(fs);
    checkHarmonics(latest(*processor, n), lastOf(output, static_cast<std::size_t>(n)), fs);
}

TEST_CASE("Harmonics (c): Mix, Output Trim and Level Match leave both curves exactly alone")
{
    // They only change level or blend after the circuit. The programme compresses (the default
    // threshold) and saturates (Drive +12 dB), so GR, Gain and Heat are in the picture.
    const auto programme = [](long n, int ch)
    { return sine(n, 100.0, 0.3) + sine(n, 1000.0, ch == 0 ? 0.1 : 0.05); };
    const auto scopeWith = [&](std::vector<std::pair<const char*, float>> settings)
    {
        settings.emplace_back(params::inputDrive, 12.0f);
        settings.emplace_back(params::heat, 50.0f);
        auto processor = makeProcessor(fs, settings);
        processor->drawerView.store(static_cast<int>(View::Harmonics));
        run(*processor, fs, 1.0, programme);
        return latest(*processor, 16384);
    };

    const auto reference = scopeWith({});
    REQUIRE(rms(reference.added) > 1.0e-4 * rms(reference.clean));

    for (const auto& settings : std::vector<std::vector<std::pair<const char*, float>>>{
             {{params::mix, 0.0f}},
             {{params::outputTrim, 12.0f}},
             {{params::outputTrim, -12.0f}},
             {{params::levelMatch, static_cast<float>(params::LevelMatch::On)}}})
    {
        INFO(settings[0].first << " = " << settings[0].second);
        const auto s = scopeWith(settings);
        CHECK_THAT(largestDifference(s.clean, reference.clean), WithinAbs(0.0, 0.0));
        CHECK_THAT(largestDifference(s.added, reference.added), WithinAbs(0.0, 0.0));
    }
}

TEST_CASE("Harmonics (d): Drive +12 dB lifts clean by 12 dB and added by far more")
{
    // No gain reduction (highest threshold), so the circuit is linear in level except for its
    // saturation: the clean twin follows Drive exactly, and the added signal grows faster than
    // the level (a level-only change, like Output Trim, would lift it by exactly 12 dB). Not
    // necessarily +24 dB or more: the ECC83's plate table is linearly interpolated, so near rest
    // its distortion comes from the table's kinks and grows about as fast as the level; the
    // input transformer's cubic core (+36 dB per +12 dB) takes over only at higher drive.
    const auto measure = [](float driveDb)
    {
        auto processor =
            makeProcessor(fs, {{params::threshold, 20.0f}, {params::inputDrive, driveDb}});
        processor->drawerView.store(static_cast<int>(View::Harmonics));
        run(*processor, fs, 1.0, [](long n, int) { return sine(n, 100.0, 0.05); });
        REQUIRE(processor->getGainReductionDb() < 0.01f);
        return latest(*processor, 16384);
    };

    const auto low = measure(0.0f), high = measure(12.0f);
    const double cleanRise = toDb(rms(high.clean) / rms(low.clean));
    const double addedRise = toDb(rms(high.added) / rms(low.added));
    INFO("clean +" << cleanRise << " dB, added +" << addedRise << " dB");
    CHECK_THAT(cleanRise, WithinAbs(12.0, 0.05));
    CHECK(addedRise > cleanRise + 3.0);
}

TEST_CASE("Harmonics (e): right after an oversampling switch, mono or stereo, at 44.1/48/96 kHz")
{
    const double rate = GENERATE(44100.0, 48000.0, 96000.0);
    const bool mono = GENERATE(false, true);
    INFO(rate << " Hz, " << (mono ? "mono" : "stereo"));

    auto processor = makeProcessor(rate, drivenNoGr, mono);
    processor->drawerView.store(static_cast<int>(View::Harmonics));
    const auto source = [rate](long n, int) { return sine(n, 50.0, 0.1, rate); };
    run(*processor, rate, 0.5, source);

    // Reactivate at 2x while the drawer remains open.
    set(*processor, params::oversampling, 1.0f);
    processor->releaseResources();
    processor->prepareToPlay(rate, blockSize);
    const auto start = std::lround(0.5 * rate / blockSize) * blockSize;
    const auto output = run(*processor, rate, 1.0, source, start);
    REQUIRE(processor->getActivePipeline() == 1);
    const int n = wholePeriods(rate);
    checkHarmonics(latest(*processor, n), lastOf(output, static_cast<std::size_t>(n)), rate);
}

TEST_CASE("Harmonics (f): the audio is bit-identical with the analysis on and off")
{
    const auto programme = [](long n, int ch)
    { return sine(n, 80.0, 0.4) + sine(n, 2500.0, ch == 0 ? 0.1 : 0.2); };
    const auto play = [&](View view)
    {
        auto processor = makeProcessor(fs, {{params::inputDrive, 12.0f}, {params::heat, 50.0f}});
        processor->drawerView.store(static_cast<int>(view));
        return run(*processor, fs, 1.0, programme);
    };

    const auto off = play(View::Closed), on = play(View::Harmonics);
    REQUIRE(rms(off) > 0.01);
    CHECK_THAT(largestDifference(on, off), WithinAbs(0.0, 0.0));
}

TEST_CASE("Harmonics: closed (or on Gain Reduction), nothing is recorded")
{
    auto processor = makeProcessor(fs, {{params::inputDrive, 24.0f}});
    processor->drawerView.store(static_cast<int>(View::GainReduction));
    run(*processor, fs, 0.5, [](long n, int) { return sine(n, 50.0, 0.3); });
    const auto s = latest(*processor, 8192);

    for (std::size_t i = 0; i < s.clean.size(); ++i)
        REQUIRE((s.clean[i] == 0.0f && s.added[i] == 0.0f));
}

TEST_CASE("Gain reduction history: the meter's GR per channel, every 5 ms")
{
    // Dual Mono with the right channel silent: only the left compresses.
    auto owner = makeProcessor(
        fs, {{params::threshold, -20.0f},
             {params::stereoMode, static_cast<float>(params::StereoMode::DualMono)}});
    auto& processor = *owner;
    const auto& history = processor.getGainReductionHistory();
    constexpr double amplitude = 0.5;
    run(processor, fs, 2.0,
        [](long n, int ch) { return ch == 0 ? sine(n, 1000.0, amplitude) : 0.0; });

    // 2 s of whole blocks, in segments of 240 samples.
    const long samples = std::lround(2.0 * fs / blockSize) * blockSize;
    CHECK(history.getWritten() == samples / 240);

    lustreopto::dsp::GainReductionHistory::Entry entry;
    REQUIRE(history.readLatest(&entry, 1) == 1);
    const double meter = processor.getGainReductionDb();
    INFO("history " << entry.grDb[0] << " dB, meter " << meter << " dB");
    REQUIRE(meter > 3.0);
    CHECK_THAT(entry.grDb[0], WithinAbs(meter, 0.5));
    CHECK_THAT(entry.grDb[1], WithinAbs(0.0, 0.0));
    CHECK_THAT(entry.inputPeak, WithinAbs(amplitude, 0.01));

    SECTION("Bypassed, it keeps scrolling with no gain reduction")
    {
        const auto before = history.getWritten();
        run(processor, fs, 0.5, [](long n, int) { return sine(n, 1000.0, amplitude); }, 0, true);
        CHECK(history.getWritten() > before + 90);
        REQUIRE(history.readLatest(&entry, 1) == 1);
        CHECK_THAT(entry.grDb[0], WithinAbs(0.0, 0.0));
        CHECK_THAT(entry.inputPeak, WithinAbs(amplitude, 0.01));
    }
}
