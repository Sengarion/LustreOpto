// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Phase 6: aliasing through the whole plugin (docs/RESEARCH_AND_PLAN.md §5), at 48 kHz for each
// oversampling choice. Prints the report (run LustreOptoTests "[aliasing]") and checks the
// targets.
//
// Method: steady tones sit exactly on FFT bins (65536 points, rectangular window, whole periods),
// on odd bins, so every aliased product |k f - m fs| lands on its own bin, never on a harmonic.
// "Non-harmonic" is all the power in 20 Hz...20 kHz outside the tone's legitimate products
// (harmonics, or for two tones their intermodulation), so it counts aliasing plus the noise
// floor: an upper bound on the aliasing.
//
// Targets (plan §5): static tests < -90 dBFS at 4x; under compression and on transients, 2x
// better than Off.

#include <catch2/catch_test_macros.hpp>

#include "Parameters.h"
#include "PluginProcessor.h"
#include "FittedProcessor.h"

#include <juce_dsp/juce_dsp.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <set>
#include <vector>

namespace params = lustreopto::params;

namespace
{
constexpr double fs = 48000.0;
constexpr int blockSize = 512;
constexpr int fftOrder = 16;
constexpr int fftSize = 1 << fftOrder;
constexpr double binHz = fs / fftSize;
const char* const factorNames[] = {"Off", "2x", "4x", "8x"};

void set(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    REQUIRE(p != nullptr);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

/** The nearest odd bin to hz. */
long oddBin(double hz)
{
    const long b = std::lround(hz / binHz);
    return b % 2 == 1 ? b : b + 1;
}

double bin2hz(long b)
{
    return static_cast<double>(b) * binHz;
}

/** Runs settle + fftSize samples of x(n) through a configured processor; returns channel 0 of
    the last fftSize samples. */
std::vector<float> render(const std::function<void(LustreOptoAudioProcessor&)>& configure,
                          int oversampling, double settleSeconds,
                          const std::function<double(long)>& x, float* grOut = nullptr)
{
    FittedProcessor processor;
    configure(processor);
    set(processor, params::oversampling, static_cast<float>(oversampling));
    processor.prepareToPlay(fs, blockSize);

    const long settle = std::lround(settleSeconds * fs / blockSize) * blockSize;
    const long total = settle + fftSize;
    juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
    juce::MidiBuffer midi;
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(fftSize));

    for (long start = 0; start < total; start += blockSize)
    {
        buffer.clear();

        for (int i = 0; i < blockSize; ++i)
        {
            const auto v = static_cast<float>(x(start + i));
            buffer.setSample(0, i, v);
            buffer.setSample(1, i, v);
        }

        processor.processBlock(buffer, midi);

        if (start >= settle)
            for (int i = 0; i < blockSize; ++i)
                out.push_back(buffer.getSample(0, i));
    }

    if (grOut != nullptr)
        *grOut = processor.getGainReductionDb();

    return out;
}

/** Amplitude spectrum (peak units) of a block, with an optional Hann window (then corrected for
    its coherent gain of 1/2). */
std::vector<double> spectrum(const std::vector<float>& x, bool hann)
{
    const auto n = static_cast<int>(x.size());
    int order = 0;

    while ((1 << order) < n)
        ++order;

    juce::dsp::FFT fft(order);
    std::vector<float> data(static_cast<std::size_t>(2 << order), 0.0f);

    for (int i = 0; i < n; ++i)
    {
        const double w =
            hann ? 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / static_cast<double>(n)) : 1.0;
        data[static_cast<std::size_t>(i)] = static_cast<float>(x[static_cast<std::size_t>(i)] * w);
    }

    fft.performFrequencyOnlyForwardTransform(data.data());
    std::vector<double> amplitude(static_cast<std::size_t>(n / 2));
    const double scale = (hann ? 4.0 : 2.0) / n;

    for (std::size_t b = 0; b < amplitude.size(); ++b)
        amplitude[b] = static_cast<double>(data[b]) * scale;

    return amplitude;
}

double db(double amplitude)
{
    return 20.0 * std::log10(std::max(amplitude, 1e-20));
}

struct Leftover
{
    double totalDb;    ///< all non-harmonic power in 20 Hz...20 kHz, dBFS (sine peak 1 = 0 dBFS)
    double worstDb;    ///< the strongest single non-harmonic bin
    double worstHz;
};

/** Non-harmonic power of an exact-bin spectrum, `legit` being the allowed bins. */
Leftover leftover(const std::vector<double>& amplitude, const std::set<long>& legit)
{
    Leftover result{-400.0, -400.0, 0.0};
    double power = 0.0;
    const long low = std::lround(20.0 / binHz);
    const long high = std::lround(20000.0 / binHz);

    for (long b = low; b <= high; ++b)
    {
        if (legit.count(b) != 0)
            continue;

        const double a = amplitude[static_cast<std::size_t>(b)];
        power += a * a;

        if (db(a) > result.worstDb)
        {
            result.worstDb = db(a);
            result.worstHz = bin2hz(b);
        }
    }

    result.totalDb = 10.0 * std::log10(std::max(power, 1e-40));
    return result;
}

/** Harmonics of bin b below Nyquist. */
std::set<long> harmonicsOf(long b)
{
    std::set<long> bins;

    for (long k = 1; k * b < fftSize / 2; ++k)
        bins.insert(k * b);

    return bins;
}
} // namespace

TEST_CASE("Aliasing report: static tones, Drive 0 / +12 / +24 dB, no compression",
          "[aliasing]")
{
    // Input at 0 VU (-18 dBFS); Output Trim takes Drive's level back out so every row ends near
    // the same output level. Threshold at the top: no GR (the detector ignores Drive).
    std::printf("\nStatic tones, -18 dBFS in, no GR. Non-harmonic power in 20 Hz-20 kHz, dBFS "
                "(total / worst bin @ Hz)\n");
    std::printf("%6s %6s | %-28s %-28s %-28s %-28s\n", "drive", "tone", "Off", "2x", "4x", "8x");
    double worstAt4x = -400.0;

    for (const float drive : {0.0f, 12.0f, 24.0f})
        for (const double hz : {1000.0, 2000.0, 5000.0, 8000.0, 12000.0, 16000.0, 19000.0})
        {
            const long b = oddBin(hz);
            const double f = bin2hz(b);
            std::printf("%+5.0f  %6.0f |", static_cast<double>(drive), f);

            for (int os = 0; os < 4; ++os)
            {
                const auto out = render(
                    [drive](LustreOptoAudioProcessor& p)
                    {
                        set(p, params::threshold, 20.0f);
                        set(p, params::inputDrive, drive);
                        set(p, params::outputTrim, -drive);
                    },
                    os, 1.0,
                    [f](long n)
                    {
                        return std::sqrt(2.0) * std::pow(10.0, -18.0 / 20.0) *
                               std::sin(2.0 * std::numbers::pi * f * static_cast<double>(n) / fs);
                    });
                const auto left = leftover(spectrum(out, false), harmonicsOf(b));
                std::printf(" %7.1f / %6.1f @ %6.0f    ", left.totalDb, left.worstDb, left.worstHz);

                if (os == 2)
                    worstAt4x = std::max(worstAt4x, left.totalDb);
            }

            std::printf("\n");
        }

    std::printf("Worst at 4x: %.1f dBFS (target < -90)\n", worstAt4x);
    CHECK(worstAt4x < -90.0);
}

TEST_CASE("Aliasing report: under compression, FIXED, 60 Hz + 9 kHz, about 15 dB GR",
          "[aliasing]")
{
    // The two tones fall on odd bins. Legitimate products: k1 f1 + k2 f2 for |k1| <= 400,
    // |k2| <= 6, inside 0...Nyquist (the 60 Hz gain ripple puts sidebands around 9 kHz and its
    // harmonics). Everything else in 20 Hz...20 kHz counts.
    const long b1 = oddBin(60.0);
    const long b2 = oddBin(9000.0);
    std::set<long> legit;

    for (long k1 = -400; k1 <= 400; ++k1)
        for (long k2 = -6; k2 <= 6; ++k2)
        {
            const long b = k1 * b1 + k2 * b2;

            if (b > 0 && b < fftSize / 2)
                legit.insert(b);
        }

    std::printf("\nFIXED, -14 dBFS 60 Hz + -20 dBFS 9 kHz, threshold -9 dBu, ratio 10. "
                "Non-harmonic power, dBFS (total / worst bin @ Hz)\n");
    double off = 0.0, twice = 0.0;

    for (int os = 0; os < 4; ++os)
    {
        float gr = 0.0f;
        const auto out = render(
            [](LustreOptoAudioProcessor& p)
            {
                set(p, params::timing, static_cast<float>(params::Timing::Fixed));
                set(p, params::threshold, -9.0f);
                set(p, params::ratio, 10.0f);
            },
            os, 2.0,
            [&](long n)
            {
                const double t = static_cast<double>(n) / fs;
                return std::sqrt(2.0) *
                       (std::pow(10.0, -14.0 / 20.0) *
                            std::sin(2.0 * std::numbers::pi * bin2hz(b1) * t) +
                        std::pow(10.0, -20.0 / 20.0) *
                            std::sin(2.0 * std::numbers::pi * bin2hz(b2) * t));
            },
            &gr);
        const auto left = leftover(spectrum(out, false), legit);
        std::printf("  %-3s  GR %4.1f dB: %7.1f / %6.1f @ %6.0f\n", factorNames[os],
                    static_cast<double>(gr), left.totalDb, left.worstDb, left.worstHz);
        if (os == 0)
            off = left.totalDb;
        else if (os == 1)
            twice = left.totalDb;
    }

    CHECK(twice < off);
}

TEST_CASE("Aliasing report: 10 kHz burst into a slow attack", "[aliasing]")
{
    // A -6 dBFS 10 kHz burst (5 ms raised-cosine onset) from silence, Attack marked 300 ms, so
    // the onset hits the tubes before the opto closes. The first 42.7 ms of the burst
    // (2048 samples, Hann). Legitimate: 10 kHz +-2 kHz (the GR's AM) and 20 kHz +-2 kHz (H2).
    // Below 200 Hz is excluded too: the tubes' DC shift at the onset is real, not aliasing.
    std::printf("\n10 kHz burst, -6 dBFS, threshold -20 dBu, Attack 300 ms. Non-harmonic "
                "energy relative to the tone, dB\n");
    double off = 0.0, twice = 0.0;

    for (int os = 0; os < 4; ++os)
    {
        FittedProcessor processor;
        set(processor, params::timing, static_cast<float>(params::Timing::Manual));
        set(processor, params::attack, 300.0f);
        set(processor, params::threshold, -20.0f);
        set(processor, params::oversampling, static_cast<float>(os));
        processor.prepareToPlay(fs, blockSize);

        const long onset = 24000;
        const int length = 2048;
        const int latency = processor.getLatencySamples();
        juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
        juce::MidiBuffer midi;
        std::vector<float> all;

        for (long start = 0; start < onset + length + latency + blockSize; start += blockSize)
        {
            buffer.clear();

            for (int i = 0; i < blockSize; ++i)
            {
                const long n = start + i;
                double x = 0.0;

                if (n >= onset)
                {
                    const double t = static_cast<double>(n - onset) / fs;
                    const double ramp =
                        t < 0.005 ? 0.5 - 0.5 * std::cos(std::numbers::pi * t / 0.005) : 1.0;
                    x = ramp * std::sqrt(2.0) * std::pow(10.0, -6.0 / 20.0) *
                        std::sin(2.0 * std::numbers::pi * 10000.0 * t);
                }

                buffer.setSample(0, i, static_cast<float>(x));
                buffer.setSample(1, i, static_cast<float>(x));
            }

            processor.processBlock(buffer, midi);

            for (int i = 0; i < blockSize; ++i)
                all.push_back(buffer.getSample(0, i));
        }

        const std::vector<float> window(all.begin() + onset + latency,
                                        all.begin() + onset + latency + length);
        const auto amplitude = spectrum(window, true);
        const double bin = fs / length;
        double tone = 0.0, other = 0.0;

        for (std::size_t b = 1; b < amplitude.size(); ++b)
        {
            const double hz = static_cast<double>(b) * bin;
            const double p = amplitude[b] * amplitude[b];

            if (std::abs(hz - 10000.0) <= 2000.0)
                tone += p;
            else if (hz >= 200.0 && hz <= 20000.0 && std::abs(hz - 20000.0) > 2000.0)
                other += p;
        }

        const double rel = 10.0 * std::log10(std::max(other, 1e-40) / tone);
        std::printf("  %-3s  %7.1f dB\n", factorNames[os], rel);

        if (os == 0)
            off = rel;
        else if (os == 1)
            twice = rel;
    }

    CHECK(twice < off);
}
