// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// What the editor's analysis drawer reads from the audio thread. No JUCE in Source/dsp/.
//
// Both rings have a fixed size, allocated on construction (never on the audio thread). The audio
// thread writes the values (relaxed atomics) and then publishes its write position (release); the
// editor reads the position (acquire) and copies the newest values. They are for display only: a
// read that overlaps a write at the ring's edge may mix old and new values there, never torn ones.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <vector>

namespace lustreopto::dsp
{
/** The Harmonics drawer's samples, mono, at the base rate: the clean signal (the circuit's clean
    twin) and the residual (what the nonlinear stages add, AudioPath::setAnalysis). */
class ScopeRing
{
public:
    static constexpr int size = 1 << 16;

    ScopeRing() : clean(size), added(size) {}

    /** Audio thread: one sample pair. Visible to readers after publish(). */
    void push(float cleanSample, float add) noexcept
    {
        clean[static_cast<std::size_t>(position)].store(cleanSample, std::memory_order_relaxed);
        added[static_cast<std::size_t>(position)].store(add, std::memory_order_relaxed);
        position = (position + 1) & (size - 1);
    }

    void publish() noexcept { published.store(position, std::memory_order_release); }

    /** Audio thread, while nothing reads: silence. */
    void clear() noexcept
    {
        for (std::size_t i = 0; i < static_cast<std::size_t>(size); ++i)
        {
            clean[i].store(0.0f, std::memory_order_relaxed);
            added[i].store(0.0f, std::memory_order_relaxed);
        }

        publish();
    }

    /** Any thread: the newest n samples of both, oldest first. Returns n, or 0 if n is out of
        range. */
    int readLatest(float* cleanOut, float* add, int n) const noexcept
    {
        if (n <= 0 || n > size)
            return 0;

        const int end = published.load(std::memory_order_acquire);

        for (int i = 0; i < n; ++i)
        {
            const auto j = static_cast<std::size_t>((end - n + i + size) & (size - 1));
            cleanOut[i] = clean[j].load(std::memory_order_relaxed);
            add[i] = added[j].load(std::memory_order_relaxed);
        }

        return n;
    }

private:
    std::vector<std::atomic<float>> clean, added;
    std::atomic<int> published{0};
    int position = 0; ///< audio thread only
};

/** The Gain Reduction drawer's history: per segment of about segmentSeconds, the largest gain
    reduction of each compressor channel and the input's peak. */
class GainReductionHistory
{
public:
    static constexpr int size = 4096; ///< 20 s of segments
    static constexpr double segmentSeconds = 0.005;

    struct Entry
    {
        float grDb[2]{};       ///< >= 0
        float inputPeak = 0.0f; ///< linear, full scale = 1
    };

    GainReductionHistory() : grDb0(size), grDb1(size), peak(size) {}

    /** Message thread (prepareToPlay): the segment length at this rate; clears the history. */
    void prepare(double sampleRate) noexcept
    {
        segmentLength = std::max(1, static_cast<int>(std::lround(segmentSeconds * sampleRate)));
        actualSegmentSeconds.store(static_cast<double>(segmentLength) / sampleRate,
                                   std::memory_order_relaxed);

        for (std::size_t i = 0; i < static_cast<std::size_t>(size); ++i)
        {
            grDb0[i].store(0.0f, std::memory_order_relaxed);
            grDb1[i].store(0.0f, std::memory_order_relaxed);
            peak[i].store(0.0f, std::memory_order_relaxed);
        }

        position = 0;
        count = 0;
        minGain[0] = minGain[1] = 1.0;
        maxPeak = 0.0;
        published.store(0, std::memory_order_release);
        written.store(0, std::memory_order_release);
    }

    /** Audio thread, per base-rate sample: the two channels' opto gains (linear, <= 1) and the
        input's peak magnitude. A segment is stored when it is complete. */
    void push(double gain0, double gain1, double inputMagnitude) noexcept
    {
        minGain[0] = std::min(minGain[0], gain0);
        minGain[1] = std::min(minGain[1], gain1);
        maxPeak = std::max(maxPeak, inputMagnitude);

        if (++count < segmentLength)
            return;

        const auto j = static_cast<std::size_t>(position);
        grDb0[j].store(toGrDb(minGain[0]), std::memory_order_relaxed);
        grDb1[j].store(toGrDb(minGain[1]), std::memory_order_relaxed);
        peak[j].store(static_cast<float>(maxPeak), std::memory_order_relaxed);
        position = (position + 1) & (size - 1);
        count = 0;
        minGain[0] = minGain[1] = 1.0;
        maxPeak = 0.0;
        written.store(written.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }

    /** Audio thread, once per block: makes the stored segments visible. */
    void publish() noexcept { published.store(position, std::memory_order_release); }

    /** Any thread: the newest n segments, oldest first. Returns n, or 0 if n is out of range. */
    int readLatest(Entry* out, int n) const noexcept
    {
        if (n <= 0 || n > size)
            return 0;

        const int end = published.load(std::memory_order_acquire);

        for (int i = 0; i < n; ++i)
        {
            const auto j = static_cast<std::size_t>((end - n + i + size) & (size - 1));
            out[i].grDb[0] = grDb0[j].load(std::memory_order_relaxed);
            out[i].grDb[1] = grDb1[j].load(std::memory_order_relaxed);
            out[i].inputPeak = peak[j].load(std::memory_order_relaxed);
        }

        return n;
    }

    /** Segments stored since prepare() (for tests and to see whether audio runs). */
    long long getWritten() const noexcept { return written.load(std::memory_order_relaxed); }

    /** The segment length in seconds at the prepared rate (a whole number of samples). */
    double getSegmentSeconds() const noexcept
    {
        return actualSegmentSeconds.load(std::memory_order_relaxed);
    }

private:
    static float toGrDb(double gain) noexcept
    {
        return gain >= 1.0 ? 0.0f
                           : static_cast<float>(-20.0 * std::log10(std::max(gain, 1.0e-6)));
    }

    std::vector<std::atomic<float>> grDb0, grDb1, peak;
    std::atomic<int> published{0};
    std::atomic<long long> written{0};
    std::atomic<double> actualSegmentSeconds{segmentSeconds};

    // Audio thread only.
    int position = 0;
    int count = 0;
    int segmentLength = 240;
    std::array<double, 2> minGain{1.0, 1.0};
    double maxPeak = 0.0;
};
} // namespace lustreopto::dsp
