// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// The oversampler (DECISIONS 2026-12-23, performance): the same cascade of half-band FIR stages as
// juce::dsp::Oversampling (equiripple, integer latency) with the same coefficients, so the same
// response and latency; samples differ from JUCE's by rounding only. JUCE computes one output sample
// at a time and shifts its whole history for each; here the history stays in place and 16 output
// samples are computed together. No JUCE in Source/dsp/: the coefficients come from the plugin
// (Oversampling.h).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

namespace lustreopto::dsp
{
/** One direction of a 2x half-band stage. The filter has an odd length N = 4 m + 3; every second
    tap is 0 except the middle one, so one phase is a symmetric FIR of (N + 1) / 2 taps and the
    other a delay. */
class HalfBandFilter
{
public:
    /** All N taps of the filter. maxInput: the most samples per channel at the lower rate. */
    void prepare(const std::vector<float>& taps, int maxInput)
    {
        const auto n = taps.size();
        numTaps = (n + 1) / 2;
        half.clear();

        for (std::size_t k = 0; k < n / 2; k += 2)
            half.push_back(taps[k]);

        middle = taps[n / 2];

        for (auto& h : history)
            h.assign(numTaps - 1 + static_cast<std::size_t>(maxInput), 0.0f);

        for (auto& d : odd)
            d.assign(numTaps / 2 + static_cast<std::size_t>(maxInput), 0.0f);
    }

    void reset() noexcept
    {
        for (auto* lines : {&history, &odd})
            for (auto& line : *lines)
                std::fill(line.begin(), line.end(), 0.0f);
    }

    /** n samples in, 2 n out. */
    void up(int channel, const float* in, float* out, int n) noexcept
    {
        const auto count = static_cast<std::size_t>(n);
        float* line = history[static_cast<std::size_t>(channel)].data();
        float* fresh = line + numTaps - 1;

        for (std::size_t i = 0; i < count; ++i)
            fresh[i] = 2.0f * in[i];

        const float* centre = line + numTaps / 2;

        convolve(line, count,
                 [&](std::size_t i, const float* y, std::size_t width)
                 {
                     for (std::size_t j = 0; j < width; ++j)
                     {
                         out[2 * (i + j)] = y[j];
                         out[2 * (i + j) + 1] = centre[i + j] * middle;
                     }
                 });
        keepTail(line, count, numTaps - 1);
    }

    /** 2 n samples in, n out. */
    void down(int channel, const float* in, float* out, int n) noexcept
    {
        const auto count = static_cast<std::size_t>(n);
        float* line = history[static_cast<std::size_t>(channel)].data();
        float* delayed = odd[static_cast<std::size_t>(channel)].data();
        float* fresh = line + numTaps - 1;
        float* freshOdd = delayed + numTaps / 2;

        for (std::size_t i = 0; i < count; ++i)
        {
            fresh[i] = in[2 * i];
            freshOdd[i] = in[2 * i + 1];
        }

        convolve(line, count,
                 [&](std::size_t i, const float* y, std::size_t width)
                 {
                     for (std::size_t j = 0; j < width; ++j)
                         out[i + j] = y[j] + delayed[i + j] * middle;
                 });
        keepTail(line, count, numTaps - 1);
        keepTail(delayed, count, numTaps / 2);
    }

private:
    static constexpr std::size_t lanes = 4, batch = 16;
    using Lanes = float __attribute__((vector_size(16)));

    static Lanes load(const float* p) noexcept
    {
        Lanes v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    /** The symmetric FIR for `count` consecutive outputs, 16 at a time. Each output is summed from
        the outer taps inwards, so it doesn't depend on where the block starts. */
    template <typename Store>
    void convolve(const float* line, std::size_t count, Store&& store) const noexcept
    {
        std::size_t i = 0;

        for (; i + batch <= count; i += batch)
        {
            alignas(Lanes) std::array<Lanes, batch / lanes> sum{}; // see Pair.h
            const float* first = line + i;
            const float* last = line + i + numTaps - 1;

            for (std::size_t k = 0; k < half.size(); ++k)
            {
                const float tap = half[k];
                sum[0] += (load(first + k) + load(last - k)) * tap;
                sum[1] += (load(first + k + 4) + load(last - k + 4)) * tap;
                sum[2] += (load(first + k + 8) + load(last - k + 8)) * tap;
                sum[3] += (load(first + k + 12) + load(last - k + 12)) * tap;
            }

            alignas(16) std::array<float, batch> y;
            std::memcpy(y.data(), sum.data(), sizeof(y));
            store(i, y.data(), batch);
        }

        for (; i < count; ++i)
        {
            float sum = 0.0f;

            for (std::size_t k = 0; k < half.size(); ++k)
                sum += (line[i + k] + line[i + numTaps - 1 - k]) * half[k];

            store(i, &sum, 1);
        }
    }

    static void keepTail(float* line, std::size_t count, std::size_t length) noexcept
    {
        std::memmove(line, line + count, length * sizeof(float));
    }

    std::size_t numTaps = 1;                      ///< of the FIR phase
    std::vector<float> half;                      ///< its first half (it is symmetric)
    float middle = 0.0f;                          ///< the other phase's one tap
    std::array<std::vector<float>, 2> history, odd; ///< per channel: past samples, then the block
};

//==============================================================================
/** One stage's two filters, all taps. */
struct HalfBandTaps
{
    std::vector<float> up, down;
};

/** Two channels, 1x...8x (0...3 stages). up() fills the buffer at the high rate, which the caller
    works on in place through samples(); down() brings it back. */
class HalfBandOversampler
{
public:
    /** Allocates. One entry per stage, from the base rate up. */
    void prepare(const std::vector<HalfBandTaps>& taps, int maxSamples)
    {
        stages.clear();
        stages.resize(taps.size());
        double latency = 0.0;
        int length = maxSamples;
        double rate = 1.0;

        for (std::size_t s = 0; s < taps.size(); ++s)
        {
            stages[s].up.prepare(taps[s].up, length);
            stages[s].down.prepare(taps[s].down, length);
            length *= 2;
            rate *= 2.0;
            latency += static_cast<double>(taps[s].up.size() + taps[s].down.size() - 2) * 0.5 / rate;

            for (auto& buffer : stages[s].buffer)
                buffer.assign(static_cast<std::size_t>(length), 0.0f);
        }

        for (auto& buffer : direct)
            buffer.assign(taps.empty() ? static_cast<std::size_t>(maxSamples) : 0, 0.0f);

        // A Thiran all-pass makes the latency a whole number of samples. Its delay lies between
        // 0.618 and 1.618 samples, where the filter behaves best (JUCE's choice).
        double fraction = std::ceil(latency) - latency;
        pad = fraction > 0.0;

        if (pad && fraction < 0.618)
            fraction += 1.0;

        // JUCE's delay line splits the delay into whole samples and a rest of 0.618...1.618 too.
        const auto padDelay = static_cast<float>(fraction);
        alpha = (1.0f - padDelay) / (1.0f + padDelay);
        latencySamples = static_cast<int>(std::lround(latency + fraction));
        reset();
    }

    void reset() noexcept
    {
        for (auto& s : stages)
        {
            s.up.reset();
            s.down.reset();
        }

        padInput.fill(0.0f);
        padOutput.fill(0.0f);
    }

    int getLatency() const noexcept { return latencySamples; }
    int getFactor() const noexcept { return 1 << stages.size(); }

    /** The high-rate buffer. */
    float* samples(int channel) noexcept
    {
        auto& buffers = stages.empty() ? direct : stages.back().buffer;
        return buffers[static_cast<std::size_t>(channel)].data();
    }

    void up(int channel, const float* in, int n) noexcept
    {
        if (stages.empty())
        {
            std::copy(in, in + n, samples(channel));
            return;
        }

        for (auto& s : stages)
        {
            float* out = s.buffer[static_cast<std::size_t>(channel)].data();
            s.up.up(channel, in, out, n);
            in = out;
            n *= 2;
        }
    }

    /** n: samples at the base rate. */
    void down(int channel, float* out, int n) noexcept
    {
        const auto c = static_cast<std::size_t>(channel);

        if (stages.empty())
        {
            std::copy(samples(channel), samples(channel) + n, out);
            return;
        }

        for (std::size_t s = stages.size(); s-- > 0;)
            stages[s].down.down(channel, stages[s].buffer[c].data(),
                                s > 0 ? stages[s - 1].buffer[c].data() : out, n << s);

        if (pad)
            for (int i = 0; i < n; ++i)
            {
                const float in = out[i];
                out[i] = padInput[c] + alpha * (in - padOutput[c]);
                padInput[c] = in;
                padOutput[c] = out[i];
            }
    }

private:
    struct Stage
    {
        HalfBandFilter up, down;
        std::array<std::vector<float>, 2> buffer; ///< per channel, this stage's high rate
    };

    std::vector<Stage> stages;
    std::array<std::vector<float>, 2> direct; ///< the buffer when there are no stages
    std::array<float, 2> padInput{}, padOutput{};
    float alpha = 0.0f;
    bool pad = false;
    int latencySamples = 0;
};
} // namespace lustreopto::dsp
