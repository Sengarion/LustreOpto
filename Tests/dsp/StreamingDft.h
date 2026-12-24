// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
#pragma once

// Long-sequence DFT helpers for the filter response tests (CLAUDE.md §9.13). No JUCE.
//
// The impulse responses of the tape head bump (2 Hz leak) and of 20 Hz state-variable filters at
// 3.072 MHz are millions of samples long, which tests::responseAt() (one cos and one sin per
// sample) cannot handle in reasonable time. DftPhasor produces e^{-j w n} by complex rotation and
// re-seeds the exact phase every 4096 steps, so the rounding error of the rotation stays near
// 1e-13 however long the sequence is.

#include "DSPTestSupport.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace lustreopto::dsptest
{
/** Generates e^{-j 2 pi f n stride / fs} for n = 0, 1, 2, ... DC and Nyquist are exact. */
class DftPhasor
{
public:
    DftPhasor(double frequencyHz, double sampleRate, std::size_t sampleStride = 1)
        : frequency(frequencyHz), rate(sampleRate), stride(sampleStride)
    {
        const double turnsPerStep = frequencyHz * static_cast<double>(stride) / sampleRate;

        if (exactlyEqual(frequencyHz, 0.0))
            step = {1.0, 0.0};
        else if (exactlyEqual(2.0 * frequencyHz, sampleRate) && stride == 1)
            step = {-1.0, 0.0};
        else
            step = std::polar(1.0, -2.0 * pi * turnsPerStep);

        current = {1.0, 0.0};
    }

    /** e^{-j w n} for the current index; moves on to the next one. */
    Complex next()
    {
        const Complex value = current;
        ++index;

        if (index % reseedInterval == 0)
        {
            const double turns =
                std::fmod(frequency * static_cast<double>(index * stride), rate) / rate;
            current = (exactlyEqual(frequency, 0.0)) ? Complex(1.0, 0.0)
                      : (exactlyEqual(2.0 * frequency, rate) && stride == 1)
                          ? Complex((index % 2 == 0) ? 1.0 : -1.0, 0.0)
                          : std::polar(1.0, -2.0 * pi * turns);
        }
        else
        {
            current *= step;
        }

        return value;
    }

private:
    static constexpr std::size_t reseedInterval = 4096;

    double frequency;
    double rate;
    std::size_t stride;
    std::size_t index = 0;
    Complex step;
    Complex current;
};

/** sum_i h[i] e^{-j 2 pi f (i stride) / fs}: the response of an impulse response sampled every
    `stride` samples of a sequence at `sampleRate`. */
inline Complex longDft(const std::vector<double>& h, double frequencyHz, double sampleRate,
                       std::size_t stride = 1)
{
    DftPhasor phasor(frequencyHz, sampleRate, stride);
    Complex sum(0.0, 0.0);

    for (const double v : h)
        sum += v * phasor.next();

    return sum;
}
} // namespace lustreopto::dsptest
