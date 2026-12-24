// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// What the 10 ms envelope error can't see (docs/DECISIONS.md 2026-12-23), for lustreopto-fit:
//
// - Bass: the gain moves within one cycle of a low note and distorts it. The training material's
//   loud sine sweep passes 30...130 Hz at 36...37.2 s. Harmonics 2-5 of the hardware's and the
//   model's output there, relative to the fundamental and referred to its phase, are compared as
//   complex numbers, so timing within the cycle counts, not just the amount. (The test split has no
//   loud low sweep.)
// - Onsets: the first 30 ms after a transient, in bins of 1...10 ms.
// - Steady tones: the hardware's measured static GR, the points of GainComputerTests.cpp.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "dsp/GainComputer.h"

namespace fine
{
constexpr double fs = 48000.0;
using Complex = std::complex<double>;

inline void fft(std::vector<Complex>& a, bool inverse)
{
    const std::size_t n = a.size(); // a power of two

    for (std::size_t i = 1, j = 0; i < n; ++i)
    {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(a[i], a[j]);
    }

    for (std::size_t len = 2; len <= n; len <<= 1)
    {
        const double angle =
            (inverse ? 2.0 : -2.0) * std::numbers::pi / static_cast<double>(len);

        for (std::size_t k = 0; k < len / 2; ++k)
        {
            const Complex w = std::polar(1.0, angle * static_cast<double>(k));

            for (std::size_t i = k; i < n; i += len)
            {
                const Complex u = a[i], v = a[i + len / 2] * w;
                a[i] = u + v;
                a[i + len / 2] = u - v;
            }
        }
    }

    if (inverse)
        for (auto& v : a)
            v /= static_cast<double>(n);
}

/** Harmonics 2-5 over the fundamental, each turned back by its multiple of the fundamental's
    phase. */
using Harmonics = std::array<Complex, 4>;

/** Least-squares harmonic analysis of one stretch of the sweep: a Hann-weighted fit of
    cos/sin(h phase) x {1, t, t^2}, h = 1...6, plus an offset and a slope; the amplitudes at the
    middle of the stretch. The phase comes from the input, so it follows the sweep. */
class HarmonicWindow
{
public:
    HarmonicWindow(long firstSample, const std::vector<double>& phase) : first(firstSample)
    {
        const std::size_t n = phase.size();
        std::vector<std::array<double, size>> basis(n);
        std::vector<double> weight(n);

        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = 2.0 * static_cast<double>(i) / static_cast<double>(n - 1) - 1.0;
            const double hann = 0.5 + 0.5 * std::cos(std::numbers::pi * t);
            weight[i] = hann * hann; // the fit weights the squared error
            basis[i][0] = 1.0;
            basis[i][1] = t;

            for (std::size_t h = 0; h < 6; ++h)
                for (std::size_t q = 0; q < 2; ++q)
                {
                    const double angle = static_cast<double>(h + 1) * phase[i];
                    const double u = q == 0 ? std::cos(angle) : std::sin(angle);
                    const std::size_t at = 2 + 6 * h + 3 * q;
                    basis[i][at] = u;
                    basis[i][at + 1] = u * t;
                    basis[i][at + 2] = u * t * t;
                }
        }

        // Normal equations, solved once for the rows wanted (Cholesky): amplitude = dual . signal.
        std::vector<std::array<double, size>> l(size);

        for (std::size_t r = 0; r < size; ++r)
            for (std::size_t c = 0; c <= r; ++c)
            {
                double sum = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += weight[i] * basis[i][r] * basis[i][c];
                for (std::size_t k = 0; k < c; ++k)
                    sum -= l[r][k] * l[c][k];
                l[r][c] = r == c ? std::sqrt(sum) : sum / l[c][c];
            }

        dual.assign(12, std::vector<double>(n));

        for (std::size_t want = 0; want < 12; ++want)
        {
            std::array<double, size> v{};
            v[2 + 3 * want] = 1.0;

            for (std::size_t r = 0; r < size; ++r)
            {
                for (std::size_t k = 0; k < r; ++k)
                    v[r] -= l[r][k] * v[k];
                v[r] /= l[r][r];
            }

            for (std::size_t r = size; r-- > 0;)
            {
                for (std::size_t k = r + 1; k < size; ++k)
                    v[r] -= l[k][r] * v[k];
                v[r] /= l[r][r];
            }

            for (std::size_t i = 0; i < n; ++i)
            {
                double sum = 0.0;
                for (std::size_t r = 0; r < size; ++r)
                    sum += v[r] * basis[i][r];
                dual[want][i] = weight[i] * sum;
            }
        }
    }

    /** signal[k] is the sample at firstSample + k. */
    Harmonics analyse(const double* signal) const
    {
        std::array<Complex, 6> a;

        for (std::size_t h = 0; h < 6; ++h)
        {
            double c = 0.0, s = 0.0;
            for (std::size_t i = 0; i < dual[0].size(); ++i)
            {
                c += dual[2 * h][i] * signal[i];
                s += dual[2 * h + 1][i] * signal[i];
            }
            a[h] = {c, -s};
        }

        const double fundamental = std::abs(a[0]);
        const Complex turn = std::conj(a[0] / fundamental);
        Complex back = turn;
        Harmonics out;

        for (std::size_t h = 1; h <= out.size(); ++h)
        {
            back *= turn;
            out[h - 1] = a[h] * back / fundamental;
        }

        return out;
    }

    long begin() const { return first; }
    long length() const { return static_cast<long>(dual[0].size()); }

private:
    static constexpr std::size_t size = 38;
    long first;
    std::vector<std::vector<double>> dual;
};

/** Windows on the training split's loud sweep (x: any row's input), around 30...130 Hz. */
inline std::vector<HarmonicWindow> sweepWindows(const float* x)
{
    constexpr long start = static_cast<long>(35.9 * fs);
    constexpr std::size_t count = 131072;
    std::vector<Complex> a(count);

    for (std::size_t i = 0; i < count; ++i)
        a[i] = static_cast<double>(x[start + static_cast<long>(i)]);

    fft(a, false);
    for (std::size_t i = 1; i < count / 2; ++i)
        a[i] *= 2.0;
    for (std::size_t i = count / 2 + 1; i < count; ++i)
        a[i] = 0.0;
    fft(a, true);

    std::vector<double> phase(count);
    phase[0] = std::arg(a[0]);
    for (std::size_t i = 1; i < count; ++i)
        phase[i] = phase[i - 1] + std::arg(a[i] * std::conj(a[i - 1]));

    std::vector<HarmonicWindow> windows;

    for (const double hz : {30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 130.0})
    {
        constexpr std::size_t span = 1200; // the frequency, averaged over 50 ms
        std::size_t k = 4000;
        while (k + 4000 < count &&
               (phase[k + span] - phase[k - span]) / (2.0 * span) * fs <= 2.0 * std::numbers::pi * hz)
            ++k;

        if (k + 4000 >= count)
            throw std::runtime_error("the bass sweep isn't where it should be");

        const auto half = static_cast<std::size_t>(0.5 * fs * std::max(3.0 / hz, 0.05));
        windows.emplace_back(start + static_cast<long>(k - half),
                             std::vector<double>(phase.begin() + static_cast<long>(k - half),
                                                 phase.begin() + static_cast<long>(k + half)));
    }

    return windows;
}

/** Bin edges after an onset, in samples: 0, 1, 2, 3, 5, 8, 12, 20, 30 ms. */
constexpr std::array<long, 9> onsetEdges{0, 48, 96, 144, 240, 384, 576, 960, 1440};

/** Onsets: a 2 ms peak above -20 dBFS and 14 dB above the 30 ms before it, 50 ms apart. */
inline std::vector<long> findOnsets(const float* x, long samples)
{
    const auto peak = [x](long from, long to)
    {
        float m = 0.0f;
        for (long i = from; i < to; ++i)
            m = std::max(m, std::abs(x[i]));
        return m;
    };

    std::vector<long> onsets;

    for (long i = 48000; i + 2400 < samples; i += 24)
    {
        const float before = peak(i - 1440, i), after = peak(i, i + 96);

        if (after > 0.1f && after > 5.0f * before && (onsets.empty() || i - onsets.back() > 2400))
        {
            long k = i;
            while (std::abs(x[k]) < 0.3f * after)
                ++k;
            onsets.push_back(k);
        }
    }

    return onsets;
}

/** RMS error (dB) of a static curve against the measured steady tones: the same points, at the
    same dataset level reference, as GainComputerTests.cpp. */
inline double steadyToneError(double kneeDb, double slopeAtRatio2, double slopePerRatioStep,
                              double datasetOffsetDbu)
{
    struct Point
    {
        double level, gr;
    };
    struct Setting
    {
        double thresholdDbu, ratio;
        std::vector<Point> points;
    };
    static const std::vector<Setting> data{
        {0.0, 2.0, {{-13.5, 0.34}, {-11.5, 1.04}, {-9.5, 1.90}, {-7.5, 2.85}, {-6.5, 3.30}}},
        {-10.0, 10.0, {{-26.5, 0.36}, {-23.5, 0.81}, {-20.5, 1.78}, {-17.5, 2.39}, {-14.5, 3.65},
                       {-11.5, 6.55}, {-8.5, 8.87}}},
        {-20.0, 6.0, {{-33.5, 0.87}, {-29.5, 1.91}, {-25.5, 3.68}, {-21.5, 5.65}, {-17.5, 7.13},
                      {-13.5, 10.45}, {-9.5, 13.57}}},
        {-30.0, 2.0, {{-35.5, 3.61}, {-31.5, 5.24}, {-27.5, 7.39}, {-23.5, 9.38}, {-19.5, 11.23},
                      {-15.5, 13.19}, {-11.5, 15.84}, {-7.5, 17.92}}},
        {-30.0, 10.0, {{-35.5, 4.60}, {-31.5, 7.09}, {-27.5, 10.19}, {-23.5, 13.31},
                       {-19.5, 16.42}, {-15.5, 18.88}, {-11.5, 24.27}, {-7.5, 27.68}}},
    };

    double sum = 0.0;
    int count = 0;

    for (const auto& s : data)
    {
        lustreopto::dsp::GainComputer computer;
        computer.set(s.thresholdDbu - datasetOffsetDbu, s.ratio, kneeDb, slopeAtRatio2,
                     slopePerRatioStep);

        for (const auto& p : s.points)
        {
            const double e = computer.gainReductionDb(p.level) - p.gr;
            sum += e * e;
            ++count;
        }
    }

    return std::sqrt(sum / count);
}
} // namespace fine
