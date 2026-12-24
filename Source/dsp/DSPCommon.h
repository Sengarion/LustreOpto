// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// DSP primitives, copied from DynSat (Source/dsp/DSPCommon.h at f81a65d) and trimmed to what
// LustreOpto uses (DECISIONS 2026-11-24: the first-order LP/HP/AP designs, the HF emphasis, the
// biquads, the envelope follower and controlInterval were dropped). No JUCE in Source/dsp/.
// "CLAUDE.md §" references in this file point to DynSat's CLAUDE.md, where these were specified.
//
// All filters run in double: coefficients and state. The flux emphasis poles sit very close
// to z = 1 at high processing rates (High-Nickel's 12.6 Hz pole at 96 kHz x 8 has
// 1 - p ≈ 1e-4). A float version of the pre -> de cascade nulls only to -109 dB there (M6),
// 9 dB inside the §9.5 -100 dB limit; in double it nulls below -280 dB.
// See docs/DECISIONS.md (Step 3).

#include "Pair.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace lustreopto::dsp
{
inline constexpr double pi = std::numbers::pi;

/** Every filter design frequency is clamped to at most this fraction of the processing rate
    (CLAUDE.md §4). */
inline constexpr double maxDesignFrequencyRatio = 0.45;

/** Lower bound for design frequencies, so that prewarping never divides by zero. */
inline constexpr double minDesignFrequencyHz = 1.0e-3;

/** Recursive states smaller than this (-400 dB) are snapped to exactly zero by
    flushDenormal(), so that they reach 0 after silence instead of decaying through the
    denormal range (CLAUDE.md §3.4, §9.10). */
inline constexpr double denormalFloor = 1.0e-20;

/** Clamps a filter design frequency to [minDesignFrequencyHz, 0.45 * sampleRate]. */
inline double clampDesignFrequency(double hz, double sampleRate) noexcept
{
    return std::clamp(hz, minDesignFrequencyHz, maxDesignFrequencyRatio * sampleRate);
}

/** Sets v to exactly zero if |v| < denormalFloor. Call once per block on every recursive state. */
template <typename T>
inline void flushDenormal(T& v) noexcept
{
    if constexpr (std::is_same_v<T, Pair>)
        v = select(v < denormalFloor, select(v > -denormalFloor, Pair{}, v), v);
    else if (std::abs(v) < static_cast<T>(denormalFloor))
        v = T(0);
}

inline double dbToGain(double decibels) noexcept
{
    return std::pow(10.0, decibels / 20.0);
}

/** Drive at 100 %, in dB (CLAUDE.md §4). */
inline constexpr double maxDriveDb = 30.0;

/** Drive 0...1 to the internal gain g = 10^(30 d / 20), so 1 ... 31.6. Every model computes
    y = f(g x) / g with f'(0) = 1, so small-signal wet gain stays at unity (CLAUDE.md §4). */
inline double driveGain(double drive) noexcept
{
    return dbToGain(maxDriveDb * std::clamp(drive, 0.0, 1.0));
}

//==============================================================================
// First-order sections. The filters are templates on the sample type: double for one channel, or
// Pair (Pair.h) for two at once with shared coefficients.

/** Bilinear-transform constant K, with s = K * (1 - z^-1) / (1 + z^-1), chosen so that the analog
    frequency prewarpHz maps exactly onto the same digital frequency. prewarpHz is clamped with
    clampDesignFrequency(). */
inline double bilinearConstant(double prewarpHz, double sampleRate) noexcept
{
    const double w = 2.0 * pi * clampDesignFrequency(prewarpHz, sampleRate);
    return w / std::tan(w / (2.0 * sampleRate));
}

/** Coefficients of a first-order section whose analog prototype is

        H(s) = hpGain * s / (s + wp)  +  lpGain * wp / (s + wp),        wp = 2 pi poleHz,

    discretised with the bilinear transform (low-pass (0, 1), high-pass (1, 0), all-pass (1, -1));
    here it builds the shelving emphasis filters. */
struct FirstOrderCoeffs
{
    double G = 0.0;      ///< TPT integrator gain g / (1 + g), with g = wp / K
    double hpGain = 1.0; ///< weight of the high-pass output
    double lpGain = 0.0; ///< weight of the low-pass output
};

/** Builds a first-order section from its pole and an explicit bilinear constant K. The pole
    is not clamped here; callers clamp design frequencies. */
inline FirstOrderCoeffs firstOrderFromPole(double poleHz, double K, double hpGain,
                                           double lpGain) noexcept
{
    const double g = 2.0 * pi * poleHz / K;
    return {g / (1.0 + g), hpGain, lpGain};
}

/** A pre-emphasis filter and its exact inverse (CLAUDE.md §5.1, §5.7). */
struct EmphasisPair
{
    FirstOrderCoeffs pre;
    FirstOrderCoeffs de;
};

/** First-order shelving pair

        H_pre(s) = hfGain * (s + wz) / (s + wp),    H_de(s) = 1 / H_pre(s),

    with wz = 2 pi zeroHz, wp = 2 pi poleHz. Both are discretised with one bilinear constant K,
    prewarped at sqrt(f_z * f_p), so H_de(z) * H_pre(z) = 1 exactly, up to rounding. H_pre has
    gain hfGain * f_z / f_p at DC and hfGain at Nyquist. Both frequencies are clamped with
    clampDesignFrequency() before the design. */
inline EmphasisPair makeEmphasisPair(double zeroHz, double poleHz, double hfGain,
                                     double sampleRate) noexcept
{
    const double fz = clampDesignFrequency(zeroHz, sampleRate);
    const double fp = clampDesignFrequency(poleHz, sampleRate);
    const double K = bilinearConstant(std::sqrt(fz * fp), sampleRate);

    return {firstOrderFromPole(fp, K, hfGain, hfGain * fz / fp),
            firstOrderFromPole(fz, K, 1.0 / hfGain, fp / (hfGain * fz))};
}

/** Transformer flux emphasis (CLAUDE.md §5.1): H_pre(s) = (s + wz) / (s + wz / dcGain). Gain is
    dcGain at DC and 1 at high frequencies, rising +6 dB/oct towards low frequencies. The zero
    is clamped first, so the DC gain stays dcGain. */
inline EmphasisPair makeLowFrequencyEmphasis(double zeroHz, double dcGain,
                                             double sampleRate) noexcept
{
    const double fz = clampDesignFrequency(zeroHz, sampleRate);
    return makeEmphasisPair(fz, fz / dcGain, 1.0, sampleRate);
}

/** First-order section in TPT form (trapezoidal integrator, zero-delay feedback). Its transfer
    function is exactly the bilinear transform of FirstOrderCoeffs' prototype. */
template <typename T>
struct BasicFirstOrderSection
{
    FirstOrderCoeffs coeffs;
    T state{};

    void setCoefficients(const FirstOrderCoeffs& newCoeffs) noexcept { coeffs = newCoeffs; }
    void reset() noexcept { state = T{}; }
    void flushDenormals() noexcept { flushDenormal(state); }

    T process(T x) noexcept
    {
        const T v = (x - state) * coeffs.G;
        const T lp = v + state;
        state = lp + v;
        return coeffs.hpGain * (x - lp) + coeffs.lpGain * lp;
    }
};

using FirstOrderSection = BasicFirstOrderSection<double>;

/** First-order DC blocker s / (s + wc) in direct form I: y = b (x - x1) + p y1, prewarped at its
    corner. Unlike the TPT high-pass, a constant input gives x - x1 = 0 exactly, so the output
    decays geometrically and reaches exactly 0 after flushDenormals(): a saturating stage can leave
    a constant at its output after the signal stops. */
template <typename T>
struct BasicDcBlocker
{
    double b = 1.0;
    double p = 0.0;
    T x1{};
    T y1{};

    void setCornerHz(double cornerHz, double sampleRate) noexcept
    {
        const double fc = clampDesignFrequency(cornerHz, sampleRate);
        const double K = bilinearConstant(fc, sampleRate);
        const double w = 2.0 * pi * fc;
        p = (K - w) / (K + w);
        b = K / (K + w);
    }

    void reset() noexcept { x1 = y1 = T{}; }

    void flushDenormals() noexcept
    {
        flushDenormal(x1);
        flushDenormal(y1);
    }

    T process(T x) noexcept
    {
        const T y = b * (x - x1) + p * y1;
        x1 = x;
        y1 = y;
        return y;
    }
};

using DcBlocker = BasicDcBlocker<double>;

//==============================================================================
// State-variable filter

/** Butterworth Q for a 2nd-order section. */
inline constexpr double butterworthQ = 0.7071067811865476;

/** Coefficients of a StateVariableFilter (Simper's trapezoidal SVF). */
struct StateVariableCoeffs
{
    double k = 2.0;  ///< damping 1 / Q
    double a1 = 1.0; ///< 1 / (1 + g (g + k)), with g = tan(pi f_c / fs)
    double a2 = 0.0; ///< g a1
    double a3 = 0.0; ///< g a2
};

/** Prewarped at cornerHz, which is clamped with clampDesignFrequency(). */
inline StateVariableCoeffs makeStateVariable(double cornerHz, double q, double sampleRate) noexcept
{
    const double g = std::tan(pi * clampDesignFrequency(cornerHz, sampleRate) / sampleRate);
    const double k = 1.0 / q;
    const double a1 = 1.0 / (1.0 + g * (g + k));
    return {k, a1, g * a1, g * g * a1};
}

/** 2nd-order state-variable filter in TPT form (Simper / Zavalishin: trapezoidal integrators,
    zero-delay feedback). With w = 2 pi f_c and k = 1 / Q, its outputs are exactly the bilinear
    transform, prewarped at f_c, of

        low-pass   w^2 / (s^2 + k w s + w^2)
        band-pass  k w s / (s^2 + k w s + w^2)     (normalised: 0 dB peak at f_c)
        high-pass  s^2 / (s^2 + k w s + w^2)

    It stays well behaved when its coefficients change at control rate. */
template <typename T>
struct BasicStateVariableFilter
{
    struct Outputs
    {
        T lowpass{};
        T bandpass{}; ///< normalised, k * band
        T highpass{};
    };

    StateVariableCoeffs coeffs;
    T ic1{}; ///< state of the band integrator
    T ic2{}; ///< state of the low integrator

    void setCoefficients(const StateVariableCoeffs& newCoeffs) noexcept { coeffs = newCoeffs; }
    void reset() noexcept { ic1 = ic2 = T{}; }

    void flushDenormals() noexcept
    {
        flushDenormal(ic1);
        flushDenormal(ic2);
    }

    Outputs process(T x) noexcept
    {
        const T v3 = x - ic2;
        const T v1 = coeffs.a1 * ic1 + coeffs.a2 * v3;
        const T v2 = ic2 + coeffs.a2 * ic1 + coeffs.a3 * v3;
        ic1 = 2.0 * v1 - ic1;
        ic2 = 2.0 * v2 - ic2;
        return {v2, coeffs.k * v1, x - coeffs.k * v1 - v2};
    }

    /** The normalised band-pass output alone (0 dB peak at f_c). */
    T processBandpass(T x) noexcept { return process(x).bandpass; }
};

using StateVariableFilter = BasicStateVariableFilter<double>;

//==============================================================================
// Matched one-pole low-pass (LustreOpto's, not DynSat's)

/** A first-order low-pass that keeps the analog 1 / (1 + s / wp) magnitude across the audio band
    when the pole sits near Nyquist, where the bilinear transform's zero at Nyquist pulls it down
    (at 2x, a 31.8 kHz pole prewarped at 20 kHz is still 0.13 dB off). The pole is placed exactly,
    p = exp(-wp / fs); the zero q is solved so that the magnitude is the analog one exactly at
    matchHz; the gain is 1 at DC:

        H(z) = (1 - p) / (1 + q) * (1 + q z^-1) / (1 - p z^-1).

    Max error against the analog pole from 20 Hz to 20 kHz, with poleHz 31.8 kHz and matchHz
    20 kHz: 0.017 dB at 88.2 kHz, 0.012 dB at 96 kHz, 0.001 dB at 192 kHz. Both frequencies must
    be at most maxDesignFrequencyRatio x fs (callers leave the filter out otherwise); they are
    clamped there in any case. */
struct MatchedOnePoleCoeffs
{
    double gain = 1.0; ///< (1 - p) / (1 + q)
    double q = 0.0;    ///< zero coefficient
    double p = 0.0;    ///< pole
};

inline MatchedOnePoleCoeffs makeMatchedOnePole(double poleHz, double matchHz,
                                               double sampleRate) noexcept
{
    const double fp = clampDesignFrequency(poleHz, sampleRate);
    const double fm = clampDesignFrequency(matchHz, sampleRate);
    const double p = std::exp(-2.0 * pi * fp / sampleRate);
    const double c = std::cos(2.0 * pi * fm / sampleRate);
    const double target = 1.0 / (1.0 + (fm / fp) * (fm / fp)); // analog |H|^2 at fm
    const double den = 1.0 + p * p - 2.0 * p * c;              // |1 - p e^-jw|^2 at fm
    // (1 - p)^2 (1 + q^2 + 2 q c) = target den (1 + q)^2, a palindromic quadratic in q:
    // a q^2 + b q + a = 0. Its roots are reciprocal; the one inside the unit circle is kept.
    const double a = (1.0 - p) * (1.0 - p) - target * den;
    const double b = 2.0 * c * (1.0 - p) * (1.0 - p) - 2.0 * target * den;
    double q = 0.0;

    if (std::abs(a) > 1.0e-15)
    {
        const double root = std::sqrt(std::max(0.0, b * b - 4.0 * a * a));
        const double q1 = (-b + root) / (2.0 * a);
        const double q2 = (-b - root) / (2.0 * a);
        q = std::abs(q1) <= std::abs(q2) ? q1 : q2;
    }

    return {(1.0 - p) / (1.0 + q), q, p};
}

/** Direct form I: y = gain (x + q x1) + p y1. */
template <typename T>
struct BasicMatchedOnePole
{
    MatchedOnePoleCoeffs coeffs;
    T x1{};
    T y1{};

    void setCoefficients(const MatchedOnePoleCoeffs& newCoeffs) noexcept { coeffs = newCoeffs; }
    void reset() noexcept { x1 = y1 = T{}; }

    void flushDenormals() noexcept
    {
        flushDenormal(x1);
        flushDenormal(y1);
    }

    T process(T x) noexcept
    {
        const T y = coeffs.gain * (x + coeffs.q * x1) + coeffs.p * y1;
        x1 = x;
        y1 = y;
        return y;
    }
};

using MatchedOnePole = BasicMatchedOnePole<double>;

//==============================================================================
// Crossfade

/** Linear crossfade (CLAUDE.md §6). After start(), nextGain() returns the incoming gain
    1/N, 2/N, ..., 1 over N samples; the outgoing gain is 1 - nextGain(), so the two always
    sum to 1. When idle, nextGain() returns 1. */
class LinearCrossfade
{
public:
    /** Sets the fade length (at least 1 sample) and goes idle. */
    void setLength(int samples) noexcept
    {
        length = std::max(1, samples);
        position = length;
    }

    void setLengthSeconds(double seconds, double sampleRate) noexcept
    {
        setLength(static_cast<int>(std::lround(seconds * sampleRate)));
    }

    int getLength() const noexcept { return length; }
    void start() noexcept { position = 0; }
    bool isActive() const noexcept { return position < length; }

    double nextGain() noexcept
    {
        if (position < length)
            ++position;

        return static_cast<double>(position) / static_cast<double>(length);
    }

private:
    int length = 1;
    int position = 1;
};
} // namespace lustreopto::dsp
