// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// Two channels in one register (DECISIONS 2026-12-23, performance): the plugin runs left and right
// through the model together, the tests and the fit run one channel in plain double. Both use the
// same equations: the stages are templates on the sample type, written with the functions here
// instead of ternaries and std::max. No JUCE in Source/dsp/.
//
// For Pair, log10, 10^x and x^y are polynomials (relative error below 1e-13, PairTests.cpp) instead
// of two calls into the maths library; everything else is the same arithmetic, bit for bit. Needs
// IEEE rules: never build with fast-math.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <type_traits>

namespace lustreopto::dsp
{
/** Two doubles: lane 0 is the left (or mid, or mono) channel, lane 1 the right (or side).

    In a std::array, write alignas(Pair) on the array, or on the class it holds: Microsoft's library
    declares its templates under #pragma pack(8), which otherwise leaves the array 8-byte aligned,
    while the code reads 16 aligned bytes. That crashed on Windows (DECISIONS 2026-12-24). */
using Pair = double __attribute__((vector_size(16)));
using PairBits = std::int64_t __attribute__((vector_size(16)));

/** The same value in every lane. */
template <typename T>
constexpr T splat(double x) noexcept
{
    if constexpr (std::is_same_v<T, Pair>)
        return Pair{x, x};
    else
        return x;
}

//==============================================================================
// Scalar forms, with the standard library's own semantics.

inline double select(bool condition, double a, double b) noexcept { return condition ? a : b; }
inline double larger(double a, double b) noexcept { return std::max(a, b); }
inline double smaller(double a, double b) noexcept { return std::min(a, b); }
inline double squareRoot(double x) noexcept { return std::sqrt(x); }
inline double log10Of(double x) noexcept { return std::log10(x); }
inline double powerOf(double x, double exponent) noexcept { return std::pow(x, exponent); }

//==============================================================================
// Pair forms. A NaN goes through larger() and smaller() as through std::max and std::min.

template <typename Mask>
inline Pair select(Mask condition, Pair a, Pair b) noexcept
{
    return condition ? a : b;
}

inline Pair larger(Pair a, Pair b) noexcept { return a < b ? b : a; }
inline Pair smaller(Pair a, Pair b) noexcept { return b < a ? b : a; }

// Compilers before Clang 17 (and 21 for the clamp) lack these builtins; the plain forms give the same
// results.
#if defined(__has_builtin) && !defined(LUSTREOPTO_PLAIN_VECTORS)
#if __has_builtin(__builtin_elementwise_sqrt)
#define LUSTREOPTO_HAS_VECTOR_SQRT 1
#endif
#if __has_builtin(__builtin_elementwise_minnum) && __has_builtin(__builtin_elementwise_maxnum)
#define LUSTREOPTO_HAS_VECTOR_MINNUM 1
#endif
#endif

inline Pair squareRoot(Pair x) noexcept
{
#if LUSTREOPTO_HAS_VECTOR_SQRT
    return __builtin_elementwise_sqrt(x);
#else
    return Pair{std::sqrt(x[0]), std::sqrt(x[1])};
#endif
}

/** x limited to 0...highest; a NaN gives 0. */
inline Pair clampFromZero(Pair x, double highest) noexcept
{
#if LUSTREOPTO_HAS_VECTOR_MINNUM
    return __builtin_elementwise_minnum(__builtin_elementwise_maxnum(x, Pair{}), splat<Pair>(highest));
#else
    return smaller(select(x > Pair{}, x, Pair{}), splat<Pair>(highest));
#endif
}

/** log2 of normal positive values: exponent + (2 / ln 2) atanh((m - 1) / (m + 1)), m in
    [sqrt(1/2), sqrt(2)). */
inline Pair log2Of(Pair v) noexcept
{
    constexpr std::int64_t sqrtHalf = 0x3fe6a09e667f3bcd, one = 0x3ff0000000000000;
    constexpr double shift = 6755399441055744.0; // 1.5 x 2^52: integer <-> double by addition
    const PairBits bits = reinterpret_cast<PairBits>(v) + (one - sqrtHalf);
    const Pair e =
        reinterpret_cast<Pair>(((bits >> 52) - 1023) + std::int64_t{0x4338000000000000}) - shift;
    const Pair m = reinterpret_cast<Pair>((bits & 0x000fffffffffffff) + sqrtHalf);
    const Pair s = (m - 1.0) / (m + 1.0);
    const Pair z = s * s, z2 = z * z, z4 = z2 * z2;
    constexpr double c = 2.0 * std::numbers::log2e;
    const Pair p = (c + z * (c / 3.0)) + z2 * (c / 5.0 + z * (c / 7.0)) +
                   z4 * ((c / 9.0 + z * (c / 11.0)) + z2 * (c / 13.0 + z * (c / 15.0)));
    return e + s * p;
}

/** 2^v, with v clamped to +-1000 (a NaN stays a NaN). */
inline Pair exp2Of(Pair v) noexcept
{
    constexpr double shift = 6755399441055744.0;
    v = smaller(larger(v, splat<Pair>(-1000.0)), splat<Pair>(1000.0));
    const Pair t = v + shift;
    const Pair x = (v - (t - shift)) * std::numbers::ln2; // within +-0.35
    const Pair x2 = x * x, x4 = x2 * x2;
    const Pair p = (1.0 + x) + x2 * (1.0 / 2.0 + x * (1.0 / 6.0)) +
                   x4 * ((1.0 / 24.0 + x * (1.0 / 120.0)) +
                         x2 * (1.0 / 720.0 + x * (1.0 / 5040.0))) +
                   x4 * x4 * ((1.0 / 40320.0 + x * (1.0 / 362880.0)) +
                              x2 * (1.0 / 3628800.0 + x * (1.0 / 39916800.0)));
    return p * reinterpret_cast<Pair>((reinterpret_cast<PairBits>(t) + 1023) << 52);
}

inline Pair log10Of(Pair x) noexcept { return log2Of(x) * (std::numbers::ln2 / std::numbers::ln10); }
inline Pair powerOf(Pair x, double exponent) noexcept { return exp2Of(exponent * log2Of(x)); }

inline Pair dbToGain(Pair decibels) noexcept
{
    return exp2Of(decibels * (std::numbers::ln10 / std::numbers::ln2 / 20.0));
}
} // namespace lustreopto::dsp
