// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
#pragma once

// Shared helpers for the DSP primitive tests (Tests/dsp). No JUCE.
//
// Independence rule: every expected value in these tests comes from analog prototypes and
// bilinear-transform (BLT) theory, written out here from the textbook relations. Nothing below
// re-implements the formulas of Source/dsp/DSPCommon.h; the header's filters are only ever
// *measured* (impulse response -> DFT) and compared with these references.
//
// BLT facts used throughout. With s = K (1 - z^-1)/(1 + z^-1) and K = w0 / tan(pi f0 / fs)
// (prewarped at f0), the digital response at frequency f equals the analog response at the
// analog frequency  f_a = f0 * tan(pi f / fs) / tan(pi f0 / fs).  In particular f_a = f0 at
// f = f0 (exact match), f_a = 0 at DC and f_a = infinity at Nyquist.

#include "dsp/DSPCommon.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numbers>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace lustreopto::dsptest
{
using Complex = std::complex<double>;

inline constexpr double pi = std::numbers::pi;

inline double toDb(double magnitude)
{
    return 20.0 * std::log10(magnitude);
}

inline double fromDb(double decibels)
{
    return std::pow(10.0, decibels / 20.0);
}

/** Exact equality without tripping -Wfloat-equal (the comparison happens in a system header). */
inline bool exactlyEqual(double a, double b)
{
    return std::equal_to<double>{}(a, b);
}

inline bool exactlyEqual(float a, float b)
{
    return std::equal_to<float>{}(a, b);
}

//==============================================================================
// Deterministic signals

/** Reproducible white noise: mt19937_64 output is fixed by the C++ standard, and the mapping to
    doubles is done by hand (std::uniform_real_distribution is implementation-defined). */
class DeterministicNoise
{
public:
    explicit DeterministicNoise(std::uint64_t seed) : engine(seed) {}

    /** Uniform white noise in [-1, 1). */
    double next() { return static_cast<double>(engine() >> 11) * 0x1.0p-52 - 1.0; }

private:
    std::mt19937_64 engine;
};

//==============================================================================
// CSV output under build/measurements/

/** Directory for measurement CSVs, created on demand.

    Located as follows: the nearest ancestor of the current working directory (itself included)
    that holds a CMakeCache.txt is the build directory, and the CSVs go to <build>/measurements.
    This resolves for a run from <build>, from <build>/Tests (the working directory ctest uses
    for tests registered by catch_discover_tests) and from anywhere below those. If the working
    directory is the repository root, <root>/build/measurements is used when that build
    directory exists. As a last resort the path is derived from this header's own location
    (<repo>/Tests/dsp/DSPTestSupport.h -> <repo>/build/measurements). */
inline std::filesystem::path measurementsDirectory()
{
    namespace stdfs = std::filesystem;

    std::error_code ec;
    const stdfs::path cwd = stdfs::current_path(ec);
    stdfs::path result;

    for (stdfs::path dir = cwd; !dir.empty(); dir = dir.parent_path())
    {
        if (stdfs::exists(dir / "CMakeCache.txt", ec))
        {
            result = dir / "measurements";
            break;
        }

        if (dir == dir.parent_path())
            break;
    }

    if (result.empty() && stdfs::exists(cwd / "build" / "CMakeCache.txt", ec))
        result = cwd / "build" / "measurements";

    if (result.empty())
        result = stdfs::path(__FILE__).parent_path().parent_path().parent_path() / "build" /
                 "measurements";

    stdfs::create_directories(result, ec);
    return result;
}

/** Opens (truncating) a CSV in the measurements directory and writes its header row. */
inline std::ofstream openMeasurementCsv(const std::string& fileName, const std::string& header)
{
    std::ofstream out(measurementsDirectory() / fileName, std::ios::trunc);
    out << header << '\n';
    out << std::setprecision(12);
    return out;
}

//==============================================================================
// Measuring a filter: impulse response, then a direct DFT

inline dsp::FirstOrderSection makeSection(const dsp::FirstOrderCoeffs& coeffs)
{
    dsp::FirstOrderSection section;
    section.setCoefficients(coeffs);
    return section;
}

/** Runs a unit impulse through a fresh filter (anything with double process(double)) until
    `quietRun` consecutive output samples are below tailThreshold, or maxLength is reached. The
    caller must still assert tailMagnitude(h) is small, so that a truncated response can't pass
    silently. */
template <typename Filter>
std::vector<double> impulseResponse(Filter filter, double tailThreshold = 1.0e-15,
                                    std::size_t maxLength = 8'000'000, std::size_t quietRun = 64)
{
    std::vector<double> h;
    h.push_back(filter.process(1.0));

    std::size_t quiet = 0;

    while (h.size() < maxLength)
    {
        const double v = filter.process(0.0);
        h.push_back(v);
        quiet = std::abs(v) < tailThreshold ? quiet + 1 : 0;

        if (quiet >= quietRun)
            break;
    }

    return h;
}

/** Largest magnitude among the last `count` samples of an impulse response. */
inline double tailMagnitude(const std::vector<double>& h, std::size_t count = 64)
{
    double peak = 0.0;
    const std::size_t start = h.size() > count ? h.size() - count : 0;

    for (std::size_t n = start; n < h.size(); ++n)
        peak = std::max(peak, std::abs(h[n]));

    return peak;
}

/** H(e^{jw}) = sum h[n] e^{-jwn}, w = 2 pi f / fs. DC and Nyquist are summed exactly (all ones /
    alternating signs) so that no phase rounding enters. */
inline Complex responseAt(const std::vector<double>& h, double frequencyHz, double sampleRate)
{
    double re = 0.0;
    double im = 0.0;

    if (exactlyEqual(frequencyHz, 0.0))
    {
        for (const double v : h)
            re += v;
    }
    else if (exactlyEqual(2.0 * frequencyHz, sampleRate))
    {
        double sign = 1.0;

        for (const double v : h)
        {
            re += sign * v;
            sign = -sign;
        }
    }
    else
    {
        const double omega = 2.0 * pi * frequencyHz / sampleRate;

        for (std::size_t n = 0; n < h.size(); ++n)
        {
            const double phase = omega * static_cast<double>(n);
            re += h[n] * std::cos(phase);
            im -= h[n] * std::sin(phase);
        }
    }

    return {re, im};
}

//==============================================================================
// Reference maths (analog prototypes seen through the BLT)

/** tan(pi f / fs) / tan(pi f0 / fs): analog frequency, in units of the prewarp frequency, that
    digital frequency f maps to when the BLT is prewarped at f0. */
inline double warpRatio(double frequencyHz, double prewarpHz, double sampleRate)
{
    return std::tan(pi * frequencyHz / sampleRate) / std::tan(pi * prewarpHz / sampleRate);
}

/** Digital response of  H(s) = hfGain (s + wz)/(s + wp)  discretised with the BLT prewarped at
    sqrt(fz fp), evaluated at digital frequency f. Computed as the analog response at the warped
    frequency, written in Hz units (the 2 pi cancels). */
inline Complex expectedShelfResponse(double frequencyHz, double zeroHz, double poleHz,
                                     double hfGain, double sampleRate)
{
    const double prewarpHz = std::sqrt(zeroHz * poleHz);
    const double analogHz = prewarpHz * warpRatio(frequencyHz, prewarpHz, sampleRate);
    const Complex jf(0.0, analogHz);
    return hfGain * (jf + zeroHz) / (jf + poleHz);
}

//==============================================================================
// The shelving models under test (CLAUDE.md §5.1 core table; DynSat's tape model left with
// makeHighFrequencyEmphasis, DECISIONS 2026-11-24)

struct ShelfModel
{
    std::string name;
    double zeroHz;      ///< analog zero
    double poleHz;      ///< analog pole
    double hfGain;      ///< analog gain at s -> infinity
    double dcGain;      ///< required gain at DC (G)
    double nyquistGain; ///< required gain at Nyquist (1)
    std::function<dsp::EmphasisPair(double)> design; ///< the function under test
};

inline ShelfModel makeCoreModel(const std::string& name, double zeroHz, double gainDb)
{
    const double gain = fromDb(gainDb);
    return {name,
            zeroHz,
            zeroHz / gain,
            1.0,
            gain,
            1.0,
            [zeroHz, gain](double sampleRate)
            { return dsp::makeLowFrequencyEmphasis(zeroHz, gain, sampleRate); }};
}

/** The four transformer cores of the §5.1 table. */
inline std::vector<ShelfModel> shelfModels()
{
    return {makeCoreModel("Neve1073", 120.0, 18.0), makeCoreModel("API2503", 80.0, 12.0),
            makeCoreModel("HighNickel80", 50.0, 12.0), makeCoreModel("M6Silicon", 200.0, 18.0)};
}

} // namespace lustreopto::dsptest
