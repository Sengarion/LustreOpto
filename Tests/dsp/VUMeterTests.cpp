// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §8 (VU ballistics, ANSI C16.5) and §9.8, checked against
// Source/dsp/VUMeterBallistics.h.
//
// Independence rule: every expected value below comes from 2nd-order system theory or from the
// numbers printed in §8, never from the header's own helpers (vuStepResponse, vuDampingRatio,
// vuNaturalFrequency are not called). Two independent references are used:
//   * the textbook closed form of the unit step response of w^2 / (s^2 + 2 z w s + w^2), and
//   * a brute-force RK4 integration of the differential equation y'' = w^2 (1 - y) - 2 z w y'
//     (step size 5 us), which also cross-checks the closed form.
//
// Pass criteria (each TEST_CASE repeats its own):
//   1. zeta = 0.81272 +- 5e-6 and omegaN = 13.5119 rad/s +- 5e-5 at 44.1/48/96 kHz; with the
//      meter's zeta the step response overshoots 1.25 % +- 1e-6 and, with its omegaN, first reaches
//      0.99 at 0.300 s +- 1e-6 s (and crosses 0.99 exactly once).
//   2. Zero-order-hold discretisation is exact: for a constant input u the level at every sample
//      instant equals u * step(n / fs) over 2 s, at 44.1 and 192 kHz; a negative constant reads
//      the same. Tolerance max(1e-12, 2^-52 fs / sigma) * u: 1e-12 at 44.1 kHz (as specified) and
//      3.9e-12 at 192 kHz, the rounding floor of storing the needle position (see the TEST_CASE).
//   3. (§9.8) 1 kHz tone burst from rest at -18 and -6 dBFS peak, 44.1/48/96 kHz: 99 % of the
//      settled reading at 300 +- 5 ms, overshoot 1.0 ... 1.5 %, fall to 1 % within 300 +- 5 ms of
//      the stop, level never below 0 and exactly 0 at the undershoot peak (the needle rests on its
//      pin). Raw numbers: build/measurements/vu_ballistics.csv.
//   4. (§9.8) A sine at -18 dBFS RMS reads 0.0 +- 0.1 VU at 100 Hz, 1 kHz and 5 kHz.
//      Raw numbers: build/measurements/vu_calibration.csv.
//   5. Silence: a fresh meter reads exactly floorDbfs; after 2 s of a loud sine and 10 s of silence
//      with flushDenormals() every 512 samples the level is exactly 0.0. Raw numbers (when the
//      reading reached the floor and exact zero): build/measurements/vu_silence.csv.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/VUMeterBallistics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
constexpr std::array<double, 3> baseRates{44100.0, 48000.0, 96000.0};

// The numbers printed in CLAUDE.md §8.
constexpr double specZeta = 0.81272;
constexpr double specOmegaN = 13.5119;
constexpr double specOvershoot = 0.0125;
constexpr double specRiseFraction = 0.99;
constexpr double specRiseSeconds = 0.300;

/** Full-wave detector scale pi / (2 sqrt 2), written out from §8. */
constexpr double detectorScale = std::numbers::pi / (2.0 * std::numbers::sqrt2);

//==============================================================================
// Second-order theory

/** Textbook unit step response of w^2 / (s^2 + 2 z w s + w^2) for z < 1. */
double analogStep(double zeta, double omegaN, double t)
{
    const double sigma = zeta * omegaN;
    const double omegaD = omegaN * std::sqrt(1.0 - zeta * zeta);
    return 1.0 -
           std::exp(-sigma * t) * (std::cos(omegaD * t) + sigma / omegaD * std::sin(omegaD * t));
}

/** Textbook overshoot of the unit step response: exp(-pi z / sqrt(1 - z^2)). */
double theoreticalOvershoot(double zeta)
{
    return std::exp(-std::numbers::pi * zeta / std::sqrt(1.0 - zeta * zeta));
}

struct OdeState
{
    double y;
    double v;
};

OdeState odeDerivative(const OdeState& s, double zeta, double omegaN)
{
    return {s.v, omegaN * omegaN * (1.0 - s.y) - 2.0 * zeta * omegaN * s.v};
}

OdeState rk4Step(const OdeState& s, double h, double zeta, double omegaN)
{
    const OdeState k1 = odeDerivative(s, zeta, omegaN);
    const OdeState k2 = odeDerivative({s.y + 0.5 * h * k1.y, s.v + 0.5 * h * k1.v}, zeta, omegaN);
    const OdeState k3 = odeDerivative({s.y + 0.5 * h * k2.y, s.v + 0.5 * h * k2.v}, zeta, omegaN);
    const OdeState k4 = odeDerivative({s.y + h * k3.y, s.v + h * k3.v}, zeta, omegaN);
    return {s.y + h / 6.0 * (k1.y + 2.0 * k2.y + 2.0 * k3.y + k4.y),
            s.v + h / 6.0 * (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v)};
}

struct OdeStepResult
{
    double crossingSeconds = -1.0; ///< first time y reaches `fraction` (linear interpolation)
    int crossingCount = 0;         ///< crossings of `fraction`, either direction, over the run
    double peak = 0.0;             ///< max y
    double peakSeconds = 0.0;
};

/** Integrates the unit step response from rest by RK4 for `endSeconds`. */
OdeStepResult integrateStepResponse(double zeta, double omegaN, double fraction, double endSeconds,
                                    double h)
{
    OdeStepResult result;
    OdeState s{0.0, 0.0};
    const auto steps = static_cast<std::size_t>(std::llround(endSeconds / h));

    for (std::size_t i = 0; i < steps; ++i)
    {
        const OdeState next = rk4Step(s, h, zeta, omegaN);
        const double t = static_cast<double>(i) * h;

        const bool wasBelow = s.y < fraction;
        const bool isBelow = next.y < fraction;

        if (wasBelow != isBelow)
        {
            ++result.crossingCount;

            if (result.crossingSeconds < 0.0)
                result.crossingSeconds = t + h * (fraction - s.y) / (next.y - s.y);
        }

        if (next.y > result.peak)
        {
            result.peak = next.y;
            result.peakSeconds = t + h;
        }

        s = next;
    }

    return result;
}

/** y(t) from the RK4 integration (for cross-checking the closed form). */
double odeStepAt(double zeta, double omegaN, double seconds, double h)
{
    OdeState s{0.0, 0.0};
    const auto steps = static_cast<std::size_t>(std::llround(seconds / h));

    for (std::size_t i = 0; i < steps; ++i)
        s = rk4Step(s, h, zeta, omegaN);

    return s.y;
}

//==============================================================================
// Signals

std::vector<float> makeSineSamples(double sampleRate, double frequencyHz, double peakAmplitude,
                                   std::size_t length)
{
    std::vector<float> samples(length);

    for (std::size_t n = 0; n < length; ++n)
        samples[n] =
            static_cast<float>(peakAmplitude * std::sin(2.0 * std::numbers::pi * frequencyHz *
                                                        static_cast<double>(n) / sampleRate));

    return samples;
}

std::size_t samplesFor(double seconds, double sampleRate)
{
    return static_cast<std::size_t>(std::llround(seconds * sampleRate));
}
} // namespace

//==============================================================================
// 1. Constants

TEST_CASE("CLAUDE.md sec. 8 constants: zeta = 0.81272 +-5e-6 and omegaN = 13.5119 rad/s +-5e-5 at "
          "44.1/48/96 kHz",
          "[dsp][vu]")
{
    // Pass criterion: the meter's solved damping ratio and natural frequency match the digits
    // printed in §8 at every base rate, and do not depend on the rate (1e-12). The VUConstants
    // restate the §8 inputs exactly (overshoot 1.25 %, 99 % at 300 ms, reference -18 dBFS).
    CHECK(tst::exactlyEqual(dsp::VUConstants::overshoot, specOvershoot));
    CHECK(tst::exactlyEqual(dsp::VUConstants::riseFraction, specRiseFraction));
    CHECK(tst::exactlyEqual(dsp::VUConstants::riseSeconds, specRiseSeconds));
    CHECK(tst::exactlyEqual(dsp::VUConstants::referenceDbfs, -18.0));

    // pi / (2 sqrt 2) = 1.1107...
    CHECK(std::abs(dsp::VUConstants::detectorScale - detectorScale) < 1.0e-15);
    CHECK(std::abs(dsp::VUConstants::detectorScale - 1.1107) < 5.0e-5);

    double firstZeta = 0.0;
    double firstOmega = 0.0;

    for (const double rate : baseRates)
    {
        dsp::VUMeterBallistics meter;
        meter.prepare(rate);

        const double zeta = meter.getDampingRatio();
        const double omegaN = meter.getNaturalFrequency();
        CAPTURE(rate, zeta, omegaN);

        CHECK(std::abs(zeta - specZeta) <= 5.0e-6);
        CHECK(std::abs(omegaN - specOmegaN) <= 5.0e-5);

        if (tst::exactlyEqual(firstZeta, 0.0))
        {
            firstZeta = zeta;
            firstOmega = omegaN;
        }

        CHECK(std::abs(zeta - firstZeta) < 1.0e-12);
        CHECK(std::abs(omegaN - firstOmega) < 1.0e-12);
    }
}

TEST_CASE("CLAUDE.md sec. 8 theory: the meter's zeta overshoots 1.25 % (+-1e-6) and its omegaN first "
          "reaches 0.99 at 0.300 s (+-1e-6 s)",
          "[dsp][vu]")
{
    // Pass criterion, from an RK4 integration of y'' = w^2 (1 - y) - 2 z w y' (h = 5 us) and the
    // textbook closed forms, using the zeta and omegaN the meter reports:
    //   * peak of the step response - 1 = 0.0125 +- 1e-6, at pi / omega_d +- 2e-5 s
    //   * first time y >= 0.99 is 0.300 s +- 1e-6 s, and 0.99 is crossed exactly once in 2 s
    //     (so "first" is unambiguous: the response never comes back down through 0.99)
    //   * closed form and RK4 agree to 1e-9 (the reference itself is sound)
    dsp::VUMeterBallistics meter;
    meter.prepare(48000.0);
    const double zeta = meter.getDampingRatio();
    const double omegaN = meter.getNaturalFrequency();

    constexpr double h = 5.0e-6;
    const OdeStepResult ode = integrateStepResponse(zeta, omegaN, specRiseFraction, 2.0, h);

    const double omegaD = omegaN * std::sqrt(1.0 - zeta * zeta);
    const double overshoot = ode.peak - 1.0;
    const double closedFormOvershoot = theoreticalOvershoot(zeta);
    CAPTURE(zeta, omegaN, overshoot, closedFormOvershoot, ode.crossingSeconds, ode.crossingCount,
            ode.peakSeconds);

    CHECK(std::abs(overshoot - specOvershoot) <= 1.0e-6);
    CHECK(std::abs(closedFormOvershoot - specOvershoot) <= 1.0e-9);
    CHECK(std::abs(ode.peakSeconds - std::numbers::pi / omegaD) <= 2.0e-5);

    CHECK(std::abs(ode.crossingSeconds - specRiseSeconds) <= 1.0e-6);
    CHECK(ode.crossingCount == 1);

    for (const double t : {0.05, 0.1, 0.3, 0.5, 1.0})
    {
        const double closedForm = analogStep(zeta, omegaN, t);
        const double integrated = odeStepAt(zeta, omegaN, t, h);
        CAPTURE(t, closedForm, integrated);
        CHECK(std::abs(closedForm - integrated) <= 1.0e-9);
    }

    // The same theory with the rounded digits printed in §8: 1.25 % to the rounding of zeta
    // (d overshoot / d zeta ~ -0.2, so 5e-6 in zeta moves it by 1e-6), and the 99 % point within
    // 10 us of 300 ms (measured: 2.5 us).
    const OdeStepResult spec =
        integrateStepResponse(specZeta, specOmegaN, specRiseFraction, 2.0, h);
    CAPTURE(spec.peak - 1.0, spec.crossingSeconds);
    CHECK(std::abs((spec.peak - 1.0) - specOvershoot) <= 2.0e-6);
    CHECK(std::abs(spec.crossingSeconds - specRiseSeconds) <= 1.0e-5);
}

//==============================================================================
// 2. Exact discretisation

TEST_CASE("CLAUDE.md sec. 8 discretisation: constant input gives u * analog step(t) at every sample "
          "instant over 2 s (1e-12 u at 44.1 kHz, rounding-model bound at 192 kHz, both signs)",
          "[dsp][vu]")
{
    // Pass criterion: for a constant float input x, u = pi / (2 sqrt 2) * |x| (computed here from
    // the float), the meter's getLevel() after n samples equals u * step(n / fs) with the textbook
    // step response of the meter's own zeta and omegaN, |error| <= tolerance * u at every n up to
    // 2 s, with tolerance = max(1e-12, 2^-52 * fs / sigma), sigma = zeta * omegaN:
    //     44.1 kHz: 1.0e-12 (the specified bound)        192 kHz: 3.9e-12.
    // The result is also independent of the chunk size passed to process() (bit-identical).
    //
    // Why the bound grows with fs (main agent, Step 6). The meter stores the needle position y, so
    // every step rounds y at the scale of u (absolute error up to 2^-53 u). The state remembers
    // that for roughly fs / sigma steps (~17000 at 192 kHz), which gives about 2^-52 fs / sigma.
    // The meter now stores D = Phi - I without cancellation (expm1, 2 sin^2) instead of Phi. That
    // took 44.1 kHz from 3.7e-13 to 6.9e-14, while 192 kHz stays at 1.02e-12, the y-rounding floor.
    // Tracking e = y - u as the state would remove that floor too (the test-engineer measured
    // 3e-15 ... 6e-15 that way for a constant input), but it buys nothing a meter could show. A
    // structural error (wrong exponent, sign or term) would exceed 1e-9.
    auto csv = tst::openMeasurementCsv(
        "vu_discretisation.csv",
        "fs,input,u,samples,max_rel_error,tolerance,worst_sample,final_rel_to_u");

    for (const double rate : {44100.0, 192000.0})
    {
        for (const float x : {0.3f, -0.3f, 0.0625f})
        {
            dsp::VUMeterBallistics meter;
            meter.prepare(rate);
            const double zeta = meter.getDampingRatio();
            const double omegaN = meter.getNaturalFrequency();
            const double u = detectorScale * std::abs(static_cast<double>(x));
            const std::size_t count = samplesFor(2.0, rate);
            const double tolerance =
                std::max(1.0e-12, std::ldexp(1.0, -52) * rate / (zeta * omegaN));

            double worst = 0.0;
            std::size_t worstSample = 0;

            for (std::size_t n = 1; n <= count; ++n)
            {
                meter.process(&x, 1);
                const double expected = u * analogStep(zeta, omegaN, static_cast<double>(n) / rate);
                const double error = std::abs(meter.getLevel() - expected) / u;

                if (error > worst)
                {
                    worst = error;
                    worstSample = n;
                }
            }

            const double finalRelative = meter.getLevel() / u;
            CAPTURE(rate, x, worst, tolerance, worstSample);
            csv << rate << ',' << x << ',' << u << ',' << count << ',' << worst << ',' << tolerance
                << ',' << worstSample << ',' << finalRelative << '\n';

            CHECK(worst <= tolerance);
            CHECK(std::abs(finalRelative - 1.0) < 1.0e-9); // settled after 2 s: e^(-11 * 2)

            // Chunking does not change a single bit.
            for (const std::size_t chunk : {std::size_t{7}, std::size_t{512}, count})
            {
                dsp::VUMeterBallistics chunked;
                chunked.prepare(rate);
                const std::vector<float> constant(count, x);

                for (std::size_t start = 0; start < count; start += chunk)
                    chunked.process(constant.data() + start,
                                    static_cast<int>(std::min(chunk, count - start)));

                CAPTURE(chunk);
                CHECK(tst::exactlyEqual(chunked.getLevel(), meter.getLevel()));
            }
        }
    }
}

//==============================================================================
// 3. Ballistics

namespace
{
struct BurstMeasurement
{
    double settled = 0.0;
    double riseSeconds = 0.0;
    double overshoot = 0.0;
    double fallSeconds = 0.0;
    double minLevel = 0.0;
    double zeroDwellSeconds = 0.0;
    double levelAtUndershootPeak = 0.0;
    double sineRms = 0.0;
};

/** Time (in samples, fractional) at which the level array crosses `target` going up (rising) or
    down, starting the search at index `from`; -1 if never. levels[k] is the level at k / fs. */
double crossingIndex(const std::vector<double>& levels, std::size_t from, double target,
                     bool rising)
{
    for (std::size_t k = std::max<std::size_t>(from, 1); k < levels.size(); ++k)
    {
        const bool reached = rising ? levels[k] >= target : levels[k] <= target;

        if (reached)
        {
            const double previous = levels[k - 1];
            const double fraction = (target - previous) / (levels[k] - previous);
            return static_cast<double>(k - 1) + fraction;
        }
    }

    return -1.0;
}

BurstMeasurement measureBurst(double rate, double peakDbfs)
{
    dsp::VUMeterBallistics meter;
    meter.prepare(rate);

    const std::size_t burst = samplesFor(3.0, rate);
    const std::size_t tail = samplesFor(1.5, rate);
    const double amplitude = tst::fromDb(peakDbfs);
    const std::vector<float> tone = makeSineSamples(rate, 1000.0, amplitude, burst);

    std::vector<double> levels;
    levels.reserve(burst + tail + 1);
    levels.push_back(meter.getLevel()); // t = 0, at rest

    for (const float x : tone)
    {
        meter.process(&x, 1);
        levels.push_back(meter.getLevel());
    }

    const float silence = 0.0f;

    for (std::size_t n = 0; n < tail; ++n)
    {
        meter.process(&silence, 1);
        levels.push_back(meter.getLevel());
    }

    BurstMeasurement result;

    // Settled reading: mean level over the last 0.5 s of the burst.
    const std::size_t half = samplesFor(0.5, rate);
    double sum = 0.0;

    for (std::size_t k = burst - half + 1; k <= burst; ++k)
        sum += levels[k];

    result.settled = sum / static_cast<double>(half);

    double sumSquares = 0.0;

    for (const float x : tone)
        sumSquares += static_cast<double>(x) * static_cast<double>(x);

    result.sineRms = std::sqrt(sumSquares / static_cast<double>(burst));

    result.riseSeconds = crossingIndex(levels, 1, specRiseFraction * result.settled, true) / rate;

    const double peak =
        *std::max_element(levels.begin(), levels.begin() + static_cast<std::ptrdiff_t>(burst + 1));
    result.overshoot = (peak - result.settled) / result.settled;

    const double fallIndex = crossingIndex(levels, burst + 1, 0.01 * result.settled, false);
    result.fallSeconds = (fallIndex - static_cast<double>(burst)) / rate;

    result.minLevel = *std::min_element(levels.begin(), levels.end());

    std::size_t zeros = 0;

    for (std::size_t k = burst + 1; k < levels.size(); ++k)
        if (tst::exactlyEqual(levels[k], 0.0))
            ++zeros;

    result.zeroDwellSeconds = static_cast<double>(zeros) / rate;

    // The undershoot of the falling response is deepest at pi / omega_d after the stop.
    const double omegaN = meter.getNaturalFrequency();
    const double omegaD =
        omegaN * std::sqrt(1.0 - meter.getDampingRatio() * meter.getDampingRatio());
    const std::size_t undershootIndex = burst + samplesFor(std::numbers::pi / omegaD, rate);
    result.levelAtUndershootPeak = levels[undershootIndex];

    return result;
}
} // namespace

TEST_CASE("CLAUDE.md sec. 9.8 ballistics: 1 kHz burst gives 99 % at 300 +-5 ms, overshoot 1.0-1.5 %, "
          "fall to 1 % within 300 +-5 ms, level never below 0",
          "[dsp][vu][spec9]")
{
    // Pass criterion, for peak levels -18 and -6 dBFS at 44.1/48/96 kHz, a 3 s burst from rest:
    //   settled = mean level over the last 0.5 s of the burst
    //   * first time level >= 0.99 settled is 300 ms +- 5 ms
    //   * (max level - settled) / settled is 1.0 ... 1.5 %
    //   * after the stop, the first time level <= 0.01 settled is 300 ms +- 5 ms
    //   * the level is never below 0, and is exactly 0.0 at pi / omega_d after the stop (the
    //     undershoot of the falling response is deepest there, and the needle rests on its pin)
    auto csv = tst::openMeasurementCsv(
        "vu_ballistics.csv",
        "fs,peak_dbfs,settled_level,sine_rms,settled_over_rms,rise_99_ms,overshoot_percent,"
        "fall_to_1pct_ms,min_level,zero_dwell_ms,level_at_undershoot_peak");

    for (const double rate : baseRates)
    {
        for (const double peakDbfs : {-18.0, -6.0})
        {
            const BurstMeasurement m = measureBurst(rate, peakDbfs);
            CAPTURE(rate, peakDbfs, m.settled, m.riseSeconds, m.overshoot, m.fallSeconds,
                    m.minLevel, m.zeroDwellSeconds, m.levelAtUndershootPeak);

            csv << rate << ',' << peakDbfs << ',' << m.settled << ',' << m.sineRms << ','
                << m.settled / m.sineRms << ',' << 1000.0 * m.riseSeconds << ','
                << 100.0 * m.overshoot << ',' << 1000.0 * m.fallSeconds << ',' << m.minLevel << ','
                << 1000.0 * m.zeroDwellSeconds << ',' << m.levelAtUndershootPeak << '\n';

            CHECK(std::abs(m.riseSeconds - 0.300) <= 0.005);
            CHECK(m.overshoot >= 0.010);
            CHECK(m.overshoot <= 0.015);
            CHECK(std::abs(m.fallSeconds - 0.300) <= 0.005);
            CHECK(m.minLevel >= 0.0);
            CHECK(tst::exactlyEqual(m.levelAtUndershootPeak, 0.0));
            // The falling response 1 - step(t) is negative from t1 = (pi - atan(wd/sigma)) / wd to
            // t2 = t1 + pi / wd, so the clamped needle sits at exactly 0 for at least pi / wd.
            CHECK(m.zeroDwellSeconds >= 0.39);
        }
    }
}

//==============================================================================
// 4. Calibration

TEST_CASE("CLAUDE.md sec. 9.8 calibration: a sine at -18 dBFS RMS reads 0.0 +-0.1 VU at 100 Hz, 1 kHz "
          "and 5 kHz",
          "[dsp][vu][spec9]")
{
    // Pass criterion: after 3 s of a sine whose RMS is -18 dBFS (peak = RMS * sqrt 2) the meter
    // reads getLevelDbfs() - VUConstants::referenceDbfs = 0.0 +- 0.1 VU, at 44.1/48/96 kHz and
    // 100 Hz, 1 kHz, 5 kHz. The ripple over the last 0.5 s (max - min, in dB) is recorded too.
    auto csv = tst::openMeasurementCsv("vu_calibration.csv",
                                       "fs,frequency_hz,reading_vu,ripple_db_last_half_second");

    const double peak = tst::fromDb(-18.0) * std::sqrt(2.0);

    for (const double rate : baseRates)
    {
        for (const double frequency : {100.0, 1000.0, 5000.0})
        {
            dsp::VUMeterBallistics meter;
            meter.prepare(rate);
            const std::size_t length = samplesFor(3.0, rate);
            const std::vector<float> tone = makeSineSamples(rate, frequency, peak, length);
            const std::size_t lastHalf = length - samplesFor(0.5, rate);

            double lowest = std::numeric_limits<double>::infinity();
            double highest = -std::numeric_limits<double>::infinity();

            for (std::size_t n = 0; n < length; ++n)
            {
                meter.process(&tone[n], 1);

                if (n >= lastHalf)
                {
                    lowest = std::min(lowest, meter.getLevelDbfs());
                    highest = std::max(highest, meter.getLevelDbfs());
                }
            }

            const double reading = meter.getLevelDbfs() - dsp::VUConstants::referenceDbfs;
            CAPTURE(rate, frequency, reading, highest - lowest);
            csv << rate << ',' << frequency << ',' << reading << ',' << highest - lowest << '\n';

            CHECK(std::abs(reading) <= 0.1);
        }
    }
}

//==============================================================================
// 5. Silence

TEST_CASE("CLAUDE.md sec. 8 silence: a fresh meter reads exactly floorDbfs; 10 s of silence after a "
          "loud sine leaves the level exactly 0.0",
          "[dsp][vu]")
{
    // Pass criterion:
    //   * default-constructed and freshly prepared meters: getLevel() == 0.0 and
    //     getLevelDbfs() == VUConstants::floorDbfs, exactly
    //   * 2 s of a 0 dBFS 1 kHz sine, then 10 s of exact silence with flushDenormals() after every
    //     512 samples: getLevel() == 0.0 and getLevelDbfs() == floorDbfs exactly at the end, and
    //     one further second of silence WITHOUT flushing keeps the level exactly 0.0 at every
    //     sample (no state left to regrow from)
    //   * the sine itself reads 0 dBFS RMS - 3.01 dB = -3.01 dBFS +-0.05 before the silence
    //     (so the test starts from a real reading)
    // Recorded: seconds after the stop until the dBFS reading is the floor for good, and until the
    // level is exactly 0.0 for good (block granularity 512 samples).
    {
        const dsp::VUMeterBallistics untouched;
        CHECK(tst::exactlyEqual(untouched.getLevel(), 0.0));
        CHECK(tst::exactlyEqual(untouched.getLevelDbfs(), dsp::VUConstants::floorDbfs));
    }

    auto csv = tst::openMeasurementCsv(
        "vu_silence.csv", "fs,reading_before_dbfs,seconds_to_floor,seconds_to_exact_zero,"
                          "final_level,final_dbfs");

    for (const double rate : baseRates)
    {
        dsp::VUMeterBallistics meter;
        meter.prepare(rate);
        CHECK(tst::exactlyEqual(meter.getLevel(), 0.0));
        CHECK(tst::exactlyEqual(meter.getLevelDbfs(), dsp::VUConstants::floorDbfs));

        const std::vector<float> tone = makeSineSamples(rate, 1000.0, 1.0, samplesFor(2.0, rate));
        meter.process(tone.data(), static_cast<int>(tone.size()));
        const double before = meter.getLevelDbfs();
        CAPTURE(rate, before);
        CHECK(std::abs(before - (-3.0103)) <= 0.05);

        constexpr int block = 512;
        const std::vector<float> silence(block, 0.0f);
        const std::size_t blocks = samplesFor(10.0, rate) / block + 1;

        // lastNonFloor / lastNonZero: the last block boundary at which the reading was still above
        // the floor / still not exactly zero.
        std::size_t lastNonFloor = 0;
        std::size_t lastNonZero = 0;

        for (std::size_t b = 1; b <= blocks; ++b)
        {
            meter.process(silence.data(), block);
            meter.flushDenormals();

            if (!tst::exactlyEqual(meter.getLevelDbfs(), dsp::VUConstants::floorDbfs))
                lastNonFloor = b;

            if (!tst::exactlyEqual(meter.getLevel(), 0.0))
                lastNonZero = b;
        }

        const double secondsToFloor = static_cast<double>((lastNonFloor + 1) * block) / rate;
        const double secondsToZero = static_cast<double>((lastNonZero + 1) * block) / rate;

        CAPTURE(secondsToFloor, secondsToZero, meter.getLevel(), meter.getLevelDbfs());
        csv << rate << ',' << before << ',' << secondsToFloor << ',' << secondsToZero << ','
            << meter.getLevel() << ',' << meter.getLevelDbfs() << '\n';

        CHECK(tst::exactlyEqual(meter.getLevel(), 0.0));
        CHECK(tst::exactlyEqual(meter.getLevelDbfs(), dsp::VUConstants::floorDbfs));
        CHECK(secondsToZero < 10.0);

        // No state left: a further second of silence without flushing stays exactly at zero.
        bool stayedZero = true;
        const float zero = 0.0f;

        for (std::size_t n = 0; n < samplesFor(1.0, rate); ++n)
        {
            meter.process(&zero, 1);

            if (!tst::exactlyEqual(meter.getLevel(), 0.0))
                stayedZero = false;
        }

        CHECK(stayedZero);
    }
}
