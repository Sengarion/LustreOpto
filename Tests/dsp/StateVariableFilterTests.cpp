// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §9.13 (first bullet) and §5.7: StateVariableFilter (Simper / Zavalishin TPT SVF).
//
// Reference (textbook, not read from DSPCommon.h): with w = 2 pi f_c, k = 1 / Q and s = j x w,
// where
//     x = tan(pi f / fs) / tan(pi f_c / fs)
// is the bilinear-transform frequency map prewarped at f_c (the digital response at f equals the
// analog response at f_a = f_c x),
//     low-pass   LP = w^2 / (s^2 + k w s + w^2)   = 1 / (1 - x^2 + j k x)
//     band-pass  BP = k w s / (s^2 + k w s + w^2) = j k x / (1 - x^2 + j k x)     (normalised)
//     high-pass  HP = s^2 / (s^2 + k w s + w^2)   = -x^2 / (1 - x^2 + j k x)
// and LP + BP + HP = 1 identically.
//
// Pass criteria:
//   * Response: the DFT of the measured impulse response of each output (run until it has decayed,
//     tail < 1e-13) equals the reference at DC, f_c/8, f_c/2, f_c, 2 f_c, 8 f_c, 0.05 / 0.2 / 0.4 /
//     0.45 fs and Nyquist, for processing rates 44.1, 48, 96, 192, 384, 768 kHz, 1.536 and 3.072
//     MHz, f_c = 20 Hz, 100 Hz, 1 kHz, 5 kHz, 0.1 fs, 0.3 fs and a request above the clamp (0.49
//     fs), and Q = 0.618, 0.7071, 2. Error metric  |H_measured - H_reference| / max(|H_reference|,
//     1e-3) < 1e-9. The floor of 1e-3 turns the metric into an absolute 1e-12 in the deep stop
//     band, where the DFT of a multi-million-sample double-precision impulse response cannot
//     resolve more.
//   * The normalised band-pass is 0 dB (|BP| - 1 < 1e-9) with a phase below 1e-9 rad at f_c.
//   * The three outputs sum to the input to 1e-14 (white noise): LP + BP + HP = x.
//   * Clamp: a corner above 0.45 fs gives coefficients bit-identical to those of 0.45 fs; a corner
//     of 0 gives finite coefficients identical to the 1 mHz lower clamp.
//   * Denormals: after 1 s of full-scale noise and then 10 s of silence with flushDenormals() every
//     512 samples, ic1 and ic2 are exactly 0.0 and the outputs are exactly 0.0.
// Raw numbers: build/measurements/state_variable_response.csv, state_variable_flush.csv.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "StreamingDft.h"
#include "dsp/DSPCommon.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
using Complex = tst::Complex;

constexpr double golden = 0.618033988749894848;

struct Reference
{
    Complex lowpass;
    Complex bandpass;
    Complex highpass;
};

Reference referenceAt(double f, double fc, double q, double rate)
{
    const double k = 1.0 / q;

    if (tst::exactlyEqual(2.0 * f, rate)) // Nyquist: x -> infinity
        return {0.0, 0.0, 1.0};

    const double x = tst::warpRatio(f, fc, rate);
    const Complex den = Complex(1.0 - x * x, k * x);
    return {1.0 / den, Complex(0.0, k * x) / den, -x * x / den};
}

double relativeError(Complex measured, Complex expected)
{
    return std::abs(measured - expected) / std::max(std::abs(expected), 1.0e-3);
}

struct Probe
{
    double frequency;
    tst::DftPhasor phasor;
    Complex lowpass{0.0, 0.0};
    Complex bandpass{0.0, 0.0};
    Complex highpass{0.0, 0.0};
};

struct CaseResult
{
    double worstLowpass = 0.0;
    double worstBandpass = 0.0;
    double worstHighpass = 0.0;
    double tail = 0.0;
    Complex bandpassAtCentre;
};

CaseResult measureCase(double rate, double requestedFc, double usedFc, double q)
{
    const auto coeffs = dsp::makeStateVariable(requestedFc, q, rate);
    dsp::StateVariableFilter filter;
    filter.setCoefficients(coeffs);

    std::vector<double> frequencies = {0.0,          usedFc / 8.0, usedFc / 2.0, usedFc,
                                       2.0 * usedFc, 8.0 * usedFc, 0.05 * rate,  0.2 * rate,
                                       0.4 * rate,   0.45 * rate,  0.5 * rate};
    frequencies.erase(std::remove_if(frequencies.begin(), frequencies.end(),
                                     [rate](double f) { return f > 0.5 * rate; }),
                      frequencies.end());

    std::vector<Probe> probes;
    probes.reserve(frequencies.size());

    for (const double f : frequencies)
        probes.push_back({f, tst::DftPhasor(f, rate)});

    // Decay: poles at Re(s) = -pi f_c / Q, so e^{-39} ~ 1e-17 after 39 / (pi f_c / Q) seconds.
    const auto length = static_cast<std::size_t>(39.0 * q / (tst::pi * usedFc) * rate) + 2000;
    CaseResult result;

    for (std::size_t n = 0; n < length; ++n)
    {
        const auto out = filter.process(n == 0 ? 1.0 : 0.0);

        if (n + 64 >= length)
            result.tail = std::max({result.tail, std::abs(out.lowpass), std::abs(out.bandpass),
                                    std::abs(out.highpass)});

        for (auto& p : probes)
        {
            const Complex w = p.phasor.next();
            p.lowpass += out.lowpass * w;
            p.bandpass += out.bandpass * w;
            p.highpass += out.highpass * w;
        }
    }

    for (const auto& p : probes)
    {
        const auto ref = referenceAt(p.frequency, usedFc, q, rate);
        result.worstLowpass = std::max(result.worstLowpass, relativeError(p.lowpass, ref.lowpass));
        result.worstBandpass =
            std::max(result.worstBandpass, relativeError(p.bandpass, ref.bandpass));
        result.worstHighpass =
            std::max(result.worstHighpass, relativeError(p.highpass, ref.highpass));

        if (tst::exactlyEqual(p.frequency, usedFc))
            result.bandpassAtCentre = p.bandpass;
    }

    return result;
}
} // namespace

TEST_CASE("DSP 9.13 StateVariableFilter LP/BP/HP equal the prewarped bilinear transform of the "
          "analog prototypes, 44.1 kHz ... 3.072 MHz, Q 0.618 / 0.7071 / 2 (< 1e-9)",
          "[dsp][svf][spec9]")
{
    constexpr double tolerance = 1.0e-9;
    const double rates[] = {44100.0,  48000.0,  96000.0,   192000.0,
                            384000.0, 768000.0, 1536000.0, 3072000.0};
    const double qs[] = {golden, 0.7071067811865476, 2.0};

    auto csv = tst::openMeasurementCsv(
        "state_variable_response.csv",
        "fs,fc_requested,fc_used,Q,worst_lowpass,worst_bandpass,worst_highpass,"
        "bandpass_at_fc_magnitude_dB,bandpass_at_fc_phase_rad,tail");
    REQUIRE(csv.is_open());

    double worst = 0.0;
    double worstCentreDb = 0.0;
    double worstCentrePhase = 0.0;
    int cases = 0;

    for (const double rate : rates)
    {
        const double clamp = 0.45 * rate;
        const double requests[] = {20.0,       100.0,      1000.0,     5000.0,
                                   0.1 * rate, 0.3 * rate, 0.49 * rate};

        for (const double requested : requests)
        {
            const double used = std::min(requested, clamp);

            for (const double q : qs)
            {
                const auto r = measureCase(rate, requested, used, q);
                const double centreDb = tst::toDb(std::abs(r.bandpassAtCentre));
                const double centrePhase = std::arg(r.bandpassAtCentre);

                csv << rate << ',' << requested << ',' << used << ',' << q << ',' << r.worstLowpass
                    << ',' << r.worstBandpass << ',' << r.worstHighpass << ',' << centreDb << ','
                    << centrePhase << ',' << r.tail << '\n';

                INFO("fs " << rate << " fc " << requested << " (used " << used << ") Q " << q);
                CHECK(r.tail < 1.0e-13);
                CHECK(r.worstLowpass < tolerance);
                CHECK(r.worstBandpass < tolerance);
                CHECK(r.worstHighpass < tolerance);

                // Normalised band-pass: exactly 0 dB, 0 degrees at f_c.
                CHECK(std::abs(std::abs(r.bandpassAtCentre) - 1.0) < 1.0e-9);
                CHECK(std::abs(centrePhase) < 1.0e-9);

                worst = std::max({worst, r.worstLowpass, r.worstBandpass, r.worstHighpass});
                worstCentreDb = std::max(worstCentreDb, std::abs(centreDb));
                worstCentrePhase = std::max(worstCentrePhase, std::abs(centrePhase));
                ++cases;
            }
        }
    }

    INFO("cases " << cases << ", worst relative error " << worst << ", worst |BP(fc)| deviation "
                  << worstCentreDb << " dB, worst BP(fc) phase " << worstCentrePhase << " rad");
    CHECK(cases > 100);
}

TEST_CASE("DSP 9.13 StateVariableFilter outputs sum to the input: LP + BP + HP = x (1e-14)",
          "[dsp][svf][spec9]")
{
    tst::DeterministicNoise noise(0x5AFEULL);

    for (const double rate : {48000.0, 768000.0, 3072000.0})
    {
        for (const double q : {golden, 2.0})
        {
            dsp::StateVariableFilter filter;
            filter.setCoefficients(dsp::makeStateVariable(120.0, q, rate));
            double worst = 0.0;

            for (int n = 0; n < 200000; ++n)
            {
                const double x = noise.next();
                const auto out = filter.process(x);
                worst = std::max(worst, std::abs(out.lowpass + out.bandpass + out.highpass - x));
            }

            INFO("fs " << rate << " Q " << q << ": worst |LP + BP + HP - x| = " << worst);
            CHECK(worst < 1.0e-14);
        }
    }
}

TEST_CASE("DSP 9.13 StateVariableFilter design clamps the corner to [1 mHz, 0.45 fs] and k = 1 / Q",
          "[dsp][svf][spec9]")
{
    for (const double rate : {44100.0, 48000.0, 192000.0, 3072000.0})
    {
        for (const double q : {golden, 2.0})
        {
            const auto reference = dsp::makeStateVariable(0.45 * rate, q, rate);

            for (const double request : {0.4500001 * rate, 0.49 * rate, 0.6 * rate, 5.0 * rate})
            {
                const auto c = dsp::makeStateVariable(request, q, rate);
                INFO("fs " << rate << " request " << request);
                CHECK(tst::exactlyEqual(c.k, reference.k));
                CHECK(tst::exactlyEqual(c.a1, reference.a1));
                CHECK(tst::exactlyEqual(c.a2, reference.a2));
                CHECK(tst::exactlyEqual(c.a3, reference.a3));
            }

            CHECK_THAT(reference.k, Catch::Matchers::WithinRel(1.0 / q, 1.0e-15));

            const auto low = dsp::makeStateVariable(1.0e-3, q, rate);

            for (const double request : {0.0, -5.0, 1.0e-6})
            {
                const auto c = dsp::makeStateVariable(request, q, rate);
                CHECK(std::isfinite(c.a1));
                CHECK(std::isfinite(c.a2));
                CHECK(std::isfinite(c.a3));
                CHECK(tst::exactlyEqual(c.a1, low.a1));
                CHECK(tst::exactlyEqual(c.a2, low.a2));
                CHECK(tst::exactlyEqual(c.a3, low.a3));
            }
        }
    }

    // The clamp shows in the response: a request above 0.45 fs peaks (BP = 1) at 0.45 fs.
    const double rate = 44100.0;
    const auto r = measureCase(rate, 0.49 * rate, 0.45 * rate, golden);
    CHECK(std::abs(std::abs(r.bandpassAtCentre) - 1.0) < 1.0e-9);
}

TEST_CASE("DSP 9.13 StateVariableFilter: ic1 and ic2 reach exactly 0.0 after noise then silence "
          "with flushDenormals() every 512 samples",
          "[dsp][svf][spec9]")
{
    struct Case
    {
        double rate;
        double fc;
        double q;
    };

    const Case cases[] = {{48000.0, 100.0, golden},
                          {192000.0, 25.0, 2.0},
                          {768000.0, 40.0, golden},
                          {3072000.0, 20.0, 2.0},
                          {3072000.0, 5000.0, 0.7071}};

    auto csv = tst::openMeasurementCsv("state_variable_flush.csv",
                                       "fs,fc,Q,silence_samples_to_zero_state,seconds");
    REQUIRE(csv.is_open());

    for (const auto& c : cases)
    {
        dsp::StateVariableFilter filter;
        filter.setCoefficients(dsp::makeStateVariable(c.fc, c.q, c.rate));
        tst::DeterministicNoise noise(0xF1A5ULL);

        constexpr std::size_t block = 512;
        const auto noiseSamples = static_cast<std::size_t>(c.rate);
        const auto silenceSamples = static_cast<std::size_t>(10.0 * c.rate);

        for (std::size_t n = 0; n < noiseSamples; n += block)
        {
            for (std::size_t i = 0; i < block; ++i)
                filter.process(noise.next());

            filter.flushDenormals();
        }

        long long zeroAt = -1;
        long long lastNonZeroOutput = -1;

        for (std::size_t n = 0; n < silenceSamples; n += block)
        {
            for (std::size_t i = 0; i < block; ++i)
            {
                const auto out = filter.process(0.0);

                if (!tst::exactlyEqual(out.lowpass, 0.0) || !tst::exactlyEqual(out.bandpass, 0.0) ||
                    !tst::exactlyEqual(out.highpass, 0.0))
                    lastNonZeroOutput = static_cast<long long>(n + i);
            }

            filter.flushDenormals();

            if (zeroAt < 0 && tst::exactlyEqual(filter.ic1, 0.0) &&
                tst::exactlyEqual(filter.ic2, 0.0))
                zeroAt = static_cast<long long>(n + block);
        }

        INFO("fs " << c.rate << " fc " << c.fc << " Q " << c.q << ": states zero after " << zeroAt
                   << " silent samples (" << static_cast<double>(zeroAt) / c.rate << " s)");
        csv << c.rate << ',' << c.fc << ',' << c.q << ',' << zeroAt << ','
            << static_cast<double>(zeroAt) / c.rate << '\n';

        CHECK(tst::exactlyEqual(filter.ic1, 0.0));
        CHECK(tst::exactlyEqual(filter.ic2, 0.0));
        CHECK(zeroAt >= 0);
        CHECK(lastNonZeroOutput < zeroAt);
        CHECK(std::fpclassify(filter.ic1) != FP_SUBNORMAL);
    }
}
