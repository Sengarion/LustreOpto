// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §5.2/§5.5 (DC blockers after the Neve and M6 cores) and §9.10 (states reach exactly
// 0.0): DcBlocker, the direct-form-I first-order high-pass s / (s + wc) in Source/dsp/DSPCommon.h.
//
// Expected values come from the analog prototype H(s) = s / (s + wc) seen through the bilinear
// transform with s = K (1 - z^-1) / (1 + z^-1), K = wc / tan(pi fc / fs): the digital response at f
// equals the analog one at the warped ratio r = tan(pi f / fs) / tan(pi fc / fs), i.e.
// H = j r / (1 + j r). In closed form b = 1 / (1 + t) and p = (1 - t) / (1 + t), t = tan(pi fc /
// fs).
//
// Pass criteria, for corners 5 Hz, 20 Hz and 1 kHz at fs = 44100, 192000 and 384000 (responses
// measured from the impulse response of process(), tail < 1e-12):
//   * coefficients: b and p equal the closed forms above within 1e-14 relative
//   * |H(fc)| = -3.0103 dB within 1e-6 dB; phase at fc is +45 degrees within 1e-6
//   * |H(0)| < 1e-9 (a DC blocker) and |H(Nyquist) - 1| < 1e-9
//   * the complete complex response (60 log-spaced points up to 0.49 fs) matches j r / (1 + j r)
//     within 1e-9 absolute
//   * design frequencies are clamped to 0.45 fs (a 30 kHz corner at 44.1 kHz gives the same
//     coefficients as 0.45 fs)
// Pass criteria, exact zero:
//   * a constant input of 0.37 followed by flushDenormals() every 512 samples gives an output that
//     becomes exactly 0.0 and stays 0.0 until the end of 10 s, at fs = 44100, 48000 and 192000. The
//     predicted time is ln(0.37 b / 1e-20) / (-ln p) samples (the geometric decay y_n = 0.37 b p^n
//     meets the 1e-20 floor), rounded up to the next 512-sample flush; the measured time is within
//     one flush block of it. No state or output is ever subnormal. Without flushing (control) the
//     output is still non-zero after 10 s.
//   * flushDenormals() zeroes x1 and y1 below 1e-20 and leaves values of 1e-19 and above alone;
//     reset() zeroes both.
// Raw numbers go to build/measurements/dc_blocker_response.csv and dc_blocker_zero.csv.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
dsp::DcBlocker makeBlocker(double cornerHz, double rate)
{
    dsp::DcBlocker blocker;
    blocker.setCornerHz(cornerHz, rate);
    return blocker;
}

double relativeDifference(double a, double b)
{
    return std::abs(a - b) / std::abs(b);
}
} // namespace

TEST_CASE("DSP 5.2/5.5 DcBlocker: -3.0103 dB at the corner, 0 at DC, 1 at Nyquist, matches "
          "s/(s+wc) under the BLT",
          "[dsp][models]")
{
    auto csv = tst::openMeasurementCsv(
        "dc_blocker_response.csv",
        "fs,corner_Hz,b_over_closed_form,p_over_closed_form,gain_at_corner_dB,phase_at_corner_deg,"
        "abs_H_DC,abs_H_Nyquist_minus_1,max_abs_error_vs_prototype,tail_magnitude");
    REQUIRE(csv.is_open());

    for (const double rate : {44100.0, 192000.0, 384000.0})
    {
        for (const double corner : {5.0, 20.0, 1000.0})
        {
            const dsp::DcBlocker blocker = makeBlocker(corner, rate);

            // Closed-form coefficients.
            const double t = std::tan(tst::pi * corner / rate);
            const double bExpected = 1.0 / (1.0 + t);
            const double pExpected = (1.0 - t) / (1.0 + t);

            const std::vector<double> h = tst::impulseResponse(blocker, 1.0e-17, 8'000'000, 64);
            const double tail = tst::tailMagnitude(h);

            // DC, Nyquist, the corner and 60 log-spaced points up to 0.49 fs.
            std::vector<double> frequencies = {0.0, rate / 2.0, corner};

            for (int i = 0; i < 60; ++i)
                frequencies.push_back(1.0e-5 * rate * std::pow(0.49 / 1.0e-5, i / 59.0));

            double worstError = 0.0;

            for (const double f : frequencies)
            {
                const tst::Complex measured = tst::responseAt(h, f, rate);
                const tst::Complex jr(0.0, tst::warpRatio(f, corner, rate));
                const tst::Complex expected = f > 0.0 && f < rate / 2.0 ? jr / (1.0 + jr)
                                              : f > 0.0                 ? tst::Complex(1.0, 0.0)
                                                                        : tst::Complex(0.0, 0.0);
                worstError = std::max(worstError, std::abs(measured - expected));
            }

            const tst::Complex atCorner = tst::responseAt(h, corner, rate);
            const double cornerDb = tst::toDb(std::abs(atCorner));
            const double cornerPhase = std::arg(atCorner) * 180.0 / tst::pi;
            const double dcMagnitude = std::abs(tst::responseAt(h, 0.0, rate));
            const double nyquistError =
                std::abs(std::abs(tst::responseAt(h, rate / 2.0, rate)) - 1.0);

            csv << rate << ',' << corner << ',' << blocker.b / bExpected << ','
                << blocker.p / pExpected << ',' << cornerDb << ',' << cornerPhase << ','
                << dcMagnitude << ',' << nyquistError << ',' << worstError << ',' << tail << '\n';

            INFO("fs " << rate << ", corner " << corner << " Hz: gain at corner " << cornerDb
                       << " dB, phase " << cornerPhase << " deg, |H(DC)| " << dcMagnitude
                       << ", |H(Nyquist)| - 1 = " << nyquistError << ", worst error vs prototype "
                       << worstError << ", tail " << tail);
            CHECK(tail < 1.0e-12);
            CHECK(relativeDifference(blocker.b, bExpected) <= 1.0e-14);
            CHECK(relativeDifference(blocker.p, pExpected) <= 1.0e-14);
            CHECK(std::abs(cornerDb - (-3.0102999566398120)) <= 1.0e-6);
            CHECK(std::abs(cornerPhase - 45.0) <= 1.0e-6);
            CHECK(dcMagnitude < 1.0e-9);
            CHECK(nyquistError < 1.0e-9);
            CHECK(worstError < 1.0e-9);
        }
    }
}

TEST_CASE("DSP 4 DcBlocker clamps its corner to 0.45 fs", "[dsp][models]")
{
    const dsp::DcBlocker clamped = makeBlocker(30000.0, 44100.0);
    const dsp::DcBlocker limit = makeBlocker(0.45 * 44100.0, 44100.0);

    CHECK(tst::exactlyEqual(clamped.b, limit.b));
    CHECK(tst::exactlyEqual(clamped.p, limit.p));
    CHECK(clamped.p > -1.0);
    CHECK(clamped.p < 1.0);
}

namespace
{
struct ZeroRun
{
    long long firstZeroSample = -1; ///< first n from which every later output is exactly 0.0
    long long lastNonZero = -1;
    long long subnormalSeen = 0;
    double outputAtEnd = 0.0;
};

ZeroRun runConstantInput(dsp::DcBlocker blocker, double rate, double input, double seconds,
                         bool flush)
{
    const auto total = static_cast<long long>(std::llround(seconds * rate));
    ZeroRun result;

    for (long long n = 0; n < total; ++n)
    {
        const double y = blocker.process(input);

        if (!tst::exactlyEqual(y, 0.0))
            result.lastNonZero = n;

        if (std::fpclassify(y) == FP_SUBNORMAL)
            ++result.subnormalSeen;

        result.outputAtEnd = y;

        if (flush && (n + 1) % 512 == 0)
        {
            blocker.flushDenormals();

            if (std::fpclassify(blocker.y1) == FP_SUBNORMAL ||
                std::fpclassify(blocker.x1) == FP_SUBNORMAL)
                ++result.subnormalSeen;
        }
    }

    result.firstZeroSample = result.lastNonZero + 1;
    return result;
}
} // namespace

TEST_CASE("DSP 9.10 DcBlocker: a constant input reaches exactly 0.0 output with flushDenormals() "
          "every 512 samples",
          "[dsp][models][spec9]")
{
    constexpr double input = 0.37;
    constexpr double corner = 5.0;

    auto csv = tst::openMeasurementCsv(
        "dc_blocker_zero.csv",
        "fs,corner_Hz,input,flush,first_exact_zero_sample,first_exact_zero_s,predicted_s,"
        "last_nonzero_sample,subnormal_seen,output_at_10s");
    REQUIRE(csv.is_open());

    for (const double rate : {44100.0, 48000.0, 192000.0})
    {
        const dsp::DcBlocker blocker = makeBlocker(corner, rate);

        // y_n = input * b * p^n; the 1e-20 floor is met at n = ln(input b / 1e-20) / (-ln p), and
        // the flush that zeroes y1 comes at the next multiple of 512 samples.
        const double t = std::tan(tst::pi * corner / rate);
        const double b = 1.0 / (1.0 + t);
        const double p = (1.0 - t) / (1.0 + t);
        const double crossing = std::log(input * b / dsp::denormalFloor) / -std::log(p);
        const double flushedAt = std::ceil((crossing + 1.0) / 512.0) * 512.0;
        const double predictedSeconds = flushedAt / rate;

        const ZeroRun flushed = runConstantInput(blocker, rate, input, 10.0, true);
        const ZeroRun control = runConstantInput(blocker, rate, input, 10.0, false);

        const double measuredSeconds = static_cast<double>(flushed.firstZeroSample) / rate;

        csv << rate << ',' << corner << ',' << input << ",every_512," << flushed.firstZeroSample
            << ',' << measuredSeconds << ',' << predictedSeconds << ',' << flushed.lastNonZero
            << ',' << flushed.subnormalSeen << ',' << flushed.outputAtEnd << '\n';
        csv << rate << ',' << corner << ',' << input << ",never," << control.firstZeroSample << ','
            << static_cast<double>(control.firstZeroSample) / rate << ",," << control.lastNonZero
            << ',' << control.subnormalSeen << ',' << control.outputAtEnd << '\n';

        INFO("fs " << rate << ": output exactly 0.0 from sample " << flushed.firstZeroSample << " ("
                   << measuredSeconds << " s), predicted " << predictedSeconds << " s; control "
                   << "(no flush) output at 10 s " << control.outputAtEnd);
        CHECK(flushed.lastNonZero >= 0); // it really was excited
        CHECK(flushed.firstZeroSample < static_cast<long long>(10.0 * rate));
        CHECK(tst::exactlyEqual(flushed.outputAtEnd, 0.0));
        CHECK(std::abs(measuredSeconds - predictedSeconds) <= 513.0 / rate);
        CHECK(flushed.subnormalSeen == 0);
        CHECK(!tst::exactlyEqual(control.outputAtEnd, 0.0));
    }
}

TEST_CASE("DSP 3.4 DcBlocker flushDenormals() zeroes states below 1e-20, reset() zeroes both",
          "[dsp][models]")
{
    for (const double sign : {1.0, -1.0})
    {
        dsp::DcBlocker blocker = makeBlocker(5.0, 48000.0);

        blocker.x1 = sign * 1.0e-25;
        blocker.y1 = sign * 5.0e-21;
        blocker.flushDenormals();
        CHECK(tst::exactlyEqual(blocker.x1, 0.0));
        CHECK(tst::exactlyEqual(blocker.y1, 0.0));

        blocker.x1 = sign * 1.0e-19;
        blocker.y1 = sign * 0.25;
        blocker.flushDenormals();
        CHECK(tst::exactlyEqual(blocker.x1, sign * 1.0e-19));
        CHECK(tst::exactlyEqual(blocker.y1, sign * 0.25));

        blocker.reset();
        CHECK(tst::exactlyEqual(blocker.x1, 0.0));
        CHECK(tst::exactlyEqual(blocker.y1, 0.0));
        CHECK(tst::exactlyEqual(blocker.process(0.0), 0.0));
    }
}
