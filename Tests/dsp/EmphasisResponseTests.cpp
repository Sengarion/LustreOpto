// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §5.1 (shelving pair: DC gain G, 0 dB at HF, +6 dB/oct in between; one shared
// bilinear constant K, prewarped at sqrt(f_z f_p)). DynSat's tape model left with
// makeHighFrequencyEmphasis (DECISIONS 2026-11-24).
//
// The digital response of `pre` is measured from its impulse response (a direct DFT; the response
// is run until the tail is below 1e-15 and the tail is asserted < 1e-12).
//
// Pass criteria, at fs = 44100 and at 96000 x 8 = 768000:
//   * |H_pre(DC)| equals the required gain G within 0.001 dB
//   * |H_pre(Nyquist)| equals the required HF gain 1 within 1e-6 dB. This is exact for any
//     bilinear transform (z = -1 <-> s = infinity).
//   * at f0 = sqrt(f_z f_p) the digital magnitude equals the analog |H(j w0)| within 1e-6
//     relative (exact prewarping)
//   * the complete response matches the analog prototype seen through the BLT frequency map at
//     many frequencies, within 1e-6 relative
//   * H_pre(f) * H_de(f) = 1 (complex) at a set of frequencies, within 1e-9
// Raw numbers go to build/measurements/emphasis_response.csv.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <cmath>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

TEST_CASE("DSP 5.1/5.7 emphasis magnitudes match the analog prototype", "[dsp]")
{
    const double rates[] = {44100.0, 96000.0 * 8.0};
    const double probeHz[] = {1.0,   3.0,    10.0,   30.0,   50.0,    100.0,  200.0,
                              500.0, 1000.0, 3000.0, 6000.0, 10000.0, 15000.0};

    auto csv = tst::openMeasurementCsv(
        "emphasis_response.csv",
        "model,fs,ir_length,dc_dB,nyquist_dB,f0_Hz,f0_dB,f0_expected_dB,max_rel_err_vs_prototype,"
        "max_abs_err_pre_times_de_minus_1");
    REQUIRE(csv.is_open());

    for (const double rate : rates)
    {
        for (const auto& model : tst::shelfModels())
        {
            CAPTURE(model.name, rate);

            const auto pair = model.design(rate);
            const auto hPre = tst::impulseResponse(tst::makeSection(pair.pre));
            const auto hDe = tst::impulseResponse(tst::makeSection(pair.de));

            // The IR is long enough only if its tail has died away (spec for this test: 1e-12).
            REQUIRE(tst::tailMagnitude(hPre) < 1.0e-12);
            REQUIRE(tst::tailMagnitude(hDe) < 1.0e-12);

            // DC and Nyquist.
            const double dcDb = tst::toDb(std::abs(tst::responseAt(hPre, 0.0, rate)));
            const double nyquistDb = tst::toDb(std::abs(tst::responseAt(hPre, 0.5 * rate, rate)));
            const double dcExpectedDb = tst::toDb(model.dcGain);
            const double nyquistExpectedDb = tst::toDb(model.nyquistGain);

            CAPTURE(dcDb, dcExpectedDb, nyquistDb, nyquistExpectedDb);
            CHECK(std::abs(dcDb - dcExpectedDb) < 1.0e-3);
            CHECK(std::abs(nyquistDb - nyquistExpectedDb) < 1.0e-6);

            // Prewarp frequency: the digital magnitude equals the analog |H(j w0)|.
            const double f0 = std::sqrt(model.zeroHz * model.poleHz);
            const double w0 = 2.0 * tst::pi * f0;
            const double wz = 2.0 * tst::pi * model.zeroHz;
            const double wp = 2.0 * tst::pi * model.poleHz;
            const double analogMagnitude =
                model.hfGain * std::sqrt((w0 * w0 + wz * wz) / (w0 * w0 + wp * wp));
            const double digitalMagnitude = std::abs(tst::responseAt(hPre, f0, rate));

            CAPTURE(f0, analogMagnitude, digitalMagnitude);
            CHECK(std::abs(digitalMagnitude / analogMagnitude - 1.0) < 1.0e-6);

            // Whole response against the prototype through the BLT frequency map, and the
            // pre * de = 1 identity (magnitude and phase), over a set of frequencies including
            // DC and Nyquist.
            double maxRelErr = 0.0;
            double maxProductErr = 0.0;

            std::vector<double> frequencies = {0.0, 0.5 * rate};

            for (const double f : probeHz)
                if (f < dsp::maxDesignFrequencyRatio * rate)
                    frequencies.push_back(f);

            frequencies.push_back(f0);
            frequencies.push_back(0.1 * rate);
            frequencies.push_back(0.4 * rate);

            for (const double f : frequencies)
            {
                const auto measured = tst::responseAt(hPre, f, rate);
                const auto expected =
                    tst::expectedShelfResponse(f, model.zeroHz, model.poleHz, model.hfGain, rate);
                const double relErr = std::abs(measured - expected) / std::abs(expected);
                maxRelErr = std::max(maxRelErr, relErr);

                const auto product = measured * tst::responseAt(hDe, f, rate);
                const double productErr = std::abs(product - 1.0);
                maxProductErr = std::max(maxProductErr, productErr);

                CAPTURE(f, relErr, productErr);
                CHECK(relErr < 1.0e-6);
                CHECK(productErr < 1.0e-9);
            }

            csv << model.name << ',' << static_cast<long long>(rate) << ',' << hPre.size() << ','
                << dcDb << ',' << nyquistDb << ',' << f0 << ',' << tst::toDb(digitalMagnitude)
                << ',' << tst::toDb(analogMagnitude) << ',' << maxRelErr << ',' << maxProductErr
                << '\n';
        }
    }
}
