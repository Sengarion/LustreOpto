// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The Network topology (Source/dsp/ControlPath.h: AttenuatorNetwork, CellLaw, Topology::Network;
// DECISIONS 2026-11-26). Expected values: the service manual's schematic, solved here by nodal
// analysis (not the closed forms under test), its calibration (250 mV on the sidechain bus gives
// 10 dB of GR at Ratio 2:1) and its control definitions (1 dB of GR at the threshold; the Ratio
// control sets how hard it compresses).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "dsp/ControlPath.h"

#include <cmath>
#include <utility>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dsp = lustreopto::dsp;
namespace test = lustreopto::dsptest;

namespace
{
constexpr double fs = 48000.0;
using N = dsp::NetworkConstants;

/** Kirchhoff at nodes A and B for a 1 V input, Ratio rheostat rr > 0, cell conductance g:
        (1 - A)/R2 = A/Rt + (A - B)/rr        (A - B)/rr = B (g + 1/Rg)
    solved as a 2x2 linear system (Cramer). Returns {A, B}. */
std::pair<double, double> solveNodes(double rr, double g)
{
    const double a11 = 1.0 / N::seriesOhms + 1.0 / N::thresholdPotOhms + 1.0 / rr;
    const double a12 = -1.0 / rr;
    const double a21 = -1.0 / rr;
    const double a22 = 1.0 / rr + g + 1.0 / N::gainPotOhms;
    const double b1 = 1.0 / N::seriesOhms;
    const double det = a11 * a22 - a12 * a21;
    return {b1 * a22 / det, -a21 * b1 / det};
}

double steadyGr(dsp::ControlPath& path, double rmsDbfs, double seconds = 4.0)
{
    double gain = 1.0;

    for (long n = 0; n < std::lround(seconds * fs); ++n)
    {
        const double x = std::sqrt(2.0) * test::fromDb(rmsDbfs) *
                         std::sin(2.0 * test::pi * 1000.0 * static_cast<double>(n) / fs);
        path.process(&x, 1, &gain, 1);

        if (n % 512 == 511)
            path.flushDenormals();
    }

    return path.getGainReductionDb(0);
}

dsp::ControlPath makeNetworkPath(double ratio, double thresholdDbfs = -30.0)
{
    dsp::ControlSettings s;
    s.thresholdDbfs = thresholdDbfs;
    s.ratio = ratio;
    s.attackSeconds = 0.01;
    s.releaseSeconds = 10.0;
    s.timing = dsp::TimingMode::Manual;
    dsp::ControlPath path;
    path.setModel(dsp::networkFitModel());
    path.setSettings(s);
    path.prepare(fs);
    return path;
}
} // namespace

TEST_CASE("Network: the closed-form node gains match a nodal solve of the schematic", "[network]")
{
    for (const double rr : {10.0, 2500.0, 4539.0, 10000.0})
        for (const double g : {0.0, 1.0e-6, 1.0e-4, 1.0e-3, 0.05})
        {
            CAPTURE(rr, g);
            dsp::AttenuatorNetwork network;
            network.setRatioOhms(rr);
            const auto [a, b] = solveNodes(rr, g);
            const double y = dsp::AttenuatorNetwork::impedanceForConductance(g);
            CHECK_THAT(network.nodeA(y), WithinRel(a, 1e-12));
            CHECK_THAT(network.nodeB(y), WithinRel(b, 1e-12));

            // The attenuator gain is node B against node B with the cell dark.
            CHECK_THAT(network.gainForConductance(g), WithinRel(b / solveNodes(rr, 0.0).second, 1e-12));
        }
}

TEST_CASE("Network: a dark cell is exactly unity; gain and conductance invert", "[network]")
{
    dsp::AttenuatorNetwork network;
    network.setRatioOhms(4539.0);
    CHECK(test::exactlyEqual(network.gainForConductance(0.0), 1.0));

    for (const double g : {1.0e-6, 1.0e-4, 1.0e-2})
        CHECK_THAT(network.conductanceForGain(network.gainForConductance(g)), WithinRel(g, 1e-9));
}

TEST_CASE("Network: 250 mV of control gives 10 dB of GR at Ratio 2:1 (manual calibration)",
          "[network]")
{
    const auto model = dsp::networkFitModel();
    dsp::AttenuatorNetwork atRatio2;
    atRatio2.setRatioOhms(model.ratioOhms[0]);
    dsp::CellLaw law{model.cellGamma, dsp::CellLaw::calibratedV0(model.cellGamma, atRatio2)};
    const double g = law.litForControl(0.25) / N::referenceOhms;
    CHECK_THAT(-20.0 * std::log10(atRatio2.gainForConductance(g)), WithinAbs(10.0, 1e-9));
}

TEST_CASE("Network: a steady sine at the threshold gets 1 dB of GR, for every ratio", "[network]")
{
    for (const double ratio : {2.0, 6.0, 10.0})
    {
        CAPTURE(ratio);
        auto path = makeNetworkPath(ratio);
        CHECK_THAT(steadyGr(path, -30.0), WithinAbs(1.0, 0.2));
    }
}

TEST_CASE("Network: the Ratio control compresses harder as it turns up", "[network]")
{
    // 20 dB above the threshold, still inside the soft knee (about 27 dB wide on the hardware), so
    // the steps are moderate; the manual only says the ratio rises with the control.
    double previous = 0.0;

    for (const double ratio : {2.0, 6.0, 10.0})
    {
        CAPTURE(ratio);
        auto path = makeNetworkPath(ratio);
        const double gr = steadyGr(path, -10.0);
        CHECK(gr > previous + 0.25);
        previous = gr;
    }
}

TEST_CASE("Network: silence gives exactly unity gain", "[network]")
{
    auto path = makeNetworkPath(4.0);
    double gain = 0.0;
    const double x = 0.0;

    for (int n = 0; n < 4800; ++n)
        path.process(&x, 1, &gain, 1);

    CHECK(test::exactlyEqual(gain, 1.0));
}
