// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#include "TubeStage.h"

namespace lustreopto::dsp
{
namespace
{
using C = TubeConstants;

/** ln(1 + e^u) without overflow. */
double softplus(double u) noexcept
{
    return u > 0.0 ? u + std::log1p(std::exp(-u)) : std::log1p(std::exp(u));
}

double logistic(double u) noexcept
{
    return u >= 0.0 ? 1.0 / (1.0 + std::exp(-u)) : std::exp(u) / (1.0 + std::exp(u));
}

/** Root of an increasing function on [lo, hi] by bisection (startup only). */
template <typename F>
double bisect(F&& f, double lo, double hi)
{
    for (int i = 0; i < 200 && hi - lo > 1.0e-13 * std::max(1.0, std::abs(hi)); ++i)
    {
        const double mid = 0.5 * (lo + hi);
        (f(mid) < 0.0 ? lo : hi) = mid;
    }

    return 0.5 * (lo + hi);
}

/** Plate voltage on the load line Vp = B+ - Rp Ip(vgk, Vp - vk), solved exactly. */
double loadLinePlateVolts(double vgk, double vk)
{
    return bisect([&](double vp)
                  { return vp - C::supplyVolts + C::plateOhms * korenPlateCurrent(vgk, vp - vk); },
                  vk, C::supplyVolts);
}
} // namespace

double korenPlateCurrent(double vgk, double vpk) noexcept
{
    if (vpk <= 0.0)
        return 0.0;

    const double inner = C::kp * (1.0 / C::mu + vgk / std::sqrt(C::kvb + vpk * vpk));
    const double e1 = vpk / C::kp * softplus(inner);

    return e1 > 0.0 ? 2.0 * std::pow(e1, C::ex) / C::kg1 : 0.0;
}

double gridCurrent(double v) noexcept
{
    const double s = C::gridCurrentVt * softplus(v / C::gridCurrentVt);
    return C::gridCurrentK * s * std::sqrt(s);
}

//==============================================================================
double TubeOperatingPoint::plateSlopeAt(double vgk) const noexcept
{
    const double position =
        std::clamp((vgk - C::lutMinVgk) * C::lutStepsPerVolt, 0.0, C::lutLastPosition - 1.0);
    return plate[static_cast<std::size_t>(position)].rise * C::lutStepsPerVolt;
}

const TubeOperatingPoint& TubeOperatingPoint::get()
{
    static const TubeOperatingPoint point = []
    {
        TubeOperatingPoint p;

        // Exact rest point with Vin = 0: Vg = 0, Ig = 0, Vk = Rk Ip, Vp = B+ - Rp Ip.
        const double restAmps = bisect(
            [](double ip)
            {
                return ip -
                       korenPlateCurrent(-C::cathodeOhms * ip,
                                         C::supplyVolts - (C::plateOhms + C::cathodeOhms) * ip);
            },
            0.0, C::supplyVolts / (C::plateOhms + C::cathodeOhms));
        const double vk0 = C::cathodeOhms * restAmps;

        for (std::size_t i = 0; i < p.plate.size(); ++i)
            p.plate[i].volts =
                loadLinePlateVolts(C::lutMinVgk + static_cast<double>(i) * C::lutStep, vk0);

        for (std::size_t i = 0; i + 1 < p.plate.size(); ++i)
            p.plate[i].rise = p.plate[i + 1].volts - p.plate[i].volts;

        // Rest point of the discrete model (LUT + Euler): Vk = Rk (B+ - LUT(-Vk)) / Rp. Using it
        // makes the output exactly 0 at rest, with no start-up drift.
        p.cathodeVolts = bisect(
            [&p](double vk)
            { return vk - C::cathodeOhms * (C::supplyVolts - p.plateVoltsAt(-vk)) / C::plateOhms; },
            0.0, 0.5 * C::supplyVolts * C::cathodeOhms / C::plateOhms);
        p.plateVoltsAtRest = p.plateVoltsAt(-p.cathodeVolts);

        // A0 = -dVp/dVgk at rest, from the exact load line.
        constexpr double h = 1.0e-4;
        p.smallSignalGain =
            (loadLinePlateVolts(-vk0 - h, vk0) - loadLinePlateVolts(-vk0 + h, vk0)) / (2.0 * h);
        return p;
    }();

    return point;
}

//==============================================================================
double solveTubeGrid(double sourceVolts, double cathodeVolts, double& gridAmps) noexcept
{
    // f(Vg) = (Vs - Vg)/Rs - Vg/Rg - Ig(Vg - Vk) is strictly decreasing and concave (Ig is
    // convex), so Newton started to the right of the root converges monotonically from the
    // right. Both start candidates are right of the root: Vg0 (where f = -Ig <= 0), and
    // Vk + ((Vs - Vk) / (Rs Kg))^(2/3), the grid voltage that would pass all of the available
    // current (Ig >= Kg v^1.5). The second is close to the root under heavy grid current, where
    // Vg0 can be hundreds of volts away.
    const double available =
        std::max(0.0, sourceVolts - cathodeVolts) / (C::gridStopperOhms * C::gridCurrentK);
    const double vg0 = sourceVolts * C::gridLeakOhms / (C::gridStopperOhms + C::gridLeakOhms);
    double vg = std::min(vg0, cathodeVolts + std::cbrt(available * available));

    constexpr double conductance = 1.0 / C::gridStopperOhms + 1.0 / C::gridLeakOhms;

    for (int i = 0; i < C::maxGridIterations; ++i)
    {
        const double u = (vg - cathodeVolts) / C::gridCurrentVt;
        const double s = C::gridCurrentVt * softplus(u);
        const double rootS = std::sqrt(s);
        const double ig = C::gridCurrentK * s * rootS;
        const double f = (sourceVolts - vg) / C::gridStopperOhms - vg / C::gridLeakOhms - ig;
        const double slope = -conductance - 1.5 * C::gridCurrentK * rootS * logistic(u);
        const double step = f / slope;

        vg -= step;

        if (std::abs(step) < 1.0e-9)
            break;
    }

    gridAmps = gridCurrent(vg - cathodeVolts);
    return vg;
}

Pair solveTubeGrid(Pair sourceVolts, Pair vg0, Pair cathodeVolts, Pair& gridAmps) noexcept
{
    Pair vg = vg0;

    for (int lane = 0; lane < 2; ++lane)
        if (vg0[lane] - cathodeVolts[lane] >= C::gridSolveSkipVolts)
        {
            double amps = 0.0;
            vg[lane] = solveTubeGrid(sourceVolts[lane], cathodeVolts[lane], amps);
            gridAmps[lane] = amps;
        }

    return vg;
}
} // namespace lustreopto::dsp
