// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// Static gain computer (docs/RESEARCH_AND_PLAN.md §4.3): detector level in, target gain reduction
// out. No JUCE in Source/dsp/.
//
// The curve keeps Lydkraft's threshold definition (the input level that gives exactly 1 dB of GR)
// and uses a C1 quadratic knee on the input level. Its constants come from the dataset: first
// tools/dataset/fit_static.py on steady sine frames (Phase 2), then refitted jointly with the
// dynamics by tools/fit (2026-11-21 and 2026-12-23; docs/DECISIONS.md). The knee is very wide, and
// the ratio knob's markings aren't the real ratios.

#include "DSPCommon.h"

#include <algorithm>
#include <cmath>

namespace lustreopto::dsp
{
/** Static-curve constants, refitted jointly with the dynamics over all programme material
    (tools/fit; held-out envelope error 0.818 dB). On the steady sine points of
    GainComputerTests.cpp they score 0.606 dB RMS. The steady-sine-only Phase 2 fit (knee 26.95 dB,
    slope 0.572 + 0.0446 (m - 2), offset 13.03 dBu) scored 0.478 over all steady sine frames but
    0.938 dB on the held-out programme. */
struct StaticFit
{
    /** Knee width in dB of input level. */
    static constexpr double kneeDb = 24.1006;

    /** Slope of GR against input level far above the knee, for the ratio knob at marking m:
        s(m) = slopeAtRatio2 + slopePerRatioStep * (m - 2). Markings 2 / 6 / 10 behave like
        2.37:1 / 3.81:1 / 9.77:1. */
    static constexpr double slopeAtRatio2 = 0.577639;
    static constexpr double slopePerRatioStep = 0.0399964;

    /** The dataset's own level reference: its 0 dBFS is +13.06 dBu (sine RMS) in the joint fit.
        Only the dataset comparison uses this; the plugin keeps Calibration::dbuAtZeroDbfs. */
    static constexpr double datasetDbuAtZeroDbfs = 13.061;
};

/** Slope of GR (dB per dB of input) far above the knee for a ratio-knob marking (2...10, clamped),
    by the fitted linear law. Always in (0, 1). */
inline double ratioSlope(double ratioMarking, double slopeAtRatio2 = StaticFit::slopeAtRatio2,
                         double slopePerRatioStep = StaticFit::slopePerRatioStep) noexcept
{
    const double m = std::clamp(ratioMarking, 2.0, 10.0);
    return std::clamp(slopeAtRatio2 + slopePerRatioStep * (m - 2.0), 0.01, 0.99);
}

/** C1 quadratic knee: 0 below -width/2, slope * v above +width/2, and
    slope * (v + width/2)^2 / (2 width) between. v is the level relative to the knee centre. */
template <typename T>
inline T quadraticKnee(T v, double slope, double width) noexcept
{
    if (width <= 1.0e-9)
        return larger(T{}, slope * v);

    const double half = 0.5 * width;
    const T u = v + half;
    return select(v <= -half, T{}, select(v >= half, slope * v, slope * u * u / (2.0 * width)));
}

/** Distance from the knee centre up to the level where quadraticKnee() gives exactly 1 dB.
    Inside the knee (width >= 2 / slope) it is sqrt(2 width / slope) - width / 2, which is negative
    for wide knees (the 1 dB point sits below the centre); otherwise 1 / slope. */
inline double kneeCentreToOneDb(double slope, double width) noexcept
{
    return width >= 2.0 / slope ? std::sqrt(2.0 * width / slope) - 0.5 * width : 1.0 / slope;
}

/** C1 soft ceiling: the identity up to ceiling - width/2, the constant ceiling from
    ceiling + width/2, and a quadratic blend between. */
template <typename T>
inline T softCeiling(T v, double ceiling, double width) noexcept
{
    const double start = ceiling - 0.5 * width;

    if (width <= 1.0e-9)
        return select(v <= start, v, splat<T>(ceiling));

    const T u = v - start;
    return select(v <= start, v,
                  select(v >= ceiling + 0.5 * width, splat<T>(ceiling), v - u * u / (2.0 * width)));
}

/** Threshold, ratio and knee to a target GR. Levels are in dB of the plugin's choosing (the
    ControlPath uses dBFS, sine-RMS equivalent). */
class GainComputer
{
public:
    /** thresholdDb: the level that gives 1 dB of GR. ratioMarking: the knob marking (2...10).
        kneeDb: knee width. The ratio law's two constants default to the fit. */
    void set(double thresholdDb, double ratioMarking, double kneeDb = StaticFit::kneeDb,
             double slopeAtRatio2 = StaticFit::slopeAtRatio2,
             double slopePerRatioStep = StaticFit::slopePerRatioStep) noexcept
    {
        slope = ratioSlope(ratioMarking, slopeAtRatio2, slopePerRatioStep);
        width = std::max(0.0, kneeDb);
        centre = thresholdDb - kneeCentreToOneDb(slope, width);
    }

    /** Target GR in dB (>= 0) for a detector level in dB. */
    template <typename T>
    T gainReductionDb(T levelDb) const noexcept
    {
        return quadraticKnee(levelDb - centre, slope, width);
    }

    /** Inverse of the curve's input -> output map y = x - GR(x): the input level whose output
        level is outputDb. Closed form per region (below the knee y = x; in the knee a quadratic;
        above it y = (1 - s) x + s c). The map's slope is 1 - GR'(x) >= 1 - s > 0, so the inverse
        exists everywhere. */
    double inputForOutputDb(double outputDb) const noexcept
    {
        const double start = centre - 0.5 * width;

        if (outputDb <= start)
            return outputDb;

        if (width > 1.0e-9)
        {
            // In the knee, u = x - start solves s u^2 / (2 W) - u + q = 0 with q = y - start; the
            // smaller root, written without cancellation: u = 2 q / (1 + sqrt(1 - 2 s q / W)).
            // The knee ends at u = W, where q = W (1 - s / 2).
            const double q = outputDb - start;

            if (q < width * (1.0 - 0.5 * slope))
                return start + 2.0 * q / (1.0 + std::sqrt(1.0 - 2.0 * slope * q / width));
        }

        return (outputDb - slope * centre) / (1.0 - slope);
    }

    /** The GR that leaves the output at outputDb in steady state: what a feedback detector
        (listening after the attenuator) must ask for so that the static curve is unchanged. */
    double gainReductionFromOutputDb(double outputDb) const noexcept
    {
        return inputForOutputDb(outputDb) - outputDb;
    }

    double getSlope() const noexcept { return slope; }

    /** Lowest level with any GR: the knee's lower edge. */
    double kneeStartDb() const noexcept { return centre - 0.5 * width; }

private:
    double slope = 0.5;
    double width = 0.0;
    double centre = 0.0;
};
} // namespace lustreopto::dsp
