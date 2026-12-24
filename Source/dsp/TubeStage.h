// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// 12AX7 common-cathode stage, copied from DynSat @ f81a65d (Source/dsp/TubeStage.h/.cpp; its
// CLAUDE.md §5.6) with the namespace changed. LustreOpto uses it for the CL 1B's ECC83 stage
// (docs/RESEARCH_AND_PLAN.md §4.4) with drive 0, so the input is in grid volts. Changed constants:
// input coupling 100 nF, cathode bypass 100 uF and output blocker 1.5 Hz (DynSat: 22 nF, 22 uF,
// 10 Hz), so the stage stays flat down to the CL 1B's 5 Hz -3 dB point (§1.1). Section references
// below are DynSat's. The sample loop was rewritten for speed (DECISIONS 2026-12-23, performance): the
// same equations, with the cathode voltage relative to rest and no divisions.

#include "DSPCommon.h"

#include <array>

namespace lustreopto::dsp
{
/** Starting values for the tube model (CLAUDE.md §5.6). Tune by ear. */
struct TubeConstants
{
    // Koren 12AX7.
    static constexpr double mu = 100.0;
    static constexpr double ex = 1.4;
    static constexpr double kg1 = 1060.0;
    static constexpr double kp = 600.0;
    static constexpr double kvb = 300.0;

    // Common-cathode stage.
    static constexpr double supplyVolts = 250.0;      ///< B+
    static constexpr double plateOhms = 100.0e3;      ///< Rp
    static constexpr double cathodeOhms = 1.5e3;      ///< Rk
    static constexpr double cathodeFarads = 100.0e-6; ///< Ck; DynSat 22 uF
    static constexpr double couplingFarads = 100.0e-9; ///< Cc (input); DynSat 22 nF
    static constexpr double gridLeakOhms = 1.0e6;     ///< Rg
    static constexpr double gridStopperOhms = 68.0e3; ///< Rs

    /** Grid current Ig(v) = Kg (Vt ln(1 + e^(v / Vt)))^1.5, v = Vg - Vk. */
    static constexpr double gridCurrentK = 1.0e-3; ///< A / V^1.5
    static constexpr double gridCurrentVt = 0.1;   ///< V

    /** Skip the grid solve (no grid current) while Vg0 - Vk is below this. §5.6 suggests -0.5 V,
        but Ig(-0.5 V) = 1.7e-8 A shifts Vg by 1.1 mV, a step of about -58 dBFS in the transfer
        curve at 0 % drive. At -1.0 V the step is about -124 dB. */
    static constexpr double gridSolveSkipVolts = -1.0;

    /** Newton iterations for the grid node, at most (it converges monotonically; see .cpp). */
    static constexpr int maxGridIterations = 6;

    /** Plate lookup table: Vp(Vgk) on the load line, linear interpolation. */
    static constexpr int lutSize = 4096;
    static constexpr double lutMinVgk = -12.0;
    static constexpr double lutMaxVgk = 3.0;

    /** Vin = x g * this (CLAUDE.md §5.6: full scale is 1 V at the input). */
    static constexpr double voltsPerFullScale = 1.0;

    static constexpr double lutStep = (lutMaxVgk - lutMinVgk) / (lutSize - 1);
    static constexpr double lutStepsPerVolt = 1.0 / lutStep;
    static constexpr double lutLastPosition = lutSize - 1;

    /** Vg per source volt without grid current. */
    static constexpr double gridDivider = gridLeakOhms / (gridStopperOhms + gridLeakOhms);

    /** Output coupling capacitor. */
    static constexpr double outputDcBlockerHz = 1.5; ///< DynSat 10 Hz

    /** flushDenormals() snaps Vk to rest when it is this close. The forward-Euler update stalls
        about 4e-13 V from the rest point once its increment drops below half an ulp, which
        otherwise leaves a constant of about -540 dB at the output (§9.10). */
    static constexpr double restSnapVolts = 1.0e-9;
};

/** Koren triode plate current in amps (CLAUDE.md §5.6) for grid-cathode voltage vgk and
    plate-cathode voltage vpk. Zero for vpk <= 0 or E1 <= 0. */
double korenPlateCurrent(double vgk, double vpk) noexcept;

/** Grid current in amps for grid-cathode voltage v (CLAUDE.md §5.6). */
double gridCurrent(double v) noexcept;

/** Quiescent operating point and plate LUT, shared by every TubeStage (they depend only on
    TubeConstants). Built once on first use; TubeStage::prepare() triggers it. */
struct TubeOperatingPoint
{
    /** Vp(Vgk) on the load line, and its rise to the next entry (0 for the last). */
    struct Entry
    {
        double volts = 0.0;
        double rise = 0.0;
    };

    std::array<Entry, TubeConstants::lutSize> plate{};
    double cathodeVolts = 0.0;     ///< Vk at rest (fixed point of the discrete model)
    double plateVoltsAtRest = 0.0; ///< Vp at rest, from the LUT
    double smallSignalGain = 0.0;  ///< A0 = -dVp/dVgk at rest

    /** Vp for a grid-cathode voltage, by linear interpolation (clamped to the table). */
    double plateVoltsAt(double vgk) const noexcept;
    Pair plateVoltsAt(Pair vgk) const noexcept;

    /** dVp/dVgk of plateVoltsAt() at vgk: the slope of the table segment it falls in. */
    double plateSlopeAt(double vgk) const noexcept;

    static const TubeOperatingPoint& get();
};

inline double TubeOperatingPoint::plateVoltsAt(double vgk) const noexcept
{
    using C = TubeConstants;

    if (std::isnan(vgk))
        return vgk;

    const double position =
        std::clamp((vgk - C::lutMinVgk) * C::lutStepsPerVolt, 0.0, C::lutLastPosition);
    const auto index = static_cast<int>(position);
    const auto& entry = plate[static_cast<std::size_t>(index)];
    return entry.volts + (position - index) * entry.rise;
}

inline Pair TubeOperatingPoint::plateVoltsAt(Pair vgk) const noexcept
{
    using C = TubeConstants;

    // These two return the number when one side is a NaN: such a lane reads the table's start, and
    // TubeStage puts the NaN back.
    const Pair position = __builtin_elementwise_minnum(
        __builtin_elementwise_maxnum((vgk - C::lutMinVgk) * C::lutStepsPerVolt, Pair{}),
        splat<Pair>(C::lutLastPosition));
    const PairBits index = __builtin_convertvector(position, PairBits);
    const Pair frac = position - __builtin_convertvector(index, Pair);
    const auto& a = plate[static_cast<std::size_t>(index[0])];
    const auto& b = plate[static_cast<std::size_t>(index[1])];
    return Pair{a.volts, b.volts} + frac * Pair{a.rise, b.rise};
}

/** The circuit's forward-Euler steps, per sample. */
struct TubeEuler
{
    double coupling = 0.0; ///< V_Cc per volt across the grid stopper
    double current = 0.0;  ///< Vk per amp into the cathode
    double plate = 0.0;    ///< Vk per volt of plate swing
    double keep = 1.0;     ///< what Vk keeps of its distance from rest

    void set(double dt) noexcept
    {
        using C = TubeConstants;
        coupling = dt / (C::gridStopperOhms * C::couplingFarads);
        current = dt / C::cathodeFarads;
        plate = current / C::plateOhms;
        keep = 1.0 - current / C::cathodeOhms;
    }
};

/** The grid node with grid current (step 1 of TubeStage): returns Vg and sets gridAmps to Ig. */
double solveTubeGrid(double sourceVolts, double cathodeVolts, double& gridAmps) noexcept;

/** Both channels' grid nodes, for when either draws grid current (rare, so out of line). */
Pair solveTubeGrid(Pair sourceVolts, Pair vg0, Pair cathodeVolts, Pair& gridAmps) noexcept;

template <typename T>
class BasicLinearTubeStage;

/** 12AX7 common-cathode stage (CLAUDE.md §5.6), one channel (or two, for Pair), at the processing rate.
    Per sample, with Vin = x g volts:

      1. Grid node: solve (Vin - V_Cc - Vg)/Rs - Vg/Rg - Ig(Vg - Vk) = 0 for Vg (Newton), unless
         Vg0 - Vk < gridSolveSkipVolts, where Vg0 = (Vin - V_Cc) Rg / (Rs + Rg).
      2. Plate: Vp = LUT(Vg - Vk), Ip = (B+ - Vp) / Rp.
      3. States (forward Euler): V_Cc (input coupling, blocking distortion) and Vk (cathode
         bypass, dynamic bias shift). Vk is kept as its distance d from rest, where
         d += dt (Ig - (Vp - Vp0) / Rp - d / Rk) / Ck: every sample waits for the one before to get
         through the table and this update, so it is written for a short chain (no divisions).
      4. y = -(Vp - Vp0) / (A0 g Rg / (Rs + Rg)), then a 10 Hz DC blocker (direct form I,
         so a constant residue decays to exactly 0).

    Small-signal gain is unity; the minus sign undoes the stage's inversion. */
template <typename T>
class BasicTubeStage
{
public:
    /** Main thread. Builds the shared operating point on first use. */
    void prepare(double sampleRate) noexcept
    {
        point = &TubeOperatingPoint::get();
        euler.set(1.0 / sampleRate);
        dcBlocker.setCornerHz(C::outputDcBlockerHz, sampleRate);
        setDrive(drive);
        reset();
    }

    /** Quiescent state: the circuit at rest, output exactly 0. */
    void reset() noexcept
    {
        couplingVolts = T{};
        cathodeOffset = T{};
        gridAmps = T{};
        dcBlocker.reset();
    }

    /** Drive 0...1. Call once per base-rate sample. */
    void setDrive(double newDrive) noexcept
    {
        drive = std::clamp(newDrive, 0.0, 1.0);
        gain = driveGain(drive);

        if (point != nullptr)
            outputScale = -1.0 / (point->smallSignalGain * gain * C::gridLeakOhms /
                                  (C::gridStopperOhms + C::gridLeakOhms));
    }

    T process(T x) noexcept
    {
        const T source = x * (gain * C::voltsPerFullScale) - couplingVolts;
        const double rest = point->cathodeVolts;
        T vg = source * C::gridDivider;
        gridAmps = T{};

        if constexpr (std::is_same_v<T, Pair>)
        {
            const Pair above = vg - rest - cathodeOffset;

            if (above[0] >= C::gridSolveSkipVolts || above[1] >= C::gridSolveSkipVolts) [[unlikely]]
                vg = solveTubeGrid(source, vg, rest + cathodeOffset, gridAmps);
        }
        else if (vg - rest - cathodeOffset >= C::gridSolveSkipVolts)
            vg = solveTubeGrid(source, rest + cathodeOffset, gridAmps);

        const T vgk = (vg - rest) - cathodeOffset;
        const T swing = point->plateVoltsAt(vgk) - point->plateVoltsAtRest;

        couplingVolts += euler.coupling * (source - vg);
        cathodeOffset = (euler.keep * cathodeOffset + euler.current * gridAmps) - euler.plate * swing;

        // A NaN grid must reach the output, whatever the table made of it.
        return dcBlocker.process(select(vgk == vgk, swing, vgk) *
                                 outputScale);
    }

    void flushDenormals() noexcept
    {
        flushDenormal(couplingVolts);
        dcBlocker.flushDenormals();

        // Snap the cathode to rest once it is close (restSnapVolts).
        cathodeOffset = select(cathodeOffset < C::restSnapVolts,
                               select(cathodeOffset > -C::restSnapVolts, T{}, cathodeOffset),
                               cathodeOffset);
    }

    /** Circuit state, for tests and metering. */
    T getCouplingCapVolts() const noexcept { return couplingVolts; }
    T getCathodeVolts() const noexcept { return point->cathodeVolts + cathodeOffset; }

private:
    using C = TubeConstants;

    const TubeOperatingPoint* point = nullptr;
    TubeEuler euler;
    double drive = 0.0;
    double gain = 1.0;
    double outputScale = 1.0;

    T couplingVolts{}; ///< V_Cc
    T cathodeOffset{}; ///< Vk minus its rest value
    T gridAmps{};      ///< Ig at the last solve

    BasicDcBlocker<T> dcBlocker;

    friend class BasicLinearTubeStage<T>;
};

using TubeStage = BasicTubeStage<double>;

/** TubeStage's clean twin (the Harmonics drawer, AudioPath::setAnalysis): the same circuit
    equations with the tube replaced by its tangent at the operating point, so it is exactly what
    TubeStage computes for a signal small enough to stay on the plate table's segment at rest
    (plateSlopeAt there) and draw no grid current. The coupling cap, the cathode bypass (whose
    linear part is the stage's low-frequency shelf) and the output blocker follow the same updates,
    so whatever TubeStage does beyond this is its nonlinearity. Drive 0 only, as AudioPath uses
    it. */
template <typename T>
class BasicLinearTubeStage
{
public:
    /** Main thread. Builds the shared operating point on first use. */
    void prepare(double sampleRate) noexcept
    {
        point = &TubeOperatingPoint::get();
        euler.set(1.0 / sampleRate);
        dcBlocker.setCornerHz(C::outputDcBlockerHz, sampleRate);
        slope = point->plateSlopeAt(-point->cathodeVolts);
        outputScale = -1.0 / (point->smallSignalGain * driveGain(0.0) * C::gridLeakOhms /
                              (C::gridStopperOhms + C::gridLeakOhms));
        reset();
    }

    void reset() noexcept
    {
        couplingVolts = T{};
        cathodeOffset = T{};
        dcBlocker.reset();
    }

    /** Takes over a TubeStage's capacitor and blocker state, so the twin continues from where the
        real stage is (no start-up transient when analysis starts mid-stream). */
    void syncFrom(const BasicTubeStage<T>& stage) noexcept
    {
        couplingVolts = stage.couplingVolts;
        cathodeOffset = stage.cathodeOffset;
        dcBlocker = stage.dcBlocker;
    }

    T process(T x) noexcept
    {
        // TubeStage::process with Ig = 0 and Vp on the tangent through the rest point.
        const T source = x * (driveGain(0.0) * C::voltsPerFullScale) - couplingVolts;
        const T vg = source * C::gridDivider;
        const T swing = slope * (vg - cathodeOffset);

        couplingVolts += euler.coupling * (source - vg);
        cathodeOffset = euler.keep * cathodeOffset - euler.plate * swing;

        return dcBlocker.process(swing * outputScale);
    }

    void flushDenormals() noexcept
    {
        flushDenormal(couplingVolts);
        dcBlocker.flushDenormals();

        // Snap the cathode to rest once it is close (restSnapVolts).
        cathodeOffset = select(cathodeOffset < C::restSnapVolts,
                               select(cathodeOffset > -C::restSnapVolts, T{}, cathodeOffset),
                               cathodeOffset);
    }

private:
    using C = TubeConstants;

    const TubeOperatingPoint* point = nullptr;
    TubeEuler euler;
    double slope = 0.0;       ///< dVp/dVgk on the rest segment
    double outputScale = 1.0; ///< TubeStage's, at drive 0
    T couplingVolts{};
    T cathodeOffset{};
    BasicDcBlocker<T> dcBlocker;
};

using LinearTubeStage = BasicLinearTubeStage<double>;
} // namespace lustreopto::dsp
