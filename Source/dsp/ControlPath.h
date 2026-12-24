// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// The CL 1B control path (docs/RESEARCH_AND_PLAN.md §4.2, §4.3): detector, static gain computer,
// FIXED / MANUAL / FIX./MAN. timing network and the opto cell. It turns detector input samples into
// the opto attenuator's gain, sample by sample. No JUCE in Source/dsp/.
//
//   detector input -> [SC high-pass] -> |x| -> 20 kHz low-pass -> dB (sine-RMS equivalent)
//     -> GainComputer (threshold = 1 dB of GR, fitted knee and ratio law) -> soft GR ceiling
//     -> TimingNetwork (fast branch = the FIXED times, manual branch = the knobs, per mode)
//     -> OptoCell (LDR conductance; a slow "memory" trap, off in the fit) -> gain 1 / (1 + R_s G)
//
// Phase 2 and 3 decisions (docs/DECISIONS.md 2026-11-21): feed-forward detection (both the static
// curve and the dynamics fit better than feedback); timing in the GR (dB) domain; the knob times,
// the opto cell and the detector band are fitted to the dataset (tools/fit, lustreopto-fit).

#include "Calibration.h"
#include "DSPCommon.h"
#include "GainComputer.h"
#include "Pair.h"
#include "StereoMatrix.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace lustreopto::dsp
{
/** Timing switch. Same order as params::Timing. */
enum class TimingMode
{
    Fixed = 0,
    Manual,
    FixedManual,
    FixedOpto ///< FIX./MAN.'s fast branch, with TwoStageOpto in place of the knobs (not on a CL 1B)
};

/** Attack/Release knobs matter only in MANUAL and FIX./MAN. */
constexpr bool usesTimingKnobs(TimingMode mode) noexcept
{
    return mode == TimingMode::Manual || mode == TimingMode::FixedManual;
}

struct DetectorConstants
{
    /** Low-pass on the rectified signal: band-limits |x| before the timing network. Plan §5
        proposed 4 kHz; the dataset fit prefers a flat detector (4 kHz costs 0.13 dB of envelope
        error), so it only removes what lies above the audio band. Clamped to 0.45 fs. */
    static constexpr double lowpassHz = 20000.0;

    /** The rectifier's negative half against its positive half: 0.55 dB weaker, which puts the even
        harmonics into the gain's ripple that the recordings show on bass (joint fit, DECISIONS
        2026-12-23). A steady tone's level is unaffected: the peak hold follows the stronger half. */
    static constexpr double negativeGain = 0.938687;

    /** Peak to sine RMS, 20 log10(sqrt 2). The timing network holds the peaks, so subtracting
        this makes a steady sine read its RMS level, the level the threshold knob is marked in. */
    static constexpr double sineCrestDb = 3.0102999566398120;

    /** Level reported for silence. */
    static constexpr double floorDb = -240.0;
};

/** Opto cell constants. On and off times come from the 2026-12-23 fit, which scores the gain within
    a bass cycle and the first milliseconds after an onset; the 10 ms envelope error alone can't
    separate them from the knob times (Phase 3 had fixed them at 0.2 and 10 ms). The slow "memory" trap fits
    to zero (no measurable memory in this cell), so slowFraction is 0; the mechanism stays for
    experiments. The GR ceiling sits above anything the dataset reaches (28 dB). */
struct OptoConstants
{
    static constexpr double onSeconds = 1.72234e-3;
    static constexpr double offSeconds = 7.29345e-3;
    static constexpr double slowFraction = 0.0;
    static constexpr double slowSeconds = 2.0;
    static constexpr double maxGainReductionDb = 40.0;
    static constexpr double ceilingKneeDb = 6.0;
};

/** Where the detector listens (§1.3 item 1): before the opto attenuator (the gain cell's input) or
    after it (its output, one sample late). Both use the same static curve: in feedback the gain
    computer inverts it (GainComputer::gainReductionFromOutputDb), so a steady signal gets the same
    GR either way and only the dynamics differ. */
enum class Topology
{
    FeedForward = 0,
    Feedback,
    /** The hardware's attenuator network (service manual; DECISIONS 2026-11-26): the detector taps
        the attenuator between its series resistor and the Ratio rheostat, so it hears part of its
        own GR; the timing runs on the control voltage; the cell's conductance follows a power law
        of it. No static curve: GainComputer isn't used. See NetworkConstants. */
    Network
};

/** The service manual's attenuator and control constants (front panel and sidechain schematics). */
struct NetworkConstants
{
    static constexpr double seriesOhms = 100.0e3;       ///< R2, transformer side to node A
    static constexpr double thresholdPotOhms = 100.0e3; ///< P1 (log), node A to ground; wiper -> sidechain
    static constexpr double gainPotOhms = 100.0e3;      ///< P3 (log), node B to ground; wiper -> amplifier
    static constexpr double ratioMaxOhms = 10.0e3;      ///< P2 (lin rheostat), node A to node B

    /** The cell's conductance is (control / V0)^gamma / referenceOhms; the unit only fixes V0. */
    static constexpr double referenceOhms = 10.0e3;

    /** Calibration (manual, "compression tracking"): this DC control voltage on the sidechain bus
        gives exactly this GR with the Ratio at 2:1. It fixes V0 for a given gamma. */
    static constexpr double calibrationVolts = 0.25;
    static constexpr double calibrationGrDb = 10.0;

    /** The cell saturates here (the old topologies' soft GR ceiling sits at 40 dB too). */
    static constexpr double maxGainReductionDb = 40.0;
};

/** Knob marking -> time constant, fitted to the dataset (tools/fit; DECISIONS 2026-12-23). The dataset's knob
    indices 0 / 2 / 4 sit at knob positions 0 / 0.5 / 1, whose markings on the log law are
    0.5 / 12.2 / 300 ms (Attack) and 0.05 / 0.71 / 10 s (Release). The fitted time constants are
    well below the markings (release about a tenth), so the markings read like settling times
    rather than RC constants. The fastest attack is limited by the opto cell's rise, not by the
    knob.

    The release isn't a one-pole in dB: GR well above releaseKneeDb falls at a nearly constant
    releaseKneeDb / releaseSeconds dB/s (1354 / 80 / 5.6 at the three positions), and what is left
    decays exponentially with releaseSeconds. The slowest setting takes 5.4 s from 10 dB to 0.25 dB
    (the service manual's calibration: "approx. 10 sec"). */
struct TimingFit
{
    static constexpr std::array<double, 3> attackSeconds{0.018e-3, 4.12801e-3, 57.6326e-3};
    static constexpr std::array<double, 3> releaseSeconds{4.02892e-3, 0.0684686, 0.977276};
    static constexpr double releaseKneeDb = 5.45537;
};

/** Time constant for a knob marking: the marking's position on the log knob law, then log-linear
    interpolation between the time constants at positions 0, 0.5 and 1. Exact at those three. */
inline double timeConstantForMarking(const std::array<double, 3>& atPositions, double minMarking,
                                     double maxMarking, double marking) noexcept
{
    const double position = logKnobPosition(minMarking, maxMarking, marking);
    const std::size_t lower = position < 0.5 ? 0 : 1;
    const double t = position < 0.5 ? position / 0.5 : (position - 0.5) / 0.5;
    const double a = std::log(atPositions[lower]);
    const double b = std::log(atPositions[lower + 1]);
    return std::exp(a + t * (b - a));
}

/** The parts of the model the Phase 3 fit adjusts. Defaults are the frozen values. */
struct ModelParams
{
    std::array<double, 3> attackSeconds = TimingFit::attackSeconds;
    std::array<double, 3> releaseSeconds = TimingFit::releaseSeconds;

    /** Attack knob marking (seconds) to its time constant. */
    double attackTimeConstant(double markingSeconds) const noexcept
    {
        return timeConstantForMarking(attackSeconds, HardwareRanges::attackMinMs * 1.0e-3,
                                      HardwareRanges::attackMaxMs * 1.0e-3, markingSeconds);
    }

    /** Release knob marking (seconds) to its time constant. */
    double releaseTimeConstant(double markingSeconds) const noexcept
    {
        return timeConstantForMarking(releaseSeconds, HardwareRanges::releaseMinSeconds,
                                      HardwareRanges::releaseMaxSeconds, markingSeconds);
    }

    double optoOnSeconds = OptoConstants::onSeconds;
    double optoOffSeconds = OptoConstants::offSeconds;
    double optoSlowFraction = OptoConstants::slowFraction;
    double optoSlowSeconds = OptoConstants::slowSeconds;
    double detectorLowpassHz = DetectorConstants::lowpassHz;
    double detectorNegativeGain = DetectorConstants::negativeGain;
    double releaseKneeDb = TimingFit::releaseKneeDb;
    Topology topology = Topology::FeedForward;

    /** Static curve (GainComputer): knee width and the ratio law, defaults from StaticFit. */
    double kneeDb = StaticFit::kneeDb;
    double slopeAtRatio2 = StaticFit::slopeAtRatio2;
    double slopePerRatioStep = StaticFit::slopePerRatioStep;

    /** Network topology only: the cell law's exponent, the Ratio rheostat at the markings 2, 6 and
        10 (ohms, interpolated linearly in the marking between them), and the release's offset: the
        timing capacitor discharges towards -releaseOffsetVolts, not 0, so a large offset makes the
        release a linear ramp in volts (a current-source discharge). */
    double cellGamma = 1.0;
    std::array<double, 3> ratioOhms{0.0, 5.0e3, 10.0e3};
    double releaseOffsetVolts = 0.0;
};

/** The Network topology's fit (lustreopto-fit --topology net, DECISIONS 2026-11-26). Not the
    shipped model: on the held-out recordings it scores 0.9265 dB against the feed-forward fit's
    0.8183 dB, so the plugin keeps the feed-forward topology. Kept so the circuit model can be
    evaluated and refitted. datasetDbuAtZeroDbfs is this fit's reading of the dataset's level. */
struct NetworkFit
{
    static constexpr std::array<double, 3> attackSeconds{0.205217e-3, 7.03347e-3, 0.106545};
    static constexpr std::array<double, 3> releaseSeconds{0.017118, 0.40608, 4.59079};
    static constexpr double optoOnSeconds = 1.29684e-6;
    static constexpr double optoOffSeconds = 11.2483e-3;
    static constexpr double cellGamma = 1.68725;
    static constexpr std::array<double, 3> ratioOhms{2.58004, 4538.94, 9998.27};
    static constexpr double releaseOffsetVolts = 0.234196;
    static constexpr double datasetDbuAtZeroDbfs = 16.7186;
};

/** ModelParams set to NetworkFit, with the Network topology. */
inline ModelParams networkFitModel() noexcept
{
    ModelParams m;
    m.topology = Topology::Network;
    m.attackSeconds = NetworkFit::attackSeconds;
    m.releaseSeconds = NetworkFit::releaseSeconds;
    m.optoOnSeconds = NetworkFit::optoOnSeconds;
    m.optoOffSeconds = NetworkFit::optoOffSeconds;
    m.optoSlowFraction = 0.0;
    m.cellGamma = NetworkFit::cellGamma;
    m.ratioOhms = NetworkFit::ratioOhms;
    m.releaseOffsetVolts = NetworkFit::releaseOffsetVolts;
    return m;
}

/** Smoothing coefficient of a one-pole y += a (x - y) whose step response reaches 1 - 1/e after
    `seconds`: a = 1 - exp(-1 / (seconds * fs)). Always in (0, 1], so the filter is stable for any
    time constant. */
inline double onePoleCoefficient(double seconds, double sampleRate) noexcept
{
    return 1.0 - std::exp(-1.0 / (std::max(seconds, 1.0e-9) * sampleRate));
}

//==============================================================================
/** Rectifying level detector. Returns the level in dBFS, sine-RMS equivalent. */
template <typename T>
class BasicDetector
{
public:
    void prepare(double newSampleRate) noexcept
    {
        sampleRate = newSampleRate;
        setLowpassHz(lowpassHz);
        setHighpassHz(highpassHz);
        reset();
    }

    /** Gain of the rectifier's negative half, relative to the positive half. */
    void setNegativeGain(double gain) noexcept { negativeGain = std::clamp(gain, 0.0, 1.0); }

    /** Low-pass corner on the rectified signal (2nd-order Butterworth). */
    void setLowpassHz(double hz) noexcept
    {
        lowpassHz = hz;
        lowpass.setCoefficients(makeStateVariable(lowpassHz, butterworthQ, sampleRate));
    }

    /** Sidechain high-pass corner (2nd-order Butterworth); 0 turns it off. */
    void setHighpassHz(double hz) noexcept
    {
        highpassHz = std::max(0.0, hz);

        if (highpassHz > 0.0)
            highpass.setCoefficients(makeStateVariable(highpassHz, butterworthQ, sampleRate));
    }

    void reset() noexcept
    {
        highpass.reset();
        lowpass.reset();
    }

    void flushDenormals() noexcept
    {
        highpass.flushDenormals();
        lowpass.flushDenormals();
    }

    T process(T x) noexcept { return toDbfs(processLinear(x)); }

    /** A processLinear() level in dBFS, sine-RMS equivalent. */
    static T toDbfs(T level) noexcept
    {
        // The low-pass can ring slightly below zero after a step down.
        return select(level <= 1.0e-12, splat<T>(DetectorConstants::floorDb),
                      20.0 * log10Of(level) - DetectorConstants::sineCrestDb);
    }

    /** The rectified, low-passed level itself (signal units, a sine reads its peak), never < 0. */
    T processLinear(T x) noexcept
    {
        const T filtered = highpassHz > 0.0 ? highpass.process(x).highpass : x;
        const T rectified = select(filtered >= 0.0, filtered, -negativeGain * filtered);
        return larger(T{}, lowpass.process(rectified).lowpass);
    }

    /** Two channels' detectors as one, and their states back. Both must have the same settings, as
        ControlPath's do. */
    static BasicDetector join(const BasicDetector<double>& a, const BasicDetector<double>& b) noexcept
    {
        BasicDetector d;
        d.highpassHz = a.highpassHz;
        d.negativeGain = a.negativeGain;
        d.highpass.coeffs = a.highpass.coeffs;
        d.highpass.ic1 = {a.highpass.ic1, b.highpass.ic1};
        d.highpass.ic2 = {a.highpass.ic2, b.highpass.ic2};
        d.lowpass.coeffs = a.lowpass.coeffs;
        d.lowpass.ic1 = {a.lowpass.ic1, b.lowpass.ic1};
        d.lowpass.ic2 = {a.lowpass.ic2, b.lowpass.ic2};
        return d;
    }

    void split(BasicDetector<double>& channel, std::size_t lane) const noexcept
    {
        channel.highpass.ic1 = highpass.ic1[lane];
        channel.highpass.ic2 = highpass.ic2[lane];
        channel.lowpass.ic1 = lowpass.ic1[lane];
        channel.lowpass.ic2 = lowpass.ic2[lane];
    }

private:
    template <typename>
    friend class BasicDetector;

    double sampleRate = 48000.0;
    double highpassHz = 0.0;
    double lowpassHz = DetectorConstants::lowpassHz;
    double negativeGain = DetectorConstants::negativeGain;
    BasicStateVariableFilter<T> highpass, lowpass;
};

using Detector = BasicDetector<double>;

//==============================================================================
/** The two-stage opto release of FIX./2A (DECISIONS 2026-11-24). Not part of the CL 1B: it
    follows the published figures of the classic T4-cell leveling amplifier (LA-2A): attack about
    10 ms; release about 60 ms for the first 50 %, then a program-dependent tail, complete in
    0.5...5 s (reissue spec) or 1...15 s (original manual), longer the longer and harder the cell
    was lit. There is no data to fit, so these are design values checked against those figures
    (Tests/dsp/TwoStageOptoTests.cpp). */
struct TwoStageOptoConstants
{
    /** One-pole time constant of the attack (the "10 ms average"). */
    static constexpr double attackSeconds = 0.010;

    /** The fast part's release: half the GR back in exactly this long ("approximately 0.06 s for
        50 % release"), so its one-pole time constant is this / ln 2. */
    static constexpr double halfReleaseSeconds = 0.060;

    /** The memory (the cell's slow, persistent part) settles at this share of the GR... */
    static constexpr double memoryShare = 0.35;

    /** ...charging with this time constant, so brief peaks leave little of it. */
    static constexpr double memoryChargeSeconds = 1.0;

    /** The memory's decay time constant runs from min to max with the exposure. */
    static constexpr double memoryReleaseMinSeconds = 0.5;
    static constexpr double memoryReleaseMaxSeconds = 3.0;

    /** Exposure (0...1): how long and how hard the cell has been lit. It moves towards
        GR / exposureFullDb (at most 1), charging and discharging with these time constants. */
    static constexpr double exposureFullDb = 20.0;
    static constexpr double exposureChargeSeconds = 5.0;
    static constexpr double exposureDecaySeconds = 10.0;
};

/** GR (dB) target in, timed GR (dB) out: the larger of a fast part and a memory.
    - fast part: one-pole towards the target, attackSeconds up, halfReleaseSeconds / ln 2 down;
    - memory: towards memoryShare x target, memoryChargeSeconds up, and down with a time constant
      between memoryReleaseMin and Max set by the exposure.
    The memory never exceeds memoryShare of the target, so under steady compression the output is
    the fast part, exactly the target. On release the fast part falls to half in 60 ms, then meets
    the memory, whose slow decay is the second stage. */
template <typename T>
class BasicTwoStageOpto
{
public:
    void prepare(double newSampleRate) noexcept
    {
        sampleRate = newSampleRate;
        setTimeScales(attackScale, releaseScale);
        reset();
    }

    /** Multiplies the charging and the discharging time constants (UnitVariations.h); 1 = the
        design values. */
    void setTimeScales(double newAttackScale, double newReleaseScale) noexcept
    {
        using C = TwoStageOptoConstants;
        attackScale = newAttackScale;
        releaseScale = newReleaseScale;
        attack = onePoleCoefficient(C::attackSeconds * attackScale, sampleRate);
        fastRelease = onePoleCoefficient(
            C::halfReleaseSeconds / std::numbers::ln2 * releaseScale, sampleRate);
        memoryCharge = onePoleCoefficient(C::memoryChargeSeconds * attackScale, sampleRate);
        exposureCharge = onePoleCoefficient(C::exposureChargeSeconds * attackScale, sampleRate);
        exposureDecay = onePoleCoefficient(C::exposureDecaySeconds * releaseScale, sampleRate);
    }

    void reset() noexcept { fast = memory = exposure = T{}; }

    void flushDenormals() noexcept
    {
        flushDenormal(fast);
        flushDenormal(memory);
        flushDenormal(exposure);
    }

    T process(T targetDb) noexcept
    {
        using C = TwoStageOptoConstants;
        const T target = larger(T{}, targetDb);

        const T lit = smaller(splat<T>(1.0), target * (1.0 / C::exposureFullDb));
        exposure += select(lit > exposure, exposureCharge, exposureDecay) * (lit - exposure);

        // The decay time changes every sample, so its coefficient is 1 / (tau fs): for
        // tau fs >= 24000 that is 1 - exp(-1 / (tau fs)) to within about 2e-5 (relative).
        const T memoryTarget = C::memoryShare * target;
        const T tau = C::memoryReleaseMinSeconds +
                      (C::memoryReleaseMaxSeconds - C::memoryReleaseMinSeconds) * exposure;
        memory = select(memoryTarget > memory, memory + memoryCharge * (memoryTarget - memory),
                        memory + (memoryTarget - memory) / (tau * releaseScale * sampleRate));

        fast += select(target > fast, attack, fastRelease) * (target - fast);
        return larger(fast, memory);
    }

    void copyHistory(const BasicTwoStageOpto& other) noexcept
    {
        fast = other.fast;
        memory = other.memory;
        exposure = other.exposure;
    }

    T getMemoryDb() const noexcept { return memory; }
    T getExposure() const noexcept { return exposure; }

    static BasicTwoStageOpto join(const BasicTwoStageOpto<double>& a,
                                  const BasicTwoStageOpto<double>& b) noexcept
    {
        BasicTwoStageOpto o;
        o.sampleRate = a.sampleRate;
        o.releaseScale = {a.releaseScale, b.releaseScale};
        o.attack = {a.attack, b.attack};
        o.fastRelease = {a.fastRelease, b.fastRelease};
        o.memoryCharge = {a.memoryCharge, b.memoryCharge};
        o.exposureCharge = {a.exposureCharge, b.exposureCharge};
        o.exposureDecay = {a.exposureDecay, b.exposureDecay};
        o.fast = {a.fast, b.fast};
        o.memory = {a.memory, b.memory};
        o.exposure = {a.exposure, b.exposure};
        return o;
    }

    void split(BasicTwoStageOpto<double>& channel, std::size_t lane) const noexcept
    {
        channel.fast = fast[lane];
        channel.memory = memory[lane];
        channel.exposure = exposure[lane];
    }

private:
    template <typename>
    friend class BasicTwoStageOpto;

    double sampleRate = 48000.0;
    double attackScale = 1.0;
    T releaseScale = splat<T>(1.0);
    T attack = splat<T>(1.0), fastRelease = splat<T>(1.0), memoryCharge = splat<T>(1.0),
      exposureCharge = splat<T>(1.0), exposureDecay = splat<T>(1.0);
    T fast{}, memory{}, exposure{};
};

using TwoStageOpto = BasicTwoStageOpto<double>;

//==============================================================================
/** FIXED / MANUAL / FIX./MAN. timing (§4.3): two branches in parallel on the target GR (dB). Each
    is a peak hold, like the hardware's diode and timing capacitor: a one-pole attack while the
    target is higher, and a discharge that doesn't look at the target until it meets it. In dB the
    discharge is close to a straight ramp while GR is well above releaseKneeDb, and an exponential
    tail below it (fitted; DECISIONS 2026-12-23).
    - fast branch: the FIXED times;
    - manual branch: the Attack and Release knobs.
    FIXED outputs the fast branch, MANUAL the manual branch, FIX./MAN. the larger of the two.
    FIX./2A (not on the CL 1B) is the larger of the fast branch and a third, TwoStageOpto.
    Switching modes crossfades the output over 20 ms, so it never steps.

    Attack times are one-pole time constants (63 % of a step); release times are the tail's time
    constant, and the ramp far above the knee runs at releaseKneeDb / release dB/s. ControlPath converts the knob
    markings and the manual's FIXED times with ModelParams' fitted law. */
template <typename T>
class BasicTimingNetwork
{
public:
    static constexpr double switchFadeSeconds = 0.02;

    void prepare(double newSampleRate) noexcept
    {
        sampleRate = newSampleRate;
        setFixedTimes(fixedAttackSeconds, fixedReleaseSeconds);
        setManualTimes(attackSeconds, releaseSeconds);
        fade.setLengthSeconds(switchFadeSeconds, sampleRate);
        opto.prepare(sampleRate);
        reset();
    }

    void setFixedTimes(double newAttackSeconds, double newReleaseSeconds) noexcept
    {
        fixedAttackSeconds = newAttackSeconds;
        fixedReleaseSeconds = newReleaseSeconds;
        fastAttack = onePoleCoefficient(fixedAttackSeconds * attackScale, sampleRate);
        fastRelease = onePoleCoefficient(fixedReleaseSeconds * releaseScale, sampleRate);
    }

    void setManualTimes(double newAttackSeconds, double newReleaseSeconds) noexcept
    {
        attackSeconds = newAttackSeconds;
        releaseSeconds = newReleaseSeconds;
        manualAttack = onePoleCoefficient(attackSeconds * attackScale, sampleRate);
        manualRelease = onePoleCoefficient(releaseSeconds * releaseScale, sampleRate);
    }

    /** Multiplies the attack and the release times of every branch (UnitVariations.h). */
    void setTimeScales(double newAttackScale, double newReleaseScale) noexcept
    {
        attackScale = newAttackScale;
        releaseScale = newReleaseScale;
        setFixedTimes(fixedAttackSeconds, fixedReleaseSeconds);
        setManualTimes(attackSeconds, releaseSeconds);
        opto.setTimeScales(attackScale, releaseScale);
    }

    /** Changes the mode; the output crossfades from the old mode's to the new one's. */
    void setMode(TimingMode newMode) noexcept
    {
        if (newMode == mode)
            return;

        previousMode = mode;
        mode = newMode;
        fade.start();
    }

    /** Empties both branches and ends any crossfade. */
    void reset() noexcept
    {
        fast = manual = optoGr = T{};
        opto.reset();
        fade.setLength(fade.getLength());
        previousMode = mode;
    }

    void flushDenormals() noexcept
    {
        flushDenormal(fast);
        flushDenormal(manual);
        opto.flushDenormals();
    }

    T process(T targetDb) noexcept
    {
        fast = step(fast, targetDb, fastAttack, fastRelease);
        manual = step(manual, targetDb, manualAttack, manualRelease);
        // All branches always run, so a mode switch only crossfades between settled states.
        optoGr = opto.process(targetDb);

        const T out = branch(mode);

        if (!fade.isActive())
            return out;

        const double in = fade.nextGain();
        return in * out + (1.0 - in) * branch(previousMode);
    }

    // Transfer physical state only. The destination owns its rate and timing coefficients.
    void copyHistory(const BasicTimingNetwork& other) noexcept
    {
        fast = other.fast;
        manual = other.manual;
        optoGr = other.optoGr;
        opto.copyHistory(other.opto);
    }

    /** GR (dB) where the release turns from a ramp into an exponential tail. */
    void setReleaseKneeDb(double db) noexcept { releaseKneeDb = std::max(1.0e-3, db); }

    T getFastBranch() const noexcept { return fast; }
    T getManualBranch() const noexcept { return manual; }
    T getOptoBranch() const noexcept { return optoGr; }

    /** True during the 20 ms crossfade after a mode change. */
    bool isFading() const noexcept { return fade.isActive(); }

    /** Two channels' networks as one, and their states back. Not during a crossfade. */
    static BasicTimingNetwork join(const BasicTimingNetwork<double>& a,
                                   const BasicTimingNetwork<double>& b) noexcept
    {
        BasicTimingNetwork t;
        t.mode = t.previousMode = a.mode;
        t.releaseKneeDb = a.releaseKneeDb;
        t.fastAttack = {a.fastAttack, b.fastAttack};
        t.fastRelease = {a.fastRelease, b.fastRelease};
        t.manualAttack = {a.manualAttack, b.manualAttack};
        t.manualRelease = {a.manualRelease, b.manualRelease};
        t.fast = {a.fast, b.fast};
        t.manual = {a.manual, b.manual};
        t.opto = BasicTwoStageOpto<T>::join(a.opto, b.opto);
        return t;
    }

    void split(BasicTimingNetwork<double>& channel, std::size_t lane) const noexcept
    {
        channel.fast = fast[lane];
        channel.manual = manual[lane];
        channel.optoGr = optoGr[lane];
        opto.split(channel.opto, lane);
    }

private:
    template <typename>
    friend class BasicTimingNetwork;

    /** One branch, one sample. Attack: one-pole towards the target. Release: towards no GR at
        state / tau x knee / (state + knee) dB/s, stopping where it meets the target. */
    T step(T state, T targetDb, T attack, T release) const noexcept
    {
        return select(targetDb > state, state + attack * (targetDb - state),
                      larger(targetDb, state - state * (release * releaseKneeDb) /
                                           (state + releaseKneeDb)));
    }

    T branch(TimingMode m) const noexcept
    {
        switch (m)
        {
            case TimingMode::Fixed:
                return fast;
            case TimingMode::Manual:
                return manual;
            case TimingMode::FixedManual:
                break;
            case TimingMode::FixedOpto:
                return larger(fast, optoGr);
        }

        return larger(fast, manual);
    }

    double sampleRate = 48000.0;
    double attackSeconds = 0.01, releaseSeconds = 0.5;
    double fixedAttackSeconds = HardwareRanges::fixedAttackMs * 1.0e-3;
    double fixedReleaseSeconds = HardwareRanges::fixedReleaseMs * 1.0e-3;
    T fastAttack = splat<T>(1.0), fastRelease = splat<T>(1.0), manualAttack = splat<T>(1.0),
      manualRelease = splat<T>(1.0);
    double releaseKneeDb = TimingFit::releaseKneeDb;
    double attackScale = 1.0, releaseScale = 1.0;
    T fast{}, manual{}, optoGr{};
    BasicTwoStageOpto<T> opto;
    TimingMode mode = TimingMode::Manual, previousMode = TimingMode::Manual;
    LinearCrossfade fade;
};

using TimingNetwork = BasicTimingNetwork<double>;

//==============================================================================
/** Opto cell (§4.2): LED light -> LDR conductance -> shunt attenuator. Conductance is in units of
    the series resistor (u = R_s G), so the attenuator gain is 1 / (1 + u).

    The LED is instantaneous, so the light is set from the timed target GR through the inverse of
    the static law: the steady-state conductance u_t = 10^(GR/20) - 1 gives exactly the target GR.
    (The LDR exponent gamma in G = k L^gamma cancels in that round trip, so it isn't a parameter;
    docs/DECISIONS.md 2026-11-21.) Two states share u_t:
    - fast: follows u_t / (1 + beta) with onSeconds rising and offSeconds falling;
    - slow: follows beta * fast with slowSeconds (the trap that holds GR after long compression).
    In steady state fast + slow = u_t. */
template <typename T>
class BasicOptoCell
{
public:
    void prepare(double newSampleRate) noexcept
    {
        sampleRate = newSampleRate;
        setParams(params);
        reset();
    }

    void setParams(const ModelParams& newParams) noexcept
    {
        params = newParams;
        on = onePoleCoefficient(params.optoOnSeconds * attackScale, sampleRate);
        off = onePoleCoefficient(params.optoOffSeconds * releaseScale, sampleRate);
        slowCoefficient = onePoleCoefficient(params.optoSlowSeconds * releaseScale, sampleRate);
        beta = std::max(0.0, params.optoSlowFraction);
        fastShare = 1.0 / (1.0 + beta);
    }

    /** Multiplies the cell's on time, and its off and memory times (UnitVariations.h). */
    void setTimeScales(double newAttackScale, double newReleaseScale) noexcept
    {
        attackScale = newAttackScale;
        releaseScale = newReleaseScale;
        setParams(params);
    }

    /** The cell's conductance for a given light, relative to the fitted cell (UnitVariations.h). It
        applies to process(), gainFor() and gainReductionDb(), not to processConductance(). */
    void setStrength(double relative) noexcept { strength = relative; }

    void reset() noexcept { fast = slow = T{}; }

    void flushDenormals() noexcept
    {
        flushDenormal(fast);
        flushDenormal(slow);
    }

    /** Advances one sample towards targetGrDb and returns the attenuator gain (<= 1). */
    T process(T targetGrDb) noexcept
    {
        processConductance(dbToGain(targetGrDb) - 1.0);
        return gainWithHistoryOf(*this);
    }

    /** The gain this cell gives when lit as `other` is now. */
    T gainWithHistoryOf(const BasicOptoCell& other) const noexcept
    {
        return 1.0 / (1.0 + strength * (other.fast + other.slow));
    }

    /** Advances one sample towards the steady conductance `lit` (any unit) and returns the
        conductance the cell has now, in the same unit. */
    T processConductance(T lit) noexcept
    {
        const T target = lit * fastShare;
        fast += select(target > fast, on, off) * (target - fast);
        slow += slowCoefficient * (beta * fast - slow);
        return fast + slow;
    }

    void copyHistory(const BasicOptoCell& other) noexcept
    {
        fast = other.fast;
        slow = other.slow;
    }

    double gainReductionDb() const noexcept { return 20.0 * std::log10(1.0 + strength * (fast + slow)); }

    static BasicOptoCell join(const BasicOptoCell<double>& a, const BasicOptoCell<double>& b) noexcept
    {
        BasicOptoCell o;
        o.beta = a.beta;
        o.fastShare = a.fastShare;
        o.strength = {a.strength, b.strength};
        o.on = {a.on, b.on};
        o.off = {a.off, b.off};
        o.slowCoefficient = {a.slowCoefficient, b.slowCoefficient};
        o.fast = {a.fast, b.fast};
        o.slow = {a.slow, b.slow};
        return o;
    }

    void split(BasicOptoCell<double>& channel, std::size_t lane) const noexcept
    {
        channel.fast = fast[lane];
        channel.slow = slow[lane];
    }

private:
    template <typename>
    friend class BasicOptoCell;

    double sampleRate = 48000.0;
    ModelParams params;
    double attackScale = 1.0, releaseScale = 1.0, beta = 0.0, fastShare = 1.0;
    T strength = splat<T>(1.0);
    T on = splat<T>(1.0), off = splat<T>(1.0), slowCoefficient = splat<T>(1.0);
    T fast{}, slow{};
};

using OptoCell = BasicOptoCell<double>;

//==============================================================================
/** The attenuator network of the Network topology (NetworkConstants), for one Ratio setting:

        x -- R2 --+-- Rr --+-- out (to Gain and the amplifier)
                  |        |
             Rt to ground  cell (conductance g) || Rg, to ground
                  |
              detector

    With y = 1 / (g + 1/Rg), the impedance at node B, both node gains are linear-fractional in y,
    so they and their inverses are closed-form (derived in DECISIONS 2026-11-26):
        A(y) = Rt (Rr + y) / (R2 (Rt + Rr + y) + Rt (Rr + y))     node A / x (what the detector hears)
        B(y) = Rt y / (D0 + (R2 + Rt) y),  D0 = R2 Rt + R2 Rr + Rt Rr   node B / x (the audio)
    The attenuator gain is B(y) / B(Rg): exactly 1 with the cell dark (g = 0). */
class AttenuatorNetwork
{
public:
    using N = NetworkConstants;

    void setRatioOhms(double ohms) noexcept
    {
        rr = std::clamp(ohms, 0.0, N::ratioMaxOhms);
        d0 = N::seriesOhms * N::thresholdPotOhms + N::seriesOhms * rr + N::thresholdPotOhms * rr;
        // Through impedanceForConductance(0), so a dark cell gives exactly 1.
        darkB = nodeB(impedanceForConductance(0.0));
        darkA = nodeA(impedanceForConductance(0.0));
    }

    double getRatioOhms() const noexcept { return rr; }

    static double impedanceForConductance(double g) noexcept
    {
        return 1.0 / (std::max(0.0, g) + 1.0 / N::gainPotOhms);
    }

    double nodeA(double y) const noexcept
    {
        constexpr double r2 = N::seriesOhms, rt = N::thresholdPotOhms;
        return rt * (rr + y) / (r2 * (rt + rr + y) + rt * (rr + y));
    }

    double nodeB(double y) const noexcept
    {
        return N::thresholdPotOhms * y / (d0 + (N::seriesOhms + N::thresholdPotOhms) * y);
    }

    /** Node A's gain with the cell dark: what the detector hears with no GR. */
    double darkNodeA() const noexcept { return darkA; }

    /** The attenuator gain (<= 1) for a cell conductance (siemens). */
    double gainForConductance(double g) const noexcept
    {
        return nodeB(impedanceForConductance(g)) / darkB;
    }

    /** The cell conductance (siemens) that gives `gain` (0 < gain <= 1). */
    double conductanceForGain(double gain) const noexcept
    {
        constexpr double r2 = N::seriesOhms, rt = N::thresholdPotOhms;
        const double a = std::clamp(gain, 1.0e-6, 1.0) * darkB;
        const double y = a * d0 / (rt - a * (r2 + rt));
        return std::max(0.0, 1.0 / y - 1.0 / N::gainPotOhms);
    }

private:
    double rr = 0.0, d0 = 1.0, darkB = 1.0, darkA = 1.0;
};

/** The cell law of the Network topology: conductance x referenceOhms = (control / v0)^gamma. */
struct CellLaw
{
    double gamma = 1.0;
    double v0 = 1.0;

    double litForControl(double volts) const noexcept
    {
        return volts > 0.0 ? std::pow(volts / v0, gamma) : 0.0;
    }

    double controlForLit(double lit) const noexcept
    {
        return lit > 0.0 ? v0 * std::pow(lit, 1.0 / gamma) : 0.0;
    }

    /** v0 from the manual's calibration: calibrationVolts gives calibrationGrDb through `network`
        (set to the Ratio at 2:1). */
    static double calibratedV0(double gamma, const AttenuatorNetwork& atRatio2) noexcept
    {
        using N = NetworkConstants;
        const double g = atRatio2.conductanceForGain(dbToGain(-N::calibrationGrDb));
        return N::calibrationVolts / std::pow(g * N::referenceOhms, 1.0 / gamma);
    }
};

/** The Network topology's timing, on the control voltage (the sidechain's timing capacitor):
    - attack: the ideal-diode charge, a one-pole towards the rectified level while it is higher;
    - release: the discharge towards -releaseOffsetVolts (not 0) while the level is lower,
      stopping where it meets the level (the diode takes over again).
    Branches as TimingNetwork's: fast (the FIXED times), manual (the knobs), and FIX./2A's
    TwoStageOpto, which works in GR dB, so its level goes through the static law and back
    (grForControl / controlForGr, set by ControlPath). FIXED is the fast branch, MANUAL the manual
    branch, FIX./MAN. the larger, FIX./2A the larger of the fast branch and TwoStageOpto. Mode
    changes crossfade over 20 ms. */
class ControlVoltageTiming
{
public:
    static constexpr double switchFadeSeconds = 0.02;

    void prepare(double newSampleRate) noexcept
    {
        sampleRate = newSampleRate;
        fade.setLengthSeconds(switchFadeSeconds, sampleRate);
        opto.prepare(sampleRate);
        reset();
    }

    void setFixedTimes(double attackSeconds, double releaseSeconds) noexcept
    {
        fastAttack = onePoleCoefficient(attackSeconds, sampleRate);
        fastRelease = onePoleCoefficient(releaseSeconds, sampleRate);
    }

    void setManualTimes(double attackSeconds, double releaseSeconds) noexcept
    {
        manualAttack = onePoleCoefficient(attackSeconds, sampleRate);
        manualRelease = onePoleCoefficient(releaseSeconds, sampleRate);
    }

    void setReleaseOffsetVolts(double volts) noexcept { offset = std::max(0.0, volts); }

    void setMode(TimingMode newMode) noexcept
    {
        if (newMode == mode)
            return;

        previousMode = mode;
        mode = newMode;
        fade.start();
    }

    void reset() noexcept
    {
        fast = manual = optoVolts = 0.0;
        opto.reset();
        fade.setLength(fade.getLength());
        previousMode = mode;
    }

    void flushDenormals() noexcept
    {
        flushDenormal(fast);
        flushDenormal(manual);
        flushDenormal(optoVolts);
        opto.flushDenormals();
    }

    /** One sample: the rectified level (volts) in, the control voltage out. grForControl and
        controlForGr convert for the FIX./2A branch. */
    template <typename ToGr, typename ToControl>
    double process(double level, ToGr grForControl, ToControl controlForGr) noexcept
    {
        fast = step(fast, level, fastAttack, fastRelease);
        manual = step(manual, level, manualAttack, manualRelease);
        // All branches always run, so a mode switch only crossfades between settled states.
        optoVolts = controlForGr(opto.process(grForControl(level)));

        const double out = select(mode);

        if (!fade.isActive())
            return out;

        const double in = fade.nextGain();
        return in * out + (1.0 - in) * select(previousMode);
    }

private:
    double step(double state, double level, double attack, double release) const noexcept
    {
        if (level > state)
            return state + attack * (level - state);

        return std::max(level, state + release * (-offset - state));
    }

    double select(TimingMode m) const noexcept
    {
        switch (m)
        {
            case TimingMode::Fixed:
                return fast;
            case TimingMode::Manual:
                return manual;
            case TimingMode::FixedManual:
                break;
            case TimingMode::FixedOpto:
                return std::max(fast, optoVolts);
        }

        return std::max(fast, manual);
    }

    double sampleRate = 48000.0;
    double fastAttack = 1.0, fastRelease = 1.0, manualAttack = 1.0, manualRelease = 1.0;
    double offset = 0.0;
    double fast = 0.0, manual = 0.0, optoVolts = 0.0;
    TwoStageOpto opto;
    TimingMode mode = TimingMode::Manual, previousMode = TimingMode::Manual;
    LinearCrossfade fade;
};

//==============================================================================
struct ControlSettings
{
    double thresholdDbfs = -12.0; ///< input level (sine RMS, dBFS) that gives 1 dB of GR
    double ratio = 4.0;           ///< ratio knob marking, 2...10
    double attackSeconds = 0.01;  ///< Attack knob marking; the time constant follows TimingFit
    double releaseSeconds = 0.5;  ///< Release knob marking; ditto
    TimingMode timing = TimingMode::Manual;
    double sidechainHighpassHz = 0.0; ///< 0 = off
    bool linked = true;

    friend bool operator==(const ControlSettings& a, const ControlSettings& b) noexcept
    {
        const auto numbers = [](const ControlSettings& s)
        {
            return std::array{s.thresholdDbfs, s.ratio, s.attackSeconds, s.releaseSeconds,
                              s.sidechainHighpassHz};
        };
        return numbers(a) == numbers(b) && a.timing == b.timing && a.linked == b.linked;
    }
};

/** Detector inputs (1 or 2) to attenuator gains (1 or 2), one sample at a time.

    Both detector filters stay independent. On relinking, blend the two applied gains toward the
    stronger reduction, then share its timing and cell history until the channels split again. */
class ControlPath
{
public:
    static constexpr int maxChannels = 2;

    void prepare(double sampleRate) noexcept
    {
        linkLength = std::max(1, static_cast<int>(std::lround(StereoMatrix::switchSeconds * sampleRate)));
        for (auto& d : detectors)
            d.prepare(sampleRate);

        for (auto& t : timing)
            t.prepare(sampleRate);

        for (auto& t : voltageTiming)
            t.prepare(sampleRate);

        for (auto& o : opto)
            o.prepare(sampleRate);

        setModel(model); // applies the settings too
        reset();
    }

    /** The fitted model constants (ModelParams' defaults are the frozen fit). Call before or after
        prepare(); changing the topology mid-stream is not click-free and is meant for fitting. */
    void setModel(const ModelParams& newModel) noexcept
    {
        model = newModel;
        if (model.topology == Topology::Network)
        {
            relinking = false;
            linkPosition = 0;
        }

        for (auto& d : detectors)
        {
            d.setLowpassHz(model.detectorLowpassHz);
            // The circuit model was fitted with an ideal rectifier.
            d.setNegativeGain(model.topology == Topology::Network ? 1.0
                                                                  : model.detectorNegativeGain);
        }

        for (auto& o : opto)
            o.setParams(model);

        // The manual's FIXED times are markings like the knobs', so they go through the same law.
        const double fixedAttack = model.attackTimeConstant(HardwareRanges::fixedAttackMs * 1.0e-3);
        const double fixedRelease =
            model.releaseTimeConstant(HardwareRanges::fixedReleaseMs * 1.0e-3);

        for (auto& t : timing)
        {
            t.setReleaseKneeDb(model.releaseKneeDb);
            t.setFixedTimes(fixedAttack, fixedRelease);
        }

        for (auto& t : voltageTiming)
        {
            t.setFixedTimes(fixedAttack, fixedRelease);
            t.setReleaseOffsetVolts(model.releaseOffsetVolts);
        }

        // Network topology: the cell law's v0 from the calibration at Ratio 2:1.
        AttenuatorNetwork atRatio2;
        atRatio2.setRatioOhms(ratioOhmsForMarking(2.0));
        cellLaw.gamma = std::max(0.05, model.cellGamma);
        cellLaw.v0 = CellLaw::calibratedV0(cellLaw.gamma, atRatio2);

        applySettings(settings); // the knob times depend on the law too
    }

    const ModelParams& getModel() const noexcept { return model; }

    /** A channel's unit (UnitVariations.h), in two parts: its cell's strength, cheap enough to ramp
        sample by sample, and its attack and release times, at control rate. Not for the Network
        topology, which keeps the fitted cells and times. */
    void setCellStrength(int channel, double relative) noexcept
    {
        opto[static_cast<std::size_t>(channel)].setStrength(relative);
    }

    void setTimeScales(int channel, double attack, double release) noexcept
    {
        const auto c = static_cast<std::size_t>(channel);

        if (timeScales[c] == std::array{attack, release})
            return;

        timeScales[c] = {attack, release};
        timing[c].setTimeScales(attack, release);
        opto[c].setTimeScales(attack, release);
    }

    void reset() noexcept
    {
        for (auto& d : detectors)
            d.reset();

        for (auto& t : timing)
            t.reset();

        for (auto& t : voltageTiming)
            t.reset();

        for (auto& o : opto)
            o.reset();

        linkPosition = 0;
        relinking = false;
        lastGain.fill(1.0);
        cellGain.fill(1.0);
        nodeImpedance.fill(NetworkConstants::gainPotOhms);
        networkGrDb.fill(0.0);
    }

    /** Preserve a continuing envelope at an oversampling reconfiguration, without copying
        rate-dependent filter state or coefficients. Only the shipping topology uses this. */
    void copyEnvelope(const ControlPath& other) noexcept
    {
        for (std::size_t ch = 0; ch < timing.size(); ++ch)
        {
            timing[ch].copyHistory(other.timing[ch]);
            opto[ch].copyHistory(other.opto[ch]);
        }
        lastGain = other.lastGain;
        cellGain = other.cellGain;
        relinking = other.relinking;
        linkPosition = static_cast<int>(std::lround(
            static_cast<double>(other.linkPosition) * linkLength / other.linkLength));
    }

    /** Call at control rate (once per chunk). Only a change costs anything. */
    void setSettings(const ControlSettings& newSettings) noexcept
    {
        if (!(newSettings == settings))
            applySettings(newSettings);
    }

    void applySettings(const ControlSettings& newSettings) noexcept
    {
        // The Network topology links through its own path (processNetwork), without the blend.
        if (newSettings.linked && !settings.linked && model.topology != Topology::Network)
            relinking = true;
        settings = newSettings;
        computer.set(settings.thresholdDbfs, settings.ratio, model.kneeDb, model.slopeAtRatio2,
                     model.slopePerRatioStep);

        for (auto& d : detectors)
            d.setHighpassHz(settings.sidechainHighpassHz);

        const double attack = model.attackTimeConstant(settings.attackSeconds);
        const double release = model.releaseTimeConstant(settings.releaseSeconds);

        for (auto& t : timing)
        {
            t.setManualTimes(attack, release);
            t.setMode(settings.timing);
        }

        for (auto& t : voltageTiming)
        {
            t.setManualTimes(attack, release);
            t.setMode(settings.timing);
        }

        // Network topology: the Ratio rheostat, then the sidechain scale that puts 1 dB of GR at
        // the threshold for a steady sine (an ideal peak hold sees its peak, sqrt 2 x RMS).
        network.setRatioOhms(ratioOhmsForMarking(settings.ratio));
        const double g1 = network.conductanceForGain(dbToGain(-1.0));
        const double c1 = cellLaw.controlForLit(g1 * NetworkConstants::referenceOhms);
        const double peak = std::sqrt(2.0) * dbToGain(settings.thresholdDbfs);
        sidechainScale =
            c1 / (peak * network.nodeA(AttenuatorNetwork::impedanceForConductance(g1)));
        maxLit = network.conductanceForGain(dbToGain(-NetworkConstants::maxGainReductionDb)) *
                 NetworkConstants::referenceOhms;
    }

    /** Network topology: the Ratio rheostat (ohms) for a Ratio marking, interpolated linearly in
        the marking between ModelParams::ratioOhms at 2, 6 and 10. */
    double ratioOhmsForMarking(double marking) const noexcept
    {
        const double m = std::clamp(marking, 2.0, 10.0);
        const std::size_t lower = m < 6.0 ? 0 : 1;
        const double t = (m - (lower == 0 ? 2.0 : 6.0)) / 4.0;
        return model.ratioOhms[lower] + t * (model.ratioOhms[lower + 1] - model.ratioOhms[lower]);
    }

    const ControlSettings& getSettings() const noexcept { return settings; }

    void flushDenormals() noexcept
    {
        for (auto& d : detectors)
            d.flushDenormals();

        for (auto& t : timing)
            t.flushDenormals();

        for (auto& t : voltageTiming)
            t.flushDenormals();

        for (auto& o : opto)
            o.flushDenormals();
    }

    /** One sample. detectorIn has numDetectors (1...2) samples; gains receives numOutputs (1...2)
        attenuator gains in (0, 1].

        externalKey: the detector input is an external key, not the signal being compressed. The
        feedback topology listens to the attenuator's output, which only exists for the internal
        key, so an external key is always detected feed-forward. */
    void process(const double* detectorIn, int numDetectors, double* gains, int numOutputs,
                 bool externalKey = false) noexcept
    {
        numDetectors = std::clamp(numDetectors, 1, maxChannels);
        numOutputs = std::clamp(numOutputs, 1, maxChannels);

        if (model.topology == Topology::Network)
        {
            processNetwork(detectorIn, numDetectors, gains, numOutputs, externalKey);
            return;
        }

        const bool feedback = model.topology == Topology::Feedback && !externalKey;

        std::array<double, maxChannels> target{};

        for (std::size_t d = 0; d < static_cast<std::size_t>(numDetectors); ++d)
        {
            // Feedback hears the attenuator's output: this input times the gain of one sample ago,
            // the cell's own (cellGain), not the relinking blend applied after it.
            const double heard = feedback ? detectorIn[d] * cellGain[d] : detectorIn[d];
            const double level = detectors[d].process(heard);
            const double gr = feedback ? computer.gainReductionFromOutputDb(level)
                                       : computer.gainReductionDb(level);
            target[d] = softCeiling(gr, OptoConstants::maxGainReductionDb,
                                    OptoConstants::ceilingKneeDb);
        }

        if (numDetectors == 1)
            target[1] = target[0];

        // During relinking, a shared target would attack the quieter side immediately,
        // before the blend can take effect. Keep both detectors independent until it ends.
        if ((settings.linked && !relinking) || numDetectors != numOutputs)
            target[0] = target[1] = std::max(target[0], target[1]);

        for (std::size_t c = 0; c < lastGain.size(); ++c)
            lastGain[c] = cellGain[c] = opto[c].process(timing[c].process(target[c]));

        if (relinking)
        {
            // Keep the actual envelopes running during the fade. A reversal retraces the
            // blend from its present position instead of jumping back to independent gain.
            linkPosition = std::clamp(linkPosition + (settings.linked ? 1 : -1), 0, linkLength);
            const std::size_t leader = lastGain[0] <= lastGain[1] ? 0 : 1;
            const auto follower = 1 - leader;
            // The follower takes over the leader's history but stays its own unit (UnitVariations.h),
            // so the blend ends on what its own cell gives with that history.
            const double joined = opto[follower].gainWithHistoryOf(opto[leader]);
            if (linkPosition == linkLength)
            {
                timing[follower].copyHistory(timing[leader]);
                opto[follower].copyHistory(opto[leader]);
                lastGain[follower] = cellGain[follower] = joined;
                relinking = false;
                linkPosition = 0;
            }
            else if (linkPosition == 0)
                relinking = false;
            else
                lastGain[follower] += (joined - lastGain[follower]) *
                                      (static_cast<double>(linkPosition) / linkLength);
        }

        for (int c = 0; c < numOutputs; ++c)
            gains[c] = lastGain[static_cast<std::size_t>(c)];
    }

    /** process() for n samples of both channels, with detectorIn and gains as pairs (a missing
        second channel's lane is ignored). The shipped topology runs both lanes in one register,
        except while a mode change or relinking is blending. */
    void processBlock(const Pair* detectorIn, int numDetectors, Pair* gains, int numOutputs, int n,
                      bool externalKey = false) noexcept
    {
        int i = 0;

        for (; i < n && (model.topology != Topology::FeedForward || relinking || timing[0].isFading());
             ++i)
        {
            const std::array<double, maxChannels> in{detectorIn[i][0], detectorIn[i][1]};
            std::array<double, maxChannels> out{1.0, 1.0};
            process(in.data(), numDetectors, out.data(), numOutputs, externalKey);
            gains[i] = Pair{out[0], out[1]};
        }

        if (i == n)
            return;

        auto detector = BasicDetector<Pair>::join(detectors[0], detectors[1]);
        auto network2 = BasicTimingNetwork<Pair>::join(timing[0], timing[1]);
        auto cell = BasicOptoCell<Pair>::join(opto[0], opto[1]);
        const auto curve = computer;
        const bool one = numDetectors == 1;
        const bool shared = settings.linked || numDetectors != numOutputs;

        // Three short loops rather than one long one: each is a chain in which a sample waits for the
        // one before, and the processor overlaps more samples of a short loop. `gains` carries the
        // level, then the target, then the gain.
        for (int s = i; s < n; ++s)
            gains[s] = detector.processLinear(detectorIn[s]);

        for (int s = i; s < n; ++s)
        {
            Pair target = softCeiling(curve.gainReductionDb(BasicDetector<Pair>::toDbfs(gains[s])),
                                      OptoConstants::maxGainReductionDb,
                                      OptoConstants::ceilingKneeDb);

            if (one)
                target = Pair{target[0], target[0]};
            else if (shared)
                target = larger(target, Pair{target[1], target[0]});

            gains[s] = target;
        }

        for (int s = i; s < n; ++s)
            gains[s] = cell.process(network2.process(gains[s]));

        for (std::size_t lane = 0; lane < static_cast<std::size_t>(maxChannels); ++lane)
        {
            if (lane < static_cast<std::size_t>(numDetectors))
                detector.split(detectors[lane], lane);

            network2.split(timing[lane], lane);
            cell.split(opto[lane], lane);
            lastGain[lane] = cellGain[lane] = gains[n - 1][lane];
        }
    }

    /** True during the 50 ms blend after entering Linked (feed-forward and feedback only). */
    bool isRelinking() const noexcept { return relinking; }

    /** Current GR of a channel's opto cell, in dB (>= 0). */
    double getGainReductionDb(int channel) const noexcept
    {
        const auto c = static_cast<std::size_t>(std::clamp(channel, 0, maxChannels - 1));
        if (relinking && model.topology != Topology::Network)
            return -20.0 * std::log10(lastGain[c]);
        return model.topology == Topology::Network ? networkGrDb[c] : opto[c].gainReductionDb();
    }

    const GainComputer& getComputer() const noexcept { return computer; }

private:
    /** The Network topology (Topology::Network). Per detector: node A's voltage (the input
        through the network at the cell's conductance one sample ago; an external key as if the
        cell were dark), scaled for the threshold, rectified and low-passed, then timed on the
        control voltage. Linked: the larger control voltage drives both cells, as the sidechain
        bus's diode-OR does. Each cell: conductance from the cell law, its own on/off speed, then
        the attenuator gain from the network. */
    void processNetwork(const double* detectorIn, int numDetectors, double* gains, int numOutputs,
                        bool externalKey) noexcept
    {
        using N = NetworkConstants;
        std::array<double, maxChannels> control{};

        const auto grForControl = [this](double volts)
        {
            const double lit = std::min(cellLaw.litForControl(volts), maxLit);
            return -20.0 * std::log10(network.gainForConductance(lit / N::referenceOhms));
        };
        const auto controlForGr = [this](double gr)
        { return cellLaw.controlForLit(network.conductanceForGain(dbToGain(-gr)) * N::referenceOhms); };

        for (std::size_t d = 0; d < static_cast<std::size_t>(numDetectors); ++d)
        {
            const double nodeGain = externalKey ? network.darkNodeA() : network.nodeA(nodeImpedance[d]);
            const double level = sidechainScale * detectors[d].processLinear(detectorIn[d] * nodeGain);
            control[d] = voltageTiming[d].process(level, grForControl, controlForGr);
        }

        if (numDetectors == 1)
            control[1] = control[0];

        if (settings.linked || numDetectors != numOutputs)
            control[0] = control[1] = std::max(control[0], control[1]);

        for (std::size_t c = 0; c < static_cast<std::size_t>(maxChannels); ++c)
        {
            const double lit = std::min(cellLaw.litForControl(control[c]), maxLit);
            const double conductance = opto[c].processConductance(lit) / N::referenceOhms;
            nodeImpedance[c] = AttenuatorNetwork::impedanceForConductance(conductance);
            lastGain[c] = network.gainForConductance(conductance);
            networkGrDb[c] = -20.0 * std::log10(lastGain[c]);

            if (c < static_cast<std::size_t>(numOutputs))
                gains[c] = lastGain[c];
        }

    }

    int linkLength = 1, linkPosition = 0;
    bool relinking = false;
    ControlSettings settings;
    std::array<std::array<double, 2>, maxChannels> timeScales{{{1.0, 1.0}, {1.0, 1.0}}};
    ModelParams model;
    GainComputer computer;
    std::array<double, maxChannels> lastGain{1.0, 1.0}; ///< applied, after the relinking blend
    std::array<double, maxChannels> cellGain{1.0, 1.0}; ///< each cell's own, before it
    std::array<Detector, maxChannels> detectors;
    std::array<TimingNetwork, maxChannels> timing;
    std::array<OptoCell, maxChannels> opto;

    // Network topology.
    AttenuatorNetwork network;
    CellLaw cellLaw;
    double sidechainScale = 1.0;
    double maxLit = 1.0e6;
    std::array<ControlVoltageTiming, maxChannels> voltageTiming;
    std::array<double, maxChannels> nodeImpedance{NetworkConstants::gainPotOhms,
                                                  NetworkConstants::gainPotOhms};
    std::array<double, maxChannels> networkGrDb{0.0, 0.0};
};
} // namespace lustreopto::dsp
