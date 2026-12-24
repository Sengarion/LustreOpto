// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// The CL 1B audio path (docs/RESEARCH_AND_PLAN.md §2, §4.1, §4.4, §4.5), one channel, at the
// processing (oversampled) rate, in volts. No JUCE in Source/dsp/.
//
//   x -> volts -> INPUT TRANSFORMER -> [detector tap] -> opto attenuator (gain from ControlPath)
//     -> Gain (makeup) -> ECC83 common-cathode stage -> ECC82 push-pull -> OUTPUT TRANSFORMER
//     -> back to x units
//
// Saturation per plan §3: the transformers are odd and LF-weighted (flux, via an emphasis pair
// around a soft core); the ECC83 adds H2 and sees the signal after the opto, so transients the
// opto hasn't caught yet hit it hardest; the push-pull stage is odd with a little even from tube
// imbalance, and the Gain knob drives it.
//
// Heat (plan §3.3, off by default) moves the tubes' operating point with the GR; see
// outputStages().
//
// Analysis (the editor's Harmonics drawer, off by default): a clean twin of the whole path runs
// beside it, every stage replaced by its linear part (the transformers by their filters, the
// ECC83 by LinearTubeStage, the push-pull pair by its unity slope), with the same opto gain,
// makeup and Heat. The residual, output minus twin, is then exactly what the nonlinear stages add:
// harmonics, intermodulation and their effect on the fundamental. The gain riding itself (opto
// ripple) is common to both, so it is not in the residual.
//
// Gain placement (plan §1.3 item 3), from the service manual's schematic (DECISIONS 2026-11-26):
// the Gain pot (100k log) is a passive attenuator between the gain-reduction element and the first
// ECC83 grid, and the tube amplifier has a fixed gain (up to +30 dB). So both tube stages are
// driven at the output's level, however that level is split between GR and Gain. The level constants are set from the spec sheet (§1.1) with the series expansions
// noted at each; tests measure the results (Tests/dsp/AudioPathTests.cpp).

#include "DSPCommon.h"
#include "TubeStage.h"
#include "UnitVariations.h"

#include <cmath>

namespace lustreopto::dsp
{
/** Odd soft saturation u / sqrt(1 + u^2): smooth (C-infinity), bounded by +-1, slope 1 at 0.
    For small u it is u - u^3 / 2, so a sine of amplitude A gets H3 / H1 = A^2 / 8. */
template <typename T>
inline T softSaturate(T u) noexcept
{
    return u / squareRoot(1.0 + u * u);
}

/** One transformer: flux pre-emphasis (rising 6 dB/oct below zeroHz, up to dcGainDb), a soft core
    at coreVolts, the exact de-emphasis, then the coupling high-pass and a first-order HF pole. The
    emphasis pair is the identity while the core is linear (DynSat's shared framework). */
struct TransformerDesign
{
    double emphasisZeroHz;
    double emphasisDcGainDb;
    double coreVolts;
    double highpassHz;
    double lowpassHz; ///< first-order HF pole; 0 = none
};

struct AudioPathConstants
{
    /** Each transformer's first-order HF pole, fitted to the dataset's sine sweeps
        (tools/dataset/response.py; DECISIONS 2026-12-09): two coincident poles at 31.8 kHz give
        -0.82 dB at 10 kHz and -2.90 dB at 20 kHz, -3 dB at 20.4 kHz, within 0.014 dB RMS of the
        recorded unit from 1.5 to 20.5 kHz. (The spec sheet's -3 dB at 25 kHz was the model's until
        then.) Where the pole is above 0.45 fs (no oversampling at 44.1/48 kHz) it is left out
        rather than clamped lower (CLAUDE.md §3 rule 7), so Off stays flat to 20 kHz. */
    static constexpr double hfPoleHz = 31800.0;

    /** The pole's design matches the analog magnitude exactly here (makeMatchedOnePole): the top
        of the band the data covers. */
    static constexpr double hfMatchHz = 20000.0;

    /** Signal units to volts: RMS 1.0 is +22 dBu (Calibration::dbuAtZeroDbfs), so
        0.7746 V x 10^(22/20). */
    static constexpr double voltsPerUnit = 9.7468;
    static constexpr double unitsPerVolt = 1.0 / voltsPerUnit;

    /** Input transformer. Flux ~ 1/f between 10 Hz and 1 kHz (40 dB of emphasis). In the core a
        40 Hz sine is boosted 24.3x, and after de-emphasis its H3 comes out 2.9x stronger than in
        the core (flux harmonics differentiate back), so THD = 2.9 A^2 / 8 with A = 24.3 V / core.
        Core 2924 V: 0.03 % at 40 Hz, +10 dBu (3.46 V peak); 0.38 % at 40 Hz, +21 dBu (the
        spec's maximum input); at 1 kHz, +21 dBu, 0.001 %. HF pole: hfPoleHz. */
    static constexpr TransformerDesign inputTransformer{1000.0, 40.0, 2924.0, 2.0, hfPoleHz};

    /** Output transformer: the main source of the spec's 0.15 % at 40 Hz (plan §4.5). Core 1680 V:
        0.09 % at 40 Hz, +10 dBu. HF pole: hfPoleHz. */
    static constexpr TransformerDesign outputTransformer{1000.0, 40.0, 1680.0, 2.0, hfPoleHz};

    /** ECC83 grid volts per volt after the Gain pot (the opto's output times the makeup). The
        stage's H2 grows in proportion to the grid swing (measured: 5.8 % per volt peak at 1 kHz),
        so 0.0042 puts it at 0.3 % for +21 dBu with no GR and Gain 0 dB (12.3 V peak -> 52 mV at
        the grid) and 0.085 % at +10 dBu. */
    static constexpr double ecc83GridPerVolt = 0.0042;

    /** Push-pull output stage: soft odd curve at this many volts (THD = A^2 / 8 with A = peak /
        pushPullVolts): 0.8 % at the spec's +26 dBu maximum output (27.5 V peak), 0.16 % at
        +21 dBu. */
    static constexpr double pushPullVolts = 109.0;

    /** Push-pull imbalance: the even part that unmatched halves leave, as a fraction of the
        squared curve (the plan's tubeMatch 0.97-1.0). Its DC is blocked after the stage. */
    static constexpr double pushPullImbalance = 0.02;
    static constexpr double pushPullHighpassHz = 1.0;
};

//==============================================================================
template <typename T>
class BasicTransformerStage
{
public:
    void prepare(const TransformerDesign& newDesign, double sampleRate) noexcept
    {
        design = newDesign;
        const auto pair = makeLowFrequencyEmphasis(
            design.emphasisZeroHz, dbToGain(design.emphasisDcGainDb), sampleRate);
        pre.setCoefficients(pair.pre);
        de.setCoefficients(pair.de);
        highpass.setCornerHz(design.highpassHz, sampleRate);
        useLowpass = design.lowpassHz > 0.0 &&
                     design.lowpassHz <= maxDesignFrequencyRatio * sampleRate;

        if (useLowpass)
            lowpass.setCoefficients(makeMatchedOnePole(
                design.lowpassHz, AudioPathConstants::hfMatchHz, sampleRate));

        setCoreScale(coreScale);
        syncLinear(); // the twin's coefficients; reset() then clears both
        reset();
    }

    void reset() noexcept
    {
        pre.reset();
        de.reset();
        highpass.reset();
        lowpass.reset();
        linearHighpass.reset();
        linearLowpass.reset();
    }

    void flushDenormals() noexcept
    {
        pre.flushDenormals();
        de.flushDenormals();
        highpass.flushDenormals();
        lowpass.flushDenormals();
        linearHighpass.flushDenormals();
        linearLowpass.flushDenormals();
    }

    /** Core voltage relative to the design (UnitVariations.h). */
    void setCoreScale(T scale) noexcept
    {
        coreScale = scale;
        coreVolts = design.coreVolts * coreScale;
        perCoreVolt = 1.0 / coreVolts;
    }

    /** The clean twin: the same stage with a linear core. The emphasis pair then cancels, which
        leaves the coupling high-pass and the HF pole on their own states. */
    T processLinear(T volts) noexcept
    {
        const T out = linearHighpass.process(volts);
        return useLowpass ? linearLowpass.process(out) : out;
    }

    /** Starts the twin from this stage's filter states. */
    void syncLinear() noexcept
    {
        linearHighpass = highpass;
        linearLowpass = lowpass;
    }

    T process(T volts) noexcept
    {
        const T flux = pre.process(volts);
        const T core = coreVolts * softSaturate(flux * perCoreVolt);
        const T out = highpass.process(de.process(core));
        return useLowpass ? lowpass.process(out) : out;
    }

private:
    TransformerDesign design{1000.0, 0.0, 1.0, 1.0, 0.0};
    BasicFirstOrderSection<T> pre, de;
    BasicMatchedOnePole<T> lowpass, linearLowpass;
    BasicDcBlocker<T> highpass, linearHighpass;
    T coreScale = splat<T>(1.0), coreVolts = splat<T>(1.0), perCoreVolt = splat<T>(1.0);
    bool useLowpass = false;
};

using TransformerStage = BasicTransformerStage<double>;

//==============================================================================
/** ECC82 push-pull pair driving the output transformer, collapsed to a static curve (plan §4.4,
    cost control): the halves' odd sum plus the even residue of their imbalance, DC-blocked. */
template <typename T>
class BasicPushPullStage
{
public:
    void prepare(double sampleRate) noexcept
    {
        highpass.setCornerHz(AudioPathConstants::pushPullHighpassHz, sampleRate);
        linearHighpass = highpass;
        reset();
        resetLinear();
    }

    void reset() noexcept { highpass.reset(); }
    void flushDenormals() noexcept { highpass.flushDenormals(); }

    T process(T volts) noexcept
    {
        const T s = softSaturate(volts * perSaturationVolt);
        return highpass.process(saturationVolts * (s + imbalance * s * s));
    }

    /** Saturation voltage and imbalance relative to the design (UnitVariations.h). */
    void setScales(T voltsScale, T imbalanceScale) noexcept
    {
        saturationVolts = AudioPathConstants::pushPullVolts * voltsScale;
        perSaturationVolt = 1.0 / saturationVolts;
        imbalance = AudioPathConstants::pushPullImbalance * imbalanceScale;
    }

    /** The clean twin: the curve's slope at 0 is 1 (the imbalance term is square), so only the
        DC block is left. */
    T processLinear(T volts) noexcept { return linearHighpass.process(volts); }
    void syncLinear() noexcept { linearHighpass = highpass; }
    void resetLinear() noexcept { linearHighpass.reset(); }
    void flushLinear() noexcept { linearHighpass.flushDenormals(); }

private:
    T saturationVolts = splat<T>(AudioPathConstants::pushPullVolts);
    T perSaturationVolt = splat<T>(1.0 / AudioPathConstants::pushPullVolts);
    T imbalance = splat<T>(AudioPathConstants::pushPullImbalance);
    BasicDcBlocker<T> highpass, linearHighpass;
};

using PushPullStage = BasicPushPullStage<double>;

//==============================================================================
/** One channel's audio path. Per sample: inputStage() (returns the transformer output in signal
    units, the detector's internal key), then outputStages() with the opto gain and the makeup.
    StereoAudioPath is two channels at once, each its own unit; the plugin runs it a block at a time
    (inputBlock(), outputBlock()), which gives the same samples. */
template <typename T>
class BasicAudioPath
{
public:
    void prepare(double sampleRate) noexcept
    {
        input.prepare(AudioPathConstants::inputTransformer, sampleRate);
        output.prepare(AudioPathConstants::outputTransformer, sampleRate);
        ecc83.prepare(sampleRate);
        ecc83.setDrive(0.0); // input in grid volts
        linearEcc83.prepare(sampleRate);
        pushPull.prepare(sampleRate);
        reset();
    }

    void reset() noexcept
    {
        input.reset();
        output.reset();
        ecc83.reset();
        linearEcc83.reset();
        pushPull.reset();
        pushPull.resetLinear();
        transformed = T{};
        linearTransformed = T{};
        residual = T{};
    }

    void flushDenormals() noexcept
    {
        input.flushDenormals();
        output.flushDenormals();
        ecc83.flushDenormals();
        linearEcc83.flushDenormals();
        pushPull.flushDenormals();
        pushPull.flushLinear();
    }

    /** The unit this path is (UnitVariations.h). Cheap enough to ramp sample by sample. */
    void setUnit(const UnitCharacter& unit) noexcept
        requires std::is_same_v<T, double>
    {
        setUnitScales(unit.tubeDrive, unit.pushPullVolts, unit.pushPullImbalance, unit.coreVolts);
    }

    /** The two channels' units. */
    void setUnits(const UnitCharacter& a, const UnitCharacter& b) noexcept
        requires std::is_same_v<T, Pair>
    {
        setUnitScales(Pair{a.tubeDrive, b.tubeDrive}, Pair{a.pushPullVolts, b.pushPullVolts},
                      Pair{a.pushPullImbalance, b.pushPullImbalance},
                      Pair{a.coreVolts, b.coreVolts});
    }

    /** Analysis on or off (see the header). Switching on starts the twin from the path's present
        filter and capacitor states, so the residual has no start-up transient. Off costs
        nothing. Call between samples. */
    void setAnalysis(bool on) noexcept
    {
        if (on && !analysis)
        {
            input.syncLinear();
            output.syncLinear();
            linearEcc83.syncFrom(ecc83);
            pushPull.syncLinear();
            linearTransformed = transformed;
        }

        analysis = on;

        if (!on)
            residual = T{};
    }

    bool isAnalysing() const noexcept { return analysis; }

    /** Output minus the clean twin for the sample outputStages() just made, in signal units
        (0 while analysis is off). */
    T getResidual() const noexcept { return residual; }

    /** Input transformer. Returns its output in signal units (what the sidechain hears). */
    T inputStage(T x) noexcept
    {
        const T volts = x * AudioPathConstants::voltsPerUnit;
        transformed = input.process(volts);

        if (analysis)
            linearTransformed = input.processLinear(volts);

        return transformed * AudioPathConstants::unitsPerVolt;
    }

    /** Everything after the input transformer, for the sample inputStage() just took. The
        makeup gain comes before the ECC83, as the hardware's Gain pot does.

        heat (0...1, plan §3.3, non-authentic): a pre-gain of heat x GR (dB) into the tube chain
        and its exact inverse after it, so compression drives the tubes harder without moving the
        level. With GR = -20 log10(optoGain) that is optoGain^-heat before the ECC83 and
        optoGain^heat after the push-pull stage. At 1 the tubes see the uncompressed level. At 0
        both gains are exactly 1, so the path is bit-identical to having no Heat at all (§9.7).
        The output transformer stays outside, as does the input side: Heat must not feed the
        detector. */
    T outputStages(T optoGain, double makeupGain, double heat = 0.0) noexcept
    {
        const T out = output.process(driveTubes(transformed, optoGain, makeupGain, heat)) *
                      AudioPathConstants::unitsPerVolt;

        if (analysis)
            residual = out - cleanOutput(linearTransformed, optoGain, makeupGain, heat);

        return out;
    }

    /** inputStage() for n samples: x in, the transformer's output in volts out (and the twin's, while
        analysing). */
    void inputBlock(const T* x, T* volts, T* linearVolts, int n) noexcept
    {
        // A local copy lets the compiler keep the states in registers.
        auto stage = input;

        for (int i = 0; i < n; ++i)
        {
            const T in = x[i] * AudioPathConstants::voltsPerUnit;
            volts[i] = stage.process(in);

            if (analysis)
                linearVolts[i] = stage.processLinear(in);
        }

        input = stage;
    }

    /** outputStages() for base x factor samples, from inputBlock()'s output. makeup and heat hold one
        value per `factor` samples. residuals is written only while analysing. */
    void outputBlock(const T* volts, const T* linearVolts, const T* optoGain, const double* makeup,
                     const double* heat, int base, int factor, T* out, T* residuals) noexcept
    {
        // Short loops on local copies, for speed (see ControlPath::processBlock()).
        {
            auto tubes = *this;

            for (int b = 0, i = 0; b < base; ++b)
                for (int k = 0; k < factor; ++k, ++i)
                    out[i] = tubes.driveTubes(volts[i], optoGain[i], makeup[b], heat[b]);

            ecc83 = tubes.ecc83;
            pushPull = tubes.pushPull;
        }

        {
            auto stage = output;

            for (int i = 0; i < base * factor; ++i)
                out[i] = stage.process(out[i]) * AudioPathConstants::unitsPerVolt;

            output = stage;
        }

        if (analysis)
            for (int b = 0, i = 0; b < base; ++b)
                for (int k = 0; k < factor; ++k, ++i)
                    residuals[i] =
                        out[i] - cleanOutput(linearVolts[i], optoGain[i], makeup[b], heat[b]);
    }

private:
    /** Opto gain, Gain, both tube stages and Heat around them: volts in and out. */
    T driveTubes(T volts, T optoGain, double makeupGain, double heat) noexcept
    {
        const T k = gridPerVolt;
        const T heatGain = heat > 0.0 ? powerOf(optoGain, -heat) : splat<T>(1.0);
        const T attenuated = volts * optoGain * makeupGain * heatGain;
        const T amplified = ecc83.process(attenuated * k) * perGridVolt;
        return pushPull.process(amplified) / heatGain;
    }

    /** The clean twin of driveTubes() and the output transformer, in signal units. */
    T cleanOutput(T volts, T optoGain, double makeupGain, double heat) noexcept
    {
        const T k = gridPerVolt;
        const T heatGain = heat > 0.0 ? powerOf(optoGain, -heat) : splat<T>(1.0);
        const T attenuated = volts * optoGain * makeupGain * heatGain;
        const T amplified = linearEcc83.process(attenuated * k) * perGridVolt;
        const T driven = pushPull.processLinear(amplified) / heatGain;
        return output.processLinear(driven) * AudioPathConstants::unitsPerVolt;
    }

    void setUnitScales(T tubeDrive, T pushPullVolts, T pushPullImbalance, T coreVolts) noexcept
    {
        gridPerVolt = AudioPathConstants::ecc83GridPerVolt * tubeDrive;
        perGridVolt = 1.0 / gridPerVolt;
        pushPull.setScales(pushPullVolts, pushPullImbalance);
        input.setCoreScale(coreVolts);
        output.setCoreScale(coreVolts);
    }

    BasicTransformerStage<T> input, output;
    BasicTubeStage<T> ecc83;
    BasicLinearTubeStage<T> linearEcc83;
    BasicPushPullStage<T> pushPull;
    T gridPerVolt = splat<T>(AudioPathConstants::ecc83GridPerVolt);
    T perGridVolt = splat<T>(1.0 / AudioPathConstants::ecc83GridPerVolt);
    T transformed{};
    T linearTransformed{};
    T residual{};
    bool analysis = false;
};

using AudioPath = BasicAudioPath<double>;
using StereoAudioPath = BasicAudioPath<Pair>;
} // namespace lustreopto::dsp
