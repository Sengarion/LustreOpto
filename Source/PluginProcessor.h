// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "dsp/AnalysisRings.h"
#include "dsp/AudioPath.h"
#include "dsp/BlockDelay.h"
#include "dsp/ControlPath.h"
#include "dsp/HalfBandOversampler.h"
#include "dsp/LevelMatch.h"
#include "dsp/StereoMatrix.h"
#include "dsp/UnitVariations.h"
#include "dsp/VUMeterBallistics.h"

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>

#include <array>
#include <atomic>
#include <memory>
#include <vector>

/** LustreOpto's JUCE AudioProcessor.

    Phase 4 (docs/RESEARCH_AND_PLAN.md §2, §5, §8): the CL 1B model, oversampled.

        x -> Input Drive -> [oversampled: input transformer -> opto attenuator (gain from the
        control path, which runs here too) -> Gain -> ECC83 -> push-pull -> output transformer]
        -> Mix with the input after Drive (latency-matched) -> Output Trim -> Level Match

    Stereo Mode wraps all of that: the two channels are encoded first (L/R, M/S or the mono sum,
    dsp::StereoMatrix) and decoded after Output Trim. Only Linked shares one GR between them.

    The detector hears the transformer's output with Drive's gain divided back out, so Drive adds
    colour without changing the compression.

    The detector hears the input transformer's output (Internal) or the oversampled sidechain bus
    (External, not driven). Heat (non-authentic, default 0) drives the tube stages with the GR
    (dsp::AudioPath::outputStages). Meter only selects what the editor's VU meter shows.

    Oversampling Off / 2x / 4x / 8x: every factor within the 384 kHz cap is built in
    prepareToPlay(). A new choice waits while the plugin processes audio for a playing transport
    (or an offline render) and is committed when it doesn't: on the audio thread at the start of
    a block while the transport is stopped, or on the message thread once the host has stopped
    calling process. The envelope carries over; the new latency is reported from the message
    thread (DECISIONS 2026-12-12, follow-up).

    Units: each instance draws two of dsp::UnitVariations' 25 units when it is created, one per
    channel, and saves their numbers with its state. Tolerance scales how far they differ from the
    fitted model. Mono (the Stereo Mode or the bus) runs on the first of the two.

    Buses: main input and output (mono or stereo, the same layout) plus an optional sidechain input
    (mono or stereo, disabled by default).

    Analysis drawer (editor): the gain-reduction history is always recorded (it costs a compare per
    sample). While the Harmonics view is open, the pipeline also runs its clean twin
    (dsp::AudioPath::setAnalysis); the residual has its own down-sampler. The scope ring gets the
    residual ("added") and the clean twin's output ("clean", the wet minus the residual), both
    measured at the circuit's output: after the Stereo Mode decode,
    before Mix, Output Trim and Level Match, which only change level or blend. Summed to mono. */
class LustreOptoAudioProcessor : public juce::AudioProcessor, private juce::Timer
{
public:
    LustreOptoAudioProcessor();
    ~LustreOptoAudioProcessor() override;

    void prepareToPlay(double sampleRate, int maximumExpectedSamplesPerBlock) override;
    void releaseResources() override;
    void reset() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

    /** Audio thread. Processes in chunks of at most maxChunkSize samples; non-finite input samples
        are treated as 0. Output channels with no matching main input channel are cleared. */
    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override;
    using AudioProcessor::processBlock;

    /** Host bypass: fade to latency-matched raw input while the wet state keeps running. */
    void processBlockBypassed(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override;
    using AudioProcessor::processBlockBypassed;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override;
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    /** Saves the APVTS state and the two unit numbers as XML. */
    void getStateInformation(juce::MemoryBlock& destData) override;

    /** Restores state written by getStateInformation(). Data with a different root tag is ignored.
        Parameters missing from the data return to their defaults; without valid unit numbers the
        instance keeps its own. After a successful load the host
        is told the parameter values changed (CLAP needs this; see DynSat docs/DECISIONS.md). */
    void setStateInformation(const void* data, int sizeInBytes) override;

    /** CLAP needs the result of the same restore operation JUCE calls through its void API. */
    bool restoreState(const void* data, int sizeInBytes);

    juce::AudioProcessorValueTreeState& getValueTreeState() noexcept { return apvts; }

    /** This instance's two units (0...24 each). Any thread. */
    lustreopto::dsp::UnitPair getUnits() const noexcept;

    /** Swaps both units for two others, at random. Message thread; the audio fades over to them.
        For a copied plugin, which arrives with the original's units. */
    void redrawUnits();

    /** Largest gain reduction (dB, >= 0) over the most recent block, for meters and tests. */
    float getGainReductionDb() const noexcept
    {
        return gainReductionDb.load(std::memory_order_acquire);
    }

    /** VU readings (dBFS, per channel) of the raw input and of the final output, VU ballistics at the
        base rate, stored once per block. */
    const lustreopto::dsp::VUMeterReadings& getMeterReadings() const noexcept { return meters; }

    /** Longest stretch processed in one go (CLAUDE.md §3.6). */
    static constexpr int maxChunkSize = 512;

    /** Gain, Mix, Output Trim, Input Drive and Heat ramp over this time when moved. */
    static constexpr double rampSeconds = 0.02;

    /** Root tag of the saved state. Part of the session format: never change it. */
    static constexpr auto stateType = "LustreOptoState";

    /** Pipelines Off, 2x, 4x, 8x: indices 0...3 = the `oversampling` choices. */
    static constexpr int numPipelines = 4;

    /** Processing-rate cap, base rate x factor (plan §5, DynSat). */
    static constexpr double maxProcessingRate = 384000.0;

    /** The pipeline (0...3) that oversampling choice 0...3 runs on at this base rate: the largest
        factor no higher than the choice that keeps base x factor within maxProcessingRate. */
    static int effectivePipeline(double sampleRate, int choice) noexcept;

    /** The base rate prepareToPlay() was given (0 before it). */
    double getPreparedSampleRate() const noexcept { return preparedSampleRate.load(); }

    /** The pipeline now processing (0...3). */
    int getActivePipeline() const noexcept { return activePipeline.load(); }

    /** True while the oversampling choice differs from the pipeline processing. */
    bool isOversamplingPending() const noexcept;

    /** Message thread, 20 Hz from the timer (public for tests): reports the active pipeline's
        latency and, once the host has made no process call for idleTicksToCommit ticks, commits a
        pending oversampling choice itself. */
    void updateFromMessageThread();
    static constexpr int idleTicksToCommit = 2;

    /** The analysis drawer's view, set by the editor; kept while the plugin is loaded, not saved.
        Only Harmonics costs anything on the audio thread. */
    enum class DrawerView
    {
        Closed = 0,
        Harmonics,
        GainReduction
    };

    std::atomic<int> drawerView{static_cast<int>(DrawerView::Closed)};

    /** The view the drawer shows when open (Harmonics or GainReduction); same lifetime. */
    std::atomic<int> drawerPage{static_cast<int>(DrawerView::Harmonics)};

    /** The Harmonics view's samples (clean twin and residual at the circuit's output, mono, base
        rate). */
    const lustreopto::dsp::ScopeRing& getScope() const noexcept { return scope; }

    /** The Gain Reduction view's history (per compressor channel, ~5 ms segments). */
    const lustreopto::dsp::GainReductionHistory& getGainReductionHistory() const noexcept
    {
        return grHistory;
    }

private:
    struct alignas(lustreopto::dsp::Pair) Pipeline // see Pair.h
    {
        lustreopto::dsp::HalfBandOversampler main, key;
        lustreopto::dsp::HalfBandOversampler analysis; ///< the residual's; only ever goes down
        bool built = false;
        lustreopto::dsp::ControlPath control;
        lustreopto::dsp::StereoAudioPath path; ///< both channels
        int factorLog2 = 0;
        int latency = 0;
    };

    void timerCallback() override;

    void updateParameters() noexcept;
    /** Switches to the pipeline the oversampling choice asks for, if it differs. Needs engineLock
        and no audio in flight for a playing transport. Allocation-free. */
    void commitOversampling() noexcept;
    /** reset() without the lock (prepareToPlay() holds it). */
    void resetState() noexcept;
    Pipeline& active() noexcept { return pipelines[static_cast<std::size_t>(current)]; }
    void process(juce::AudioBuffer<float>& buffer, bool bypassed);
    void processChunk(float* const* main, int numMain, const float* const* sidechain,
                      int numSidechain, int numSamples) noexcept;
    void processPipeline(int numMain, int numKey, int numSamples) noexcept;
    void setAnalysis(bool on) noexcept;
    /** Stores the VU readings (once per block, release). */
    void publishMeters(int numMain) noexcept;

    juce::AudioProcessorValueTreeState apvts;

    std::atomic<float>* inputDriveParam = nullptr;
    std::atomic<float>* thresholdParam = nullptr;
    std::atomic<float>* ratioParam = nullptr;
    std::atomic<float>* attackParam = nullptr;
    std::atomic<float>* releaseParam = nullptr;
    std::atomic<float>* timingParam = nullptr;
    std::atomic<float>* gainParam = nullptr;
    std::atomic<float>* mixParam = nullptr;
    std::atomic<float>* scHpfParam = nullptr;
    std::atomic<float>* scSourceParam = nullptr;
    std::atomic<float>* stereoModeParam = nullptr;
    std::atomic<float>* toleranceParam = nullptr;
    std::atomic<float>* heatParam = nullptr;
    std::atomic<float>* oversamplingParam = nullptr;
    std::atomic<float>* outputTrimParam = nullptr;
    std::atomic<float>* levelMatchParam = nullptr;

    std::array<Pipeline, numPipelines> pipelines; ///< only those within the cap are built
    int current = 2;                              ///< the pipeline processing (audio side)
    double pipelineRate = 0.0;                    ///< the base rate they were built for
    int numChannels = 2;
    std::atomic<double> preparedSampleRate{0.0};
    std::atomic<int> activePipeline{2};
    std::atomic<int> latencyToReport{0};

    /** Held by every process call (try-lock: the audio thread never waits) and by the message
        thread while it commits an oversampling change for an idle host. */
    juce::SpinLock engineLock;
    std::atomic<juce::uint32> processCalls{0};
    juce::uint32 lastProcessCalls = 0; ///< message thread
    int idleTicks = 0;                 ///< message thread

    bool useExternalSidechain = false;

    juce::SmoothedValue<double> driveGain, makeupGain, mix, trimGain, heat, levelMatchAmount;

    /** Tolerance, 0...1. When the units change it ramps to 0 (where every unit is the fitted
        model), the new ones take over there, and it ramps back. */
    juce::SmoothedValue<double> unitSpread;
    static constexpr double unitRampSeconds = 0.05;
    lustreopto::dsp::UnitPair units; ///< the pair processing (audio side)
    bool unitsMoving = false;        ///< spreadRamp isn't constant in this chunk

    /** The instance's pair, held in UnitPool: first + 256 x second, so both change at once. */
    std::atomic<int> unitPair{0};
    void setUnits(lustreopto::dsp::UnitPair pair) noexcept;

    juce::SmoothedValue<float> bypassAmount;
    bool firstBlock = true;
    lustreopto::dsp::LevelMatcher levelMatcher;

    /** Stereo Mode: encodes the two channels (L/R, M/S or the mono sum) before everything but the
        meters, Level Match's input power and host bypass, and decodes after Output Trim. */
    lustreopto::dsp::StereoMatrix stereo;

    // Driven, encoded input for Mix, and raw input for bypass and Level Match.
    std::array<lustreopto::dsp::BlockDelay, 2> dryDelay, bypassDelay;

    // Scratch, sized in prepareToPlay() (no allocation on the audio thread).
    juce::AudioBuffer<float> wet, dry, raw, keyScratch;
    std::vector<double> makeupRamp, heatRamp, spreadRamp, undriveRamp, inputPeakRamp;
    std::array<std::vector<double>, 2> gainRamp; ///< per channel, the current pipeline's

    // Analysis drawer.
    lustreopto::dsp::ScopeRing scope;
    lustreopto::dsp::GainReductionHistory grHistory;
    juce::AudioBuffer<float> residualBuffer, cleanBuffer;
    bool analysing = false;
    std::vector<float> driveRamp, mixRamp, trimRamp;

    /** Meter ballistics per channel, input and output. */
    std::array<lustreopto::dsp::VUMeterBallistics, 2> inputVu, outputVu;
    lustreopto::dsp::VUMeterReadings meters;

    std::atomic<float> gainReductionDb{0.0f};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LustreOptoAudioProcessor)
};

// The pipelines hold Pairs: with less alignment the plugin crashes on Windows (Pair.h).
static_assert(alignof(LustreOptoAudioProcessor) >= alignof(lustreopto::dsp::Pair));
