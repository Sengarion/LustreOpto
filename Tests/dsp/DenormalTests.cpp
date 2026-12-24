// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Copied from DynSat (Tests/dsp at f81a65d) with the copied DSP headers; "CLAUDE.md §" references point to DynSat's CLAUDE.md.
// CLAUDE.md §3.4 (explicit flushDenormal() on every recursive state, once per block) and §9.10
// (after silence following full-scale noise, all recursive states are exactly 0).
//
// Pass criteria:
//   * flushDenormal sets |v| < 1e-20 to exactly 0 (float and double, both signs, including real
//     denormals) and leaves |v| >= 1e-19 bit-for-bit untouched
//   * the filters below, each fed 1 s of full-scale white noise and then 10 s of exact silence
//     with flushDenormals() called once per 512 samples, end with every state member exactly 0.0
//     (FirstOrderSection::state, DcBlocker::x1, DcBlocker::y1) and an exactly 0.0 output:
//       - emphasis pre and de, High-Nickel (50 Hz, +12 dB) at 96000 x 8 (pole 12.6 Hz:
//         1 - p ~ 1e-4), and the M6 pre (200 Hz, +18 dB)
//       - DcBlocker at 1 Hz (LustreOpto's push-pull stage; the transformers use 2 Hz)
//     (The first-order high-pass/all-pass and peaking biquad scenarios left with that code,
//     DECISIONS 2026-11-24.)
//   * after the flush no state is ever a denormal, and all output samples after the states
//     reached zero are exactly 0.0
//   * control: the same High-Nickel scenario WITHOUT flushing does pass through the subnormal
//     range (so the "no denormal state" check can actually fire)
// The number of silent samples each filter needed to reach all-zero state (at the 512-sample
// flush granularity) goes to build/measurements/denormal_flush.csv.

#include <catch2/catch_test_macros.hpp>

#include "DSPTestSupport.h"
#include "dsp/DSPCommon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace dsp = lustreopto::dsp;
namespace tst = lustreopto::dsptest;

namespace
{
template <typename T>
void checkScalarFlush()
{
    using Limits = std::numeric_limits<T>;

    // Below the floor: zeroed, whatever the sign, including genuine denormals.
    const std::vector<T> tiny = {T(9.9e-21),           T(5.0e-21),          T(1.0e-21),
                                 T(1.0e-25),           T(1.0e-30),          Limits::min(),
                                 Limits::min() / T(2), Limits::denorm_min()};

    for (const T magnitude : tiny)
    {
        for (const T sign : {T(1), T(-1)})
        {
            T v = sign * magnitude;
            dsp::flushDenormal(v);
            INFO("input " << static_cast<double>(sign * magnitude));
            CHECK(tst::exactlyEqual(static_cast<double>(v), 0.0));
        }
    }

    // At or above 1e-19: untouched.
    const std::vector<T> kept = {T(1.0e-19), T(1.5e-19), T(1.0e-15), T(1.0e-10),          T(1.0e-5),
                                 T(0.5),     T(1),       T(1000),    Limits::max() / T(2)};

    for (const T magnitude : kept)
    {
        for (const T sign : {T(1), T(-1)})
        {
            T v = sign * magnitude;
            const T before = v;
            dsp::flushDenormal(v);
            INFO("input " << static_cast<double>(before));
            CHECK(tst::exactlyEqual(static_cast<double>(v), static_cast<double>(before)));
        }
    }

    // Zero stays zero.
    T zero = T(0);
    dsp::flushDenormal(zero);
    CHECK(tst::exactlyEqual(static_cast<double>(zero), 0.0));
}

constexpr long long notReached = -1;

struct FlushResult
{
    double peakStateAfterNoise = 0.0;
    long long silenceSamplesToZeroState = notReached;
    long long lastNonZeroOutputSample = notReached;
    long long subnormalStateCount = 0;
    bool finalStatesAllZero = false;
    bool finalOutputZero = false;
};

/** 1 s of full-scale noise, then 10 s of exact silence, flushDenormals() every 512 samples (or
    never, for the control that shows the detector can fire). */
template <typename Filter, typename StatesFn>
FlushResult runFlushScenario(double rate, Filter filter, StatesFn statesOf,
                             bool flushEnabled = true)
{
    constexpr std::size_t blockSize = 512;
    const auto noiseSamples = static_cast<std::size_t>(std::llround(rate * 1.0));
    const auto silenceSamples = static_cast<std::size_t>(std::llround(rate * 10.0));

    FlushResult result;
    tst::DeterministicNoise noise(0xDE0123ULL);

    for (std::size_t n = 0; n < noiseSamples; n += blockSize)
    {
        const std::size_t count = std::min(blockSize, noiseSamples - n);

        for (std::size_t i = 0; i < count; ++i)
            filter.process(noise.next());

        if (flushEnabled)
            filter.flushDenormals();

        for (const double s : statesOf(filter))
            result.peakStateAfterNoise = std::max(result.peakStateAfterNoise, std::abs(s));
    }

    for (std::size_t n = 0; n < silenceSamples; n += blockSize)
    {
        const std::size_t count = std::min(blockSize, silenceSamples - n);

        for (std::size_t i = 0; i < count; ++i)
        {
            const double y = filter.process(0.0);

            if (!tst::exactlyEqual(y, 0.0))
                result.lastNonZeroOutputSample = static_cast<long long>(n + i);
        }

        if (flushEnabled)
            filter.flushDenormals();

        bool allZero = true;

        for (const double s : statesOf(filter))
        {
            if (std::fpclassify(s) == FP_SUBNORMAL)
                ++result.subnormalStateCount;

            allZero = allZero && tst::exactlyEqual(s, 0.0);
        }

        if (allZero && result.silenceSamplesToZeroState == notReached)
            result.silenceSamplesToZeroState = static_cast<long long>(n + count);
    }

    result.finalStatesAllZero = true;

    for (const double s : statesOf(filter))
        result.finalStatesAllZero = result.finalStatesAllZero && tst::exactlyEqual(s, 0.0);

    result.finalOutputZero = tst::exactlyEqual(filter.process(0.0), 0.0);
    return result;
}

void checkFlushResult(const FlushResult& r)
{
    INFO("peak |state| after the noise burst: " << r.peakStateAfterNoise);
    CHECK(r.peakStateAfterNoise > 1.0e-6); // the filter really was excited

    CHECK(r.finalStatesAllZero);
    CHECK(r.finalOutputZero);
    CHECK(r.silenceSamplesToZeroState != notReached);
    CHECK(r.subnormalStateCount == 0);

    // Once the state is zero (flushed at the end of that block) the output stays exactly zero.
    CHECK(r.lastNonZeroOutputSample < r.silenceSamplesToZeroState);
}
} // namespace

TEST_CASE("DSP 3.4/9.10 flushDenormal zeroes |v| < 1e-20 and keeps |v| >= 1e-19 (float and double)",
          "[dsp][spec9]")
{
    SECTION("float")
    {
        checkScalarFlush<float>();
    }
    SECTION("double")
    {
        checkScalarFlush<double>();
    }
}

TEST_CASE("DSP 3.4/9.10 recursive states are exactly 0 after 10 s of silence following noise",
          "[dsp][spec9]")
{
    auto csv = tst::openMeasurementCsv(
        "denormal_flush.csv",
        "filter,fs,flush_block,peak_state_after_noise,silence_samples_to_zero_state,"
        "silence_seconds_to_zero_state,last_nonzero_output_sample,subnormal_states_seen,"
        "final_states_zero,final_output_zero");
    REQUIRE(csv.is_open());

    const auto firstOrderStates = [](const dsp::FirstOrderSection& f)
    { return std::vector<double>{f.state}; };
    const auto dcBlockerStates = [](const dsp::DcBlocker& d)
    { return std::vector<double>{d.x1, d.y1}; };

    const double highRate = 96000.0 * 8.0;
    const auto highNickel = dsp::makeLowFrequencyEmphasis(50.0, tst::fromDb(12.0), highRate);
    const auto m6 = dsp::makeLowFrequencyEmphasis(200.0, tst::fromDb(18.0), highRate);

    // One run per scenario (not SECTIONs: Catch2 would re-run the test case per section and each
    // run would truncate the CSV).
    struct Scenario
    {
        std::string name;
        double rate;
        std::function<FlushResult()> run;
    };

    const std::vector<Scenario> scenarios = {
        {"EmphasisPre_HighNickel_50Hz_+12dB", highRate,
         [&]
         {
             return runFlushScenario(highRate, tst::makeSection(highNickel.pre), firstOrderStates);
         }},
        {"EmphasisDe_HighNickel_50Hz_+12dB", highRate, [&]
         { return runFlushScenario(highRate, tst::makeSection(highNickel.de), firstOrderStates); }},
        {"EmphasisPre_M6_200Hz_+18dB", highRate,
         [&] { return runFlushScenario(highRate, tst::makeSection(m6.pre), firstOrderStates); }},
        {"DcBlocker_1Hz", highRate,
         [&]
         {
             dsp::DcBlocker blocker;
             blocker.setCornerHz(1.0, highRate);
             return runFlushScenario(highRate, blocker, dcBlockerStates);
         }},
    };

    for (const auto& scenario : scenarios)
    {
        const FlushResult r = scenario.run();

        csv << scenario.name << ',' << static_cast<long long>(scenario.rate) << ",512,"
            << r.peakStateAfterNoise << ',' << r.silenceSamplesToZeroState << ','
            << static_cast<double>(r.silenceSamplesToZeroState) / scenario.rate << ','
            << r.lastNonZeroOutputSample << ',' << r.subnormalStateCount << ','
            << (r.finalStatesAllZero ? 1 : 0) << ',' << (r.finalOutputZero ? 1 : 0) << '\n';

        INFO("scenario " << scenario.name << " at " << scenario.rate << " Hz");
        checkFlushResult(r);
    }
}

TEST_CASE(
    "DSP 3.4/9.10 control: without flushDenormals the state does pass through the subnormal range",
    "[dsp][spec9]")
{
    // High-Nickel pre-emphasis at 96000 x 8 has a pole 1e-4 from z = 1. Unflushed, the state
    // decays through ~1e-308 ... 5e-324 (the subnormal range, where real CPUs slow down by
    // 10-100x) on its way to underflow, which the 512-sample sampling of states must observe.
    // This proves that the "no subnormal state" assertion in the test above is not vacuous.
    const double rate = 96000.0 * 8.0;
    const auto pair = dsp::makeLowFrequencyEmphasis(50.0, tst::fromDb(12.0), rate);

    const auto unflushed = runFlushScenario(
        rate, tst::makeSection(pair.pre),
        [](const dsp::FirstOrderSection& f) { return std::vector<double>{f.state}; }, false);

    // With flushing it is exactly zero long before that (see the test above).
    const auto flushed = runFlushScenario(
        rate, tst::makeSection(pair.pre),
        [](const dsp::FirstOrderSection& f) { return std::vector<double>{f.state}; }, true);

    auto csv = tst::openMeasurementCsv(
        "denormal_flush_control.csv",
        "filter,fs,flush_enabled,subnormal_states_seen_at_512_sample_block_ends,"
        "silence_samples_to_zero_state");
    REQUIRE(csv.is_open());
    csv << "EmphasisPre_HighNickel_50Hz_+12dB," << static_cast<long long>(rate) << ",0,"
        << unflushed.subnormalStateCount << ',' << unflushed.silenceSamplesToZeroState << '\n';
    csv << "EmphasisPre_HighNickel_50Hz_+12dB," << static_cast<long long>(rate) << ",1,"
        << flushed.subnormalStateCount << ',' << flushed.silenceSamplesToZeroState << '\n';

    INFO("subnormal states observed without flushing: " << unflushed.subnormalStateCount);
    CHECK(unflushed.subnormalStateCount > 0);
    CHECK(flushed.subnormalStateCount == 0);
    CHECK(flushed.silenceSamplesToZeroState != notReached);
}
