// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Control path dynamics (Source/dsp/ControlPath.h; docs/RESEARCH_AND_PLAN.md §4.2-4.3, §9.1,
// §9.3-9.5).
// Expected values come from the manual (FIXED = 1 ms / 50 ms; the FIX./MAN. behaviour), the spec
// (1 dB of GR at threshold), and one-pole theory (a step reaches 1 - 1/e after one time constant).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "DSPTestSupport.h"
#include "dsp/Calibration.h"
#include "dsp/ControlPath.h"

#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <vector>

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
namespace dsp = lustreopto::dsp;
namespace test = lustreopto::dsptest;

namespace
{
constexpr double fs = 48000.0;

int samples(double seconds)
{
    return static_cast<int>(std::lround(seconds * fs));
}

/** A sine whose RMS is rmsDbfs. */
double sine(double rmsDbfs, double hz, int n)
{
    return std::sqrt(2.0) * test::fromDb(rmsDbfs) * std::sin(2.0 * test::pi * hz * n / fs);
}

dsp::ControlSettings settings(dsp::TimingMode mode, double attackMs, double releaseSeconds,
                              double thresholdDbfs = -30.0, double ratio = 4.0)
{
    dsp::ControlSettings s;
    s.thresholdDbfs = thresholdDbfs;
    s.ratio = ratio;
    s.attackSeconds = attackMs * 1.0e-3;
    s.releaseSeconds = releaseSeconds;
    s.timing = mode;
    return s;
}

dsp::ControlPath makePath(const dsp::ControlSettings& s)
{
    dsp::ControlPath path;
    path.setSettings(s);
    path.prepare(fs);
    return path;
}

/** Runs a mono signal through the path and records the channel-0 GR (dB) after every sample. */
std::vector<double> runGr(dsp::ControlPath& path, int count, const std::function<double(int)>& in)
{
    std::vector<double> gr(static_cast<std::size_t>(count));
    double gain = 1.0;

    for (int n = 0; n < count; ++n)
    {
        const double x = in(n);
        path.process(&x, 1, &gain, 1);
        gr[static_cast<std::size_t>(n)] = path.getGainReductionDb(0);

        if (n % 512 == 511)
            path.flushDenormals();
    }

    return gr;
}

/** First sample index at or after `from` where gr crosses `level` in the given direction. */
int firstCrossing(const std::vector<double>& gr, int from, double level, bool rising)
{
    for (auto n = static_cast<std::size_t>(from); n < gr.size(); ++n)
        if (rising ? gr[n] >= level : gr[n] <= level)
            return static_cast<int>(n);

    return -1;
}
} // namespace

TEST_CASE("A steady sine at the threshold gets 1 dB of GR, for every ratio", "[controlpath]")
{
    // Plan §9.1: 1.0 +- 0.2 dB, static (fast attack, slow release, settled for 12 s, which is six
    // time constants of the opto's slow trap).
    for (double hz : {100.0, 1000.0})
        for (double ratio : {2.0, 4.0, 6.0, 8.0, 10.0})
        {
            INFO(hz << " Hz, ratio " << ratio);
            auto path = makePath(settings(dsp::TimingMode::Manual, 0.5, 1.0, -30.0, ratio));
            const auto gr = runGr(path, samples(12.0), [&](int n) { return sine(-30.0, hz, n); });
            CHECK_THAT(gr.back(), WithinAbs(1.0, 0.2));
        }
}

TEST_CASE("Static GR above threshold settles to the gain computer's curve", "[controlpath]")
{
    // Integration check of the detector calibration (peak - 3.01 dB = sine RMS) at 15 dB above
    // threshold, where the knee and ratio law matter.
    for (double ratio : {2.0, 10.0})
    {
        INFO("ratio " << ratio);
        auto path = makePath(settings(dsp::TimingMode::Manual, 0.5, 1.0, -30.0, ratio));
        const auto gr = runGr(path, samples(12.0), [&](int n) { return sine(-15.0, 1000.0, n); });
        CHECK_THAT(gr.back(), WithinAbs(path.getComputer().gainReductionDb(-15.0), 0.2));
    }
}

TEST_CASE("Silence and quiet signals give exactly unity gain", "[controlpath]")
{
    auto path = makePath(settings(dsp::TimingMode::FixedManual, 10.0, 0.5, -20.0, 4.0));
    const double kneeStart = path.getComputer().kneeStartDb();

    double gain = 0.0;

    for (int n = 0; n < samples(1.0); ++n)
    {
        const double x = sine(kneeStart - 1.0, 440.0, n);
        path.process(&x, 1, &gain, 1);
        REQUIRE(test::exactlyEqual(gain, 1.0));
    }
}

TEST_CASE("Knob law: markings map to the fitted time constants", "[controlpath][timing]")
{
    // The fit (docs/DECISIONS.md 2026-12-23), typed in: at knob positions 0 / 0.5 / 1 the
    // markings 0.5 / 12.247 / 300 ms (Attack) and 0.05 / 0.7071 / 10 s (Release) map to these time
    // constants; between them the law is log-linear in knob position.
    const dsp::ModelParams model;
    const double attackMarks[]{0.5e-3, 0.5e-3 * std::sqrt(600.0), 300.0e-3};
    const double attackTaus[]{0.018e-3, 4.12801e-3, 57.6326e-3};
    const double releaseMarks[]{0.05, 0.05 * std::sqrt(200.0), 10.0};
    const double releaseTaus[]{4.02892e-3, 0.0684686, 0.977276};

    for (int i = 0; i < 3; ++i)
    {
        CHECK_THAT(model.attackTimeConstant(attackMarks[i]), WithinRel(attackTaus[i], 1e-9));
        CHECK_THAT(model.releaseTimeConstant(releaseMarks[i]), WithinRel(releaseTaus[i], 1e-9));
    }

    // Attack marked 100 ms: position ln(200) / ln(600) = 0.82824, 0.65648 of the way from
    // 4.12801 ms to 57.6326 ms in log: 4.12801 * (57.6326 / 4.12801)^0.65652 = 23.30 ms.
    CHECK_THAT(model.attackTimeConstant(0.1), WithinRel(23.30e-3, 1e-3));

    // Monotonic over both ranges, and clamped outside them.
    double previous = 0.0;

    for (double m = 0.5e-3; m <= 0.3; m *= 1.01)
    {
        const double tau = model.attackTimeConstant(m);
        CHECK(tau > previous);
        previous = tau;
    }

    CHECK_THAT(model.releaseTimeConstant(100.0), WithinRel(0.977276, 1e-9));
    CHECK_THAT(model.releaseTimeConstant(0.0), WithinRel(4.02892e-3, 1e-9));
}

TEST_CASE("FIXED is MANUAL at the manual's FIXED markings (1 ms / 50 ms)", "[controlpath][timing]")
{
    // The manual gives FIXED as attack 1 ms and release 50 ms. They are read as markings, like
    // the knobs' (plan §9.3 as changed in Phase 3), so FIXED behaves exactly like MANUAL with the
    // knobs there: time constants 0.0585 ms and 4.029 ms (0.018 ms * (4.12801 / 0.018)^0.2167,
    // where 0.2167 = 2 ln 2 / ln 600; 50 ms is the release knob's end). The cell's 1.7 ms rise and
    // 7 ms fall dominate both.
    const dsp::ModelParams model;
    CHECK_THAT(model.attackTimeConstant(1.0e-3), WithinRel(0.0585e-3, 2e-3));
    CHECK_THAT(model.releaseTimeConstant(50.0e-3), WithinRel(4.02892e-3, 1e-9));

    auto fixed = makePath(settings(dsp::TimingMode::Fixed, 100.0, 5.0));
    auto manual = makePath(settings(dsp::TimingMode::Manual, 1.0, 0.05));
    test::DeterministicNoise noise(3u);

    for (int n = 0; n < samples(2.0); ++n)
    {
        const double x = (n / 4800) % 2 == 0 ? 0.3 * noise.next() : 0.001 * noise.next();
        double a = 0.0, b = 0.0;
        fixed.process(&x, 1, &a, 1);
        manual.process(&x, 1, &b, 1);
        REQUIRE(test::exactlyEqual(a, b));
    }
}

TEST_CASE("FIXED releases within tens of milliseconds", "[controlpath][timing]")
{
    // A DC level step (a tone charges the attack branch only near its peaks) 20 dB into
    // compression for 30 ms, then silence. The hardware's recordings at the fastest Attack take
    // about 1.5 ms to 63 % of the GR (after onsets: 5.1 dB of 12.6 dB in the first millisecond, 8.3
    // in the second, 10.2 in the third); FIXED's 1 ms marking is close to that end. GR falls to
    // 37 % within about 10-20 ms.
    auto path = makePath(settings(dsp::TimingMode::Fixed, 100.0, 5.0, -40.0, 4.0));
    const int onset = samples(0.01);
    const int end = onset + samples(0.03);
    const double step = std::sqrt(2.0) * test::fromDb(-10.0); // reads as -10 dBFS sine RMS
    const auto gr = runGr(path, end + samples(0.5),
                          [&](int n) { return n >= onset && n < end ? step : 0.0; });

    const double plateau = gr[static_cast<std::size_t>(onset + samples(0.01))];
    REQUIRE(plateau > 10.0);

    const int attack = firstCrossing(gr, onset, (1.0 - std::exp(-1.0)) * plateau, true) - onset;
    CHECK(attack / fs > 0.75e-3);
    CHECK(attack / fs < 2.25e-3);

    const double atEnd = gr[static_cast<std::size_t>(end)];
    const int release = firstCrossing(gr, end, std::exp(-1.0) * atEnd, false) - end;
    CHECK(release / fs > 5.0e-3);
    CHECK(release / fs < 25.0e-3);
}

TEST_CASE("Timing network: one-pole attack; the release ramps, then tails off",
          "[controlpath][timing]")
{
    // Attack: 63.2 % after one time constant. Release: ds/dt = -(s / tau) K / (s + K), whose
    // solution is t = tau ((s0 - s1) / K + ln(s0 / s1)) from s0 to s1.
    constexpr double knee = 6.0;

    for (double attackSeconds : {0.5e-3, 300.0e-3})
        for (double releaseSeconds : {0.05, 10.0})
        {
            INFO("attack " << attackSeconds << " s, release " << releaseSeconds << " s");
            dsp::TimingNetwork t;
            t.prepare(fs);
            t.setReleaseKneeDb(knee);
            t.setManualTimes(attackSeconds, releaseSeconds);
            t.setMode(dsp::TimingMode::Manual);
            t.reset();

            // Step 0 -> 20 dB: 63.2 % after one attack time constant.
            const int na = samples(attackSeconds);
            double y = 0.0;

            for (int n = 0; n < na; ++n)
                y = t.process(20.0);

            CHECK_THAT(y, WithinRel(20.0 * (1.0 - std::exp(-1.0)), 0.01));

            // Charge fully, then step to 0.
            for (int n = 0; n < samples(10.0 * attackSeconds); ++n)
                t.process(20.0);

            const double top = t.process(20.0);

            int count = 0;

            for (const double level : {15.0, 6.0, 0.5})
            {
                while (t.process(0.0) > level)
                    ++count;

                CHECK_THAT(count / fs, WithinRel(releaseSeconds * ((top - level) / knee +
                                                                   std::log(top / level)),
                                                 0.01));
                ++count; // the sample that ended the loop
            }
        }

    // A diode stops the discharge where it meets the target: no approach, no undershoot.
    dsp::TimingNetwork t;
    t.prepare(fs);
    t.setReleaseKneeDb(knee);
    t.setManualTimes(0.5e-3, 0.05);
    t.setMode(dsp::TimingMode::Manual);
    t.reset();
    for (int n = 0; n < samples(0.02); ++n)
        t.process(20.0);
    double y = 0.0;
    for (int n = 0; n < samples(0.2); ++n)
    {
        y = t.process(8.0);
        REQUIRE(y >= 8.0);
    }
    CHECK(test::exactlyEqual(y, 8.0));
}

TEST_CASE("Detector: the negative half reads 0.55 dB low; a steady tone doesn't",
          "[controlpath][detector]")
{
    // 20 log10(0.938687) = -0.5496 dB (fit, DECISIONS 2026-12-23).
    const auto settled = [](double value)
    {
        dsp::Detector d;
        d.prepare(fs);
        double level = 0.0;
        for (int n = 0; n < samples(0.05); ++n)
            level = d.process(value);
        return level;
    };
    CHECK_THAT(settled(-0.25) - settled(0.25), WithinAbs(-0.5496, 1e-3));

    // The highest level over a 1 kHz sine is its RMS level (48 samples per cycle hit the peak).
    dsp::Detector d;
    d.prepare(fs);
    double highest = -300.0;
    for (int n = 0; n < samples(0.1); ++n)
        highest = std::max(highest, d.process(sine(-20.0, 1000.0, n)));
    CHECK_THAT(highest, WithinAbs(-20.0, 0.1));
}

TEST_CASE("Bass under compression distorts as much as the hardware's recordings",
          "[controlpath][dataset]")
{
    // Expected values: harmonics of the hardware's output on the dataset's sine sweep as it passes
    // 40 Hz (thresholds -20 and -30 dBu, all three ratios, n = 6 per setting, medians), DECISIONS
    // 2026-12-23. The gain follows each half-cycle at the fastest Release and stands still at the
    // slowest. The input there is about -14 dBFS, 0 dBFS = +13.06 dBu.
    struct Case
    {
        double attackMs, releaseSeconds, third, second; // hardware's medians, %
    };
    const double middleRelease = 0.05 * std::sqrt(200.0), middleAttack = 0.5 * std::sqrt(600.0);

    // One rule for every setting: H3 within a third of the hardware's, H2 within a factor of two
    // (between the ratios and thresholds the hardware's own H2 varies by that much). At the
    // slowest Release both only have to stay near the recordings' floor.
    for (const auto& c : {Case{0.5, 0.05, 7.12, 0.93}, Case{middleAttack, 0.05, 7.09, 0.88},
                          Case{0.5, middleRelease, 0.86, 1.96}, Case{middleAttack, 10.0, 0.16, 0.09}})
    {
        INFO("attack " << c.attackMs << " ms, release " << c.releaseSeconds << " s");
        std::array<double, 4> mean{};

        for (const double thresholdDbu : {-20.0, -30.0})
            for (const double ratio : {2.0, 6.0, 10.0})
            {
                auto path = makePath(settings(dsp::TimingMode::Manual, c.attackMs, c.releaseSeconds,
                                              thresholdDbu - 13.06, ratio));
                const int settle = samples(5.0), cycles = samples(0.5); // 20 cycles
                std::array<std::complex<double>, 4> h{};

                for (int n = 0; n < settle + cycles; ++n)
                {
                    const double x = sine(-14.0, 40.0, n);
                    double gain = 1.0;
                    path.process(&x, 1, &gain, 1);

                    if (n >= settle)
                        for (std::size_t k = 1; k < 4; ++k)
                            h[k] += gain * x * std::polar(1.0, -2.0 * test::pi * 40.0 * n / fs *
                                                                   static_cast<double>(k));
                }

                for (std::size_t k = 2; k < 4; ++k)
                    mean[k] += 100.0 * std::abs(h[k]) / std::abs(h[1]) / 6.0;
            }

        UNSCOPED_INFO("H2 " << mean[2] << " %, H3 " << mean[3] << " %");

        if (c.releaseSeconds > 5.0)
        {
            CHECK(mean[2] < 0.25);
            CHECK(mean[3] < 0.25);
            continue;
        }

        CHECK_THAT(mean[3], WithinRel(c.third, 1.0 / 3.0));
        CHECK(mean[2] > c.second / 2.0);
        CHECK(mean[2] < c.second * 2.0);
    }
}

TEST_CASE("FIX./MAN.: a burst shorter than Attack releases fast, then slow",
          "[controlpath][timing]")
{
    // Plan §9.4, from the manual: the fast branch catches the burst and lets go quickly; the
    // manual branch (Attack marked 300 ms: 57 ms) only charged a little and releases at the
    // Release knob (marked 10 s: at most 5.6 dB/s).
    const auto run = [](dsp::TimingMode mode, double burstSeconds)
    {
        auto path = makePath(settings(mode, 300.0, 10.0, -40.0, 4.0));
        const int end = samples(burstSeconds);
        return std::pair{runGr(path, end + samples(1.0),
                               [&](int n) { return n < end ? sine(-10.0, 1000.0, n) : 0.0; }),
                         end};
    };

    const auto [shortBurst, burstEnd] = run(dsp::TimingMode::FixedManual, 0.005);
    const int end = burstEnd; // Clang 15 can't capture a structured binding
    const auto at = [&](const std::vector<double>& gr, double afterEnd)
    { return gr[static_cast<std::size_t>(end + samples(afterEnd))]; };

    const double peak = shortBurst[static_cast<std::size_t>(end)];
    REQUIRE(peak > 10.0);
    CHECK(at(shortBurst, 0.15) < 0.15 * peak); // the fast part is long gone
    CHECK(at(shortBurst, 0.3) > 0.3);          // ...but the manual branch still holds some GR
    CHECK(at(shortBurst, 0.6) > 0.75 * at(shortBurst, 0.3)); // and lets go slowly

    // FIXED alone has let go by then.
    const auto [fixedOnly, fixedEnd] = run(dsp::TimingMode::Fixed, 0.005);
    CHECK(fixedOnly[static_cast<std::size_t>(fixedEnd + samples(0.3))] < 0.5 * at(shortBurst, 0.3));
}

TEST_CASE("FIX./MAN.: a burst longer than Attack releases slowly only", "[controlpath][timing]")
{
    auto path = makePath(settings(dsp::TimingMode::FixedManual, 300.0, 10.0, -40.0, 4.0));
    const int end = samples(1.0);
    const auto gr =
        runGr(path, end + samples(0.5),
              [&](int n) { return n < end ? sine(-10.0, 1000.0, n) : 0.0; });

    const double top = gr[static_cast<std::size_t>(end)];
    REQUIRE(top > 10.0);
    CHECK(gr[static_cast<std::size_t>(end + samples(0.15))] > 0.85 * top);
}

TEST_CASE("FIX./MAN. with Attack <= 1 ms is identical to MANUAL", "[controlpath][timing]")
{
    // Plan §9.4: with the manual attack at least as fast as the fixed one, and every release at
    // least 50 ms, the manual branch never falls below the fast one, so max() always picks it.
    for (double attackMs : {0.5, 1.0})
        for (double releaseSeconds : {0.05, 0.4, 10.0})
        {
            INFO("attack " << attackMs << " ms, release " << releaseSeconds << " s");
            auto manual = makePath(settings(dsp::TimingMode::Manual, attackMs, releaseSeconds));
            auto both = makePath(settings(dsp::TimingMode::FixedManual, attackMs, releaseSeconds));
            test::DeterministicNoise noise(7u);

            for (int n = 0; n < samples(3.0); ++n)
            {
                // Noise bursts with a slowly moving level, in and out of compression.
                const double level =
                    test::fromDb(-40.0 + 35.0 * (0.5 + 0.5 * std::sin(n * 1.0e-4)));
                const double x = (n / 4800) % 3 == 0 ? 0.0 : level * noise.next();
                double a = 0.0, b = 0.0;
                manual.process(&x, 1, &a, 1);
                both.process(&x, 1, &b, 1);
                REQUIRE(test::exactlyEqual(a, b));
            }
        }
}

TEST_CASE("FIX./2A ignores the Attack and Release knobs and never holds less than FIXED",
          "[controlpath][timing]")
{
    // Its slow branch is TwoStageOpto, not the knobs; its fast branch is FIXED's.
    auto a = makePath(settings(dsp::TimingMode::FixedOpto, 0.5, 0.05, -40.0, 4.0));
    auto b = makePath(settings(dsp::TimingMode::FixedOpto, 300.0, 10.0, -40.0, 4.0));
    auto fixed = makePath(settings(dsp::TimingMode::Fixed, 1.0, 0.05, -40.0, 4.0));
    const auto signal = [](int n)
    { return n < samples(0.5) || (n > samples(1.0) && n < samples(1.02)) ? sine(-10.0, 1000.0, n) : 0.0; };
    const auto grA = runGr(a, samples(3.0), signal);
    const auto grB = runGr(b, samples(3.0), signal);
    const auto grFixed = runGr(fixed, samples(3.0), signal);
    double largestDifference = 0.0, worstBelowFixed = 0.0;

    for (std::size_t i = 0; i < grA.size(); ++i)
    {
        largestDifference = std::max(largestDifference, std::abs(grA[i] - grB[i]));
        worstBelowFixed = std::max(worstBelowFixed, grFixed[i] - grA[i]);
    }

    CHECK(largestDifference < 1e-12);
    CHECK(worstBelowFixed < 1e-9);

    // 0.3 s after the first half second, FIXED has let go but the opto's memory still holds some.
    const auto at = static_cast<std::size_t>(samples(0.8));
    CHECK(grFixed[at] < 0.1);
    CHECK(grA[at] > 1.0);
}

TEST_CASE("Service manual's release calibration: 10 dB of GR back to 0 VU in about 10 s",
          "[controlpath][timing]")
{
    // Manual, "Adjustment of the release control": MANUAL, 1 kHz at 0 dBm, Threshold set for
    // -10 VU (10 dB of GR), Attack fast, Release slow (10 s); switch the tone off and the meter
    // should reach 0 VU "in approx. 10 sec". Read here as: within a quarter dB of no GR (finer than
    // the meter's stated +-0.5 dB accuracy), somewhere between 5 and 15 s.
    const double toneDbfs = dsp::dbuToDbfs(0.0);
    const auto grAfter = [&](double thresholdDbfs)
    {
        auto path = makePath(settings(dsp::TimingMode::Manual, 0.5, 10.0, thresholdDbfs, 4.0));
        return runGr(path, samples(30.0), [&](int n) { return sine(toneDbfs, 1000.0, n); }).back();
    };

    // Threshold for 10 dB of GR (bisection; GR falls as the threshold rises).
    double low = toneDbfs - 40.0, high = toneDbfs;

    for (int i = 0; i < 30; ++i)
    {
        const double mid = 0.5 * (low + high);
        (grAfter(mid) > 10.0 ? low : high) = mid;
    }

    auto path = makePath(settings(dsp::TimingMode::Manual, 0.5, 10.0, 0.5 * (low + high), 4.0));
    const int on = samples(30.0);
    const auto gr = runGr(path, on + samples(30.0),
                          [&](int n) { return n < on ? sine(toneDbfs, 1000.0, n) : 0.0; });
    REQUIRE_THAT(gr[static_cast<std::size_t>(on - 1)], WithinAbs(10.0, 0.05));

    const int back = firstCrossing(gr, on, 0.25, false);
    REQUIRE(back > 0);
    const double seconds = static_cast<double>(back - on) / fs;
    INFO("back to within 0.25 dB after " << seconds << " s");
    CHECK(seconds > 5.0);
    CHECK(seconds < 15.0);
}

TEST_CASE("Switching the timing mode crossfades instead of stepping", "[controlpath][timing]")
{
    dsp::TimingNetwork t;
    t.prepare(fs);
    t.setManualTimes(1.0, 1.0);
    t.setMode(dsp::TimingMode::Manual);
    t.reset();

    // Hold a 20 dB target for 50 ms: the fast branch is full, the slow manual one still low.
    double y = 0.0;

    for (int n = 0; n < samples(0.05); ++n)
        y = t.process(20.0);

    const double before = y;
    REQUIRE(t.getFastBranch() - t.getManualBranch() > 15.0);

    t.setMode(dsp::TimingMode::Fixed);
    const int fade = samples(dsp::TimingNetwork::switchFadeSeconds);
    const double largestJump = (t.getFastBranch() - before) / fade + 0.01;

    for (int n = 0; n < fade + 10; ++n)
    {
        const double next = t.process(20.0);
        CHECK(std::abs(next - y) <= largestJump);
        y = next;
    }

    CHECK_THAT(y, WithinAbs(t.getFastBranch(), 1e-12));
}

TEST_CASE("Opto memory: none in the fitted cell; the mechanism works when enabled",
          "[controlpath][opto]")
{
    // Plan §9.5 expected a CdS "memory". The dataset fit puts the slow trap at zero (it adds
    // nothing to the fit; a 15 % trap costs 0.05 dB), so the fitted cell recovers the same after
    // 10 s of GR as after 0.5 s. The trap itself still works when switched on.
    const auto timeToRecover = [](double holdSeconds, double slowFraction)
    {
        dsp::ModelParams model;
        model.optoSlowFraction = slowFraction;
        dsp::ControlPath path;
        path.setModel(model);
        path.setSettings(settings(dsp::TimingMode::Manual, 1.0, 0.1, -40.0, 4.0));
        path.prepare(fs);
        const int end = samples(holdSeconds);
        const auto gr = runGr(path, end + samples(8.0),
                              [&](int n) { return n < end ? sine(-15.0, 1000.0, n) : 0.0; });
        return firstCrossing(gr, end, 1.0, false) - end;
    };

    const int fittedShort = timeToRecover(0.5, dsp::OptoConstants::slowFraction);
    const int fittedLong = timeToRecover(10.0, dsp::OptoConstants::slowFraction);
    REQUIRE(fittedShort > 0);
    CHECK(std::abs(fittedLong - fittedShort) <= samples(1.0e-3));

    const int trapShort = timeToRecover(0.5, 0.15);
    const int trapLong = timeToRecover(10.0, 0.15);
    REQUIRE(trapShort > 0);
    CHECK(trapLong > 4 * trapShort);
}

TEST_CASE("Opto cell: steady GR equals the target; zero target is exactly unity", "[opto]")
{
    dsp::OptoCell cell;
    cell.prepare(fs);

    for (double target : {0.5, 6.0, 15.0, 30.0})
    {
        INFO("target " << target << " dB");
        cell.reset();
        double gain = 0.0;

        for (int n = 0; n < samples(30.0); ++n)
            gain = cell.process(target);

        CHECK_THAT(-20.0 * std::log10(gain), WithinAbs(target, 1e-3));
        CHECK_THAT(cell.gainReductionDb(), WithinAbs(target, 1e-3));
    }

    cell.reset();
    CHECK(test::exactlyEqual(cell.process(0.0), 1.0));
}

TEST_CASE("Stereo link: linked channels share the GR, unlinked ones don't", "[controlpath]")
{
    for (bool linked : {true, false})
    {
        INFO((linked ? "linked" : "unlinked"));
        auto s = settings(dsp::TimingMode::Fixed, 1.0, 0.05, -30.0, 4.0);
        s.linked = linked;
        auto path = makePath(s);
        double gains[2]{};

        for (int n = 0; n < samples(0.2); ++n)
        {
            const double in[2]{sine(-10.0, 1000.0, n), 0.0};
            path.process(in, 2, gains, 2);
        }

        CHECK(gains[0] < 0.5);

        if (linked)
            CHECK(test::exactlyEqual(gains[1], gains[0]));
        else
            CHECK(test::exactlyEqual(gains[1], 1.0));
    }
}

TEST_CASE("One detector drives both outputs", "[controlpath]")
{
    auto s = settings(dsp::TimingMode::Fixed, 1.0, 0.05, -30.0, 4.0);
    s.linked = false; // a mono key still drives both channels
    auto path = makePath(s);
    double gains[2]{};

    for (int n = 0; n < samples(0.2); ++n)
    {
        const double x = sine(-10.0, 1000.0, n);
        path.process(&x, 1, gains, 2);
    }

    CHECK(gains[0] < 0.5);
    CHECK(test::exactlyEqual(gains[1], gains[0]));
}

TEST_CASE("Sidechain low cut keeps a 40 Hz tone out of the detector", "[controlpath]")
{
    const auto settledGr = [](double highpassHz)
    {
        auto s = settings(dsp::TimingMode::Manual, 1.0, 1.0, -30.0, 4.0);
        s.sidechainHighpassHz = highpassHz;
        auto path = makePath(s);
        return runGr(path, samples(2.0), [](int n) { return sine(-20.0, 40.0, n); }).back();
    };

    const double open = settledGr(0.0);
    const double cut = settledGr(150.0);
    CHECK(open > 4.0);
    // 2nd-order Butterworth at 150 Hz: 40 Hz is about 23 dB down, below the knee.
    CHECK(cut < 0.5);
}

TEST_CASE("Feedback topology keeps the static curve: 1 dB of GR at threshold", "[controlpath]")
{
    for (double ratio : {2.0, 10.0})
    {
        INFO("ratio " << ratio);
        dsp::ModelParams model;
        model.topology = dsp::Topology::Feedback;
        dsp::ControlPath path;
        path.setModel(model);
        path.setSettings(settings(dsp::TimingMode::Manual, 0.5, 1.0, -30.0, ratio));
        path.prepare(fs);
        const auto gr = runGr(path, samples(12.0), [](int n) { return sine(-30.0, 1000.0, n); });
        CHECK_THAT(gr.back(), WithinAbs(1.0, 0.2));
    }
}

TEST_CASE("An external key is always detected feed-forward", "[controlpath]")
{
    // Feedback listens to the attenuator's output, which an external key isn't.
    dsp::ModelParams model;
    model.topology = dsp::Topology::Feedback;
    dsp::ControlPath feedback, feedForward;
    feedback.setModel(model);

    for (auto* path : {&feedback, &feedForward})
    {
        path->setSettings(settings(dsp::TimingMode::Manual, 1.0, 0.3, -30.0, 4.0));
        path->prepare(fs);
    }

    for (int n = 0; n < samples(1.0); ++n)
    {
        const double x = sine(-10.0 - 20.0 * ((n / 9600) % 2), 1000.0, n);
        double a = 0.0, b = 0.0;
        feedback.process(&x, 1, &a, 1, true);
        feedForward.process(&x, 1, &b, 1, true);
        REQUIRE(test::exactlyEqual(a, b));
    }
}

TEST_CASE("Relinking fades to the stronger channel and shares its release history",
          "[controlpath][stereo]")
{
    for (auto mode : {dsp::TimingMode::Manual, dsp::TimingMode::Fixed,
                      dsp::TimingMode::FixedManual, dsp::TimingMode::FixedOpto})
        for (int leader : {0, 1})
        {
            CAPTURE(static_cast<int>(mode), leader);
            auto s = settings(mode, 0.5, 10.0, -52.0, 6.0);
            s.linked = false;
            auto path = makePath(s);
            double x[2]{}, gains[2]{};
            x[leader] = 0.5;
            for (int n = 0; n < samples(1.0); ++n)
                path.process(x, 2, gains, 2);
            REQUIRE(gains[leader] < 0.1);
            REQUIRE(gains[1 - leader] > 0.99);

            // Silence makes the independent histories release at their natural rates.
            // Reverse twice during the transition. Neither edge can jump a whole channel.
            x[leader] = 0.0;
            for (bool link : {true, false, true})
            {
                s.linked = link;
                path.setSettings(s);
                for (int i = 0; i < samples(0.010); ++i)
                {
                    const auto before = gains[1 - leader];
                    path.process(x, 2, gains, 2);
                    REQUIRE(std::abs(gains[1 - leader] - before) < 0.002);
                }
            }

            for (int i = 0; i < samples(0.040); ++i)
                path.process(x, 2, gains, 2);
            CHECK_THAT(gains[0], WithinAbs(gains[1], 1.0e-12));
            if (mode == dsp::TimingMode::Manual)
                CHECK(gains[leader] < 0.1); // the long tail survived relinking

            s.linked = false;
            path.setSettings(s);
            for (int i = 0; i < samples(0.1); ++i)
                path.process(x, 2, gains, 2);
            CHECK_THAT(gains[0], WithinAbs(gains[1], 1.0e-10));
        }
}

TEST_CASE("Relinking blends only the applied gain: each cell, and a feedback detector, keeps its own",
          "[controlpath][stereo]")
{
    // A link reversed within the 50 ms blend leaves both envelopes exactly where an unlinked twin's
    // are: the blend is applied after the cells, so neither the cells nor a feedback detector
    // (which hears its own cell's gain) may see it.
    for (auto topology : {dsp::Topology::FeedForward, dsp::Topology::Feedback})
    {
        CAPTURE(static_cast<int>(topology));
        auto s = settings(dsp::TimingMode::Manual, 0.5, 10.0, -52.0, 6.0);
        s.linked = false;
        auto path = makePath(s);
        auto twin = makePath(s);
        auto model = path.getModel();
        model.topology = topology;
        path.setModel(model);
        twin.setModel(model);

        const double x[2]{0.5, 0.05}; // both above threshold, the follower 26 dB quieter
        double gains[2]{}, twinGains[2]{};
        const auto step = [&]
        {
            path.process(x, 2, gains, 2);
            twin.process(x, 2, twinGains, 2);
        };

        for (int n = 0; n < samples(0.5); ++n)
            step();

        s.linked = true;
        path.setSettings(s);
        for (int n = 0; n < samples(0.010); ++n)
            step();
        REQUIRE(path.isRelinking());
        REQUIRE(gains[1] < twinGains[1] * 0.99); // the blend is audible on the follower

        s.linked = false;
        path.setSettings(s);
        for (int n = 0; n < samples(0.030); ++n)
            step();
        REQUIRE_FALSE(path.isRelinking());
        CHECK_THAT(gains[0], WithinAbs(twinGains[0], 1.0e-12));
        CHECK_THAT(gains[1], WithinAbs(twinGains[1], 1.0e-12));
    }
}

TEST_CASE("The Network topology links without the relinking blend", "[controlpath][stereo]")
{
    auto s = settings(dsp::TimingMode::Manual, 0.5, 10.0, -52.0, 6.0);
    s.linked = false;
    auto path = makePath(s);
    auto model = path.getModel();
    model.topology = dsp::Topology::Network;
    path.setModel(model);

    s.linked = true;
    path.setSettings(s);
    CHECK_FALSE(path.isRelinking());

    // Switching to Network mid-blend ends it too, so a later topology change starts clean.
    auto other = makePath(settings(dsp::TimingMode::Manual, 0.5, 10.0, -52.0, 6.0));
    auto unlinked = s;
    unlinked.linked = false;
    other.setSettings(unlinked);
    other.setSettings(s);
    REQUIRE(other.isRelinking());
    other.setModel(model);
    CHECK_FALSE(other.isRelinking());
}
