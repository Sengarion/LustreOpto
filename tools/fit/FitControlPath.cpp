// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// lustreopto-fit: fits the control path's dynamics to the CL 1B dataset (docs/RESEARCH_AND_PLAN.md
// §7.4, Phase 3). No JUCE: it runs the plugin's own dsp::ControlPath, so the fitted model is the
// shipped model, sample for sample.
//
// For every recording (row) it runs the control path on the input x, predicts the output as
// reference gain * attenuator gain * x, and compares 10 ms frame energies with the measured output
// y (which lags x by one sample). The error of a frame is 10 log10(predicted / measured) in dB;
// frames where the input is below -50 dBFS RMS are skipped. The loss is the RMS of that error over
// all frames of all rows: the "GR-envelope error".
//
// That error can't see gain changes faster than a frame, so `fit` on the training split adds three
// scores from FineScores.h (bass harmonics, onsets, steady tones) and the service manual's release
// calibration (10 dB back in about 10 s); `eval` prints them. --loss envelope fits the frame error
// alone.
//
// The reference gain (interface plus the unit's insertion loss) is measured per ratio marking on
// the threshold 0 dBu rows, from frames with the input between -50 and -30 dBFS, where those rows
// don't compress (docs/DECISIONS.md 2026-11-21).
//
// Free parameters (all fitted in log space): the MANUAL attack and release times at knob index 0, 2
// and 4, the opto on/off times, the slow-trap fraction and time, and the detector low-pass corner.
//
// Usage:
//   lustreopto-fit <data/converted> eval [options]   evaluate one parameter set, per-row table
//   lustreopto-fit <data/converted> fit  [options]   Nelder-Mead from the given parameter set
// Options:
//   --topology ff|fb|net     detector before (ff) or after (fb) the attenuator, or the service
//                            manual's network (net: gamma, rr2/rr6/rr10, vk; no static curve;
//                            starts from dsp::NetworkFit) [ff]
//   --split train|test       which file to use                                   [train]
//   --seconds S              seconds of each row to use (from its start)         [40]
//   --threads N              worker threads                                      [16]
//   --iterations N           Nelder-Mead iterations                              [800]
//   --freeze a,b,...         parameter names to keep fixed
//   --set name=value         start value (times in seconds, lpf in Hz)          (repeatable)
//   (knee, s2, sb, offset: the static curve, defaults from dsp::StaticFit)
//   --law scale              knob times = ka / kr x their markings (see useScaleLaw)
//   (neg: the rectifier's negative half; rk: the release's knee in dB)
//   --loss all|envelope      what `fit` minimises (all needs the train split, 40 s or more)  [all]
//   --trace ROW FILE         write ROW's frames (t, input dB, measured, model gain dB) as CSV

#include "dsp/Calibration.h"
#include "dsp/ControlPath.h"
#include "dsp/GainComputer.h"

#include "FineScores.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace dsp = lustreopto::dsp;

namespace
{
constexpr double sampleRate = 48000.0;
constexpr int frameSamples = 480;      // 10 ms
constexpr double warmupSeconds = 1.0;  // not scored: the model starts from rest
constexpr double minInputDbfs = -50.0; // frames quieter than this aren't scored

//==============================================================================
// .npy reading (float32, little-endian)

struct NpyArray
{
    std::vector<std::size_t> shape;
    bool fortranOrder = false;
    const float* data = nullptr;
    std::size_t mappedBytes = 0;
    void* mapping = nullptr;
};

NpyArray mapNpy(const std::string& path)
{
    const int fd = ::open(path.c_str(), O_RDONLY);

    if (fd < 0)
        throw std::runtime_error("cannot open " + path);

    struct stat st{};
    ::fstat(fd, &st);
    const auto size = static_cast<std::size_t>(st.st_size);
    void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);

    if (map == MAP_FAILED)
        throw std::runtime_error("cannot map " + path);

    const auto* bytes = static_cast<const unsigned char*>(map);

    if (size < 10 || std::memcmp(bytes, "\x93NUMPY", 6) != 0)
        throw std::runtime_error(path + " is not a .npy file");

    const int major = bytes[6];
    std::size_t headerLength = 0, headerStart = 0;

    if (major == 1)
    {
        headerLength = bytes[8] | (static_cast<std::size_t>(bytes[9]) << 8);
        headerStart = 10;
    }
    else
    {
        headerLength = bytes[8] | (static_cast<std::size_t>(bytes[9]) << 8) |
                       (static_cast<std::size_t>(bytes[10]) << 16) |
                       (static_cast<std::size_t>(bytes[11]) << 24);
        headerStart = 12;
    }

    const std::string header(reinterpret_cast<const char*>(bytes + headerStart), headerLength);

    if (header.find("'<f4'") == std::string::npos)
        throw std::runtime_error(path + ": expected little-endian float32");

    NpyArray a;
    a.fortranOrder = header.find("'fortran_order': True") != std::string::npos;
    const auto open = header.find('(', header.find("'shape'"));
    const auto close = header.find(')', open);
    std::stringstream dims(header.substr(open + 1, close - open - 1));
    std::string item;

    while (std::getline(dims, item, ','))
        if (item.find_first_of("0123456789") != std::string::npos)
            a.shape.push_back(std::stoul(item));

    a.data = reinterpret_cast<const float*>(bytes + headerStart + headerLength);
    a.mapping = map;
    a.mappedBytes = size;
    return a;
}

//==============================================================================
// Rows and parameters

struct Row
{
    int index = 0;
    double thresholdDbu = 0.0;
    double ratio = 2.0;
    int attackIndex = 0;  // 0, 1, 2 for knob index 0, 2, 4
    int releaseIndex = 0; // ditto
    const float* x = nullptr;
    const float* y = nullptr;
    long length = 0;
    double referenceGain = 1.0;
};

/** Parameter vector, natural units. */
struct Params
{
    // Time constants at knob index 0, 2, 4. Defaults: the frozen fit (dsp::TimingFit).
    std::array<double, 3> attack = dsp::TimingFit::attackSeconds;
    std::array<double, 3> release = dsp::TimingFit::releaseSeconds;
    dsp::ModelParams model;
    double attackScale = 1.0, releaseScale = 1.0; // --law scale only
    double datasetOffsetDbu = dsp::StaticFit::datasetDbuAtZeroDbfs;
};

const std::vector<std::string> parameterNames{
    "a0", "a2",  "a4", "r0", "r2", "r4",   "on", "off", "beta", "slow", "lpf", "ka", "kr",
    "knee", "s2", "sb", "offset", // static curve; offset = the dataset's 0 dBFS in dBu
    "gamma", "rr2", "rr6", "rr10", "vk", // network: cell exponent, Ratio ohms, release offset V
    "neg", "rk"}; // detector's negative half; release knee dB

/** --law scale: the knob times are a fixed fraction of their markings. The markings at knob
    index 0 / 2 / 4 are the log-law values at positions 0, 0.5 and 1; "ka" and "kr" scale the
    attack and release markings to time constants, and a0...r4 are ignored. */
bool useScaleLaw = false;

double marking(double minValue, double maxValue, int index)
{
    return dsp::logKnobValue(minValue, maxValue, 0.25 * index); // knob index 0...4
}

std::vector<double> toVector(const Params& p)
{
    return {p.attack[0],          p.attack[1],           p.attack[2],
            p.release[0],         p.release[1],          p.release[2],
            p.model.optoOnSeconds, p.model.optoOffSeconds, p.model.optoSlowFraction,
            p.model.optoSlowSeconds, p.model.detectorLowpassHz, p.attackScale, p.releaseScale,
            p.model.kneeDb, p.model.slopeAtRatio2, p.model.slopePerRatioStep, p.datasetOffsetDbu,
            p.model.cellGamma, p.model.ratioOhms[0], p.model.ratioOhms[1], p.model.ratioOhms[2],
            p.model.releaseOffsetVolts, p.model.detectorNegativeGain, p.model.releaseKneeDb};
}

Params fromVector(const std::vector<double>& v, dsp::Topology topology)
{
    Params p;
    p.attack = {v[0], v[1], v[2]};
    p.release = {v[3], v[4], v[5]};
    p.attackScale = v[11];
    p.releaseScale = v[12];
    p.model.kneeDb = v[13];
    p.model.slopeAtRatio2 = v[14];
    p.model.slopePerRatioStep = v[15];
    p.datasetOffsetDbu = v[16];
    p.model.cellGamma = v[17];
    p.model.ratioOhms = {v[18], v[19], v[20]};
    p.model.releaseOffsetVolts = v[21];
    p.model.detectorNegativeGain = v[22];
    p.model.releaseKneeDb = v[23];

    if (useScaleLaw)
    {
        using HW = dsp::HardwareRanges;

        for (int i = 0; i < 3; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            p.attack[k] = v[11] * 1.0e-3 * marking(HW::attackMinMs, HW::attackMaxMs, 2 * i);
            p.release[k] =
                v[12] * marking(HW::releaseMinSeconds, HW::releaseMaxSeconds, 2 * i);
        }
    }
    p.model.optoOnSeconds = v[6];
    p.model.optoOffSeconds = v[7];
    p.model.optoSlowFraction = v[8];
    p.model.optoSlowSeconds = v[9];
    p.model.detectorLowpassHz = v[10];
    p.model.topology = topology;
    p.model.attackSeconds = p.attack;
    p.model.releaseSeconds = p.release;
    return p;
}

struct Score
{
    double sumSquares = 0.0;
    double sum = 0.0;
    long frames = 0;

    double rms() const
    {
        return frames > 0 ? std::sqrt(sumSquares / static_cast<double>(frames)) : 0.0;
    }
    double mean() const { return frames > 0 ? sum / static_cast<double>(frames) : 0.0; }

    // FineScores.h, on the rows at threshold -20 and -30 dBu only.
    double harmonicError = 0.0, harmonicSize = 0.0; ///< sums over the windows, squared, of (%)
    double amountError = 0.0; ///< ditto, of the harmonics' sizes alone, whatever their phase
    std::array<double, 2> modelAmount{}, hardwareAmount{}; ///< sums of H2 and H3 (%)
    int windows = 0;
    double onsetError = 0.0; ///< sum of squared dB
    int onsetBins = 0;
};

/** Where to look for what the frame error can't see; empty: nowhere. */
struct FinePlaces
{
    std::vector<fine::HarmonicWindow> sweep;
    std::vector<long> onsets;
};

double db(double power)
{
    return 10.0 * std::log10(std::max(power, 1.0e-30));
}

/** Adds FineScores.h's bass and onset errors of one row's predicted output. */
void scoreFineDetail(const Row& row, const std::vector<double>& output, const FinePlaces& places,
                     Score& score)
{
    const auto n = static_cast<long>(output.size());

    for (const auto& window : places.sweep)
    {
        if (window.begin() + window.length() > n)
            continue;

        const std::vector<double> measured(row.y + window.begin() + 1,
                                           row.y + window.begin() + 1 + window.length());
        const auto hardware = window.analyse(measured.data());
        const auto model = window.analyse(output.data() + window.begin());

        for (std::size_t h = 0; h < hardware.size(); ++h)
        {
            score.harmonicError += 1.0e4 * std::norm(model[h] - hardware[h]);
            score.harmonicSize += 1.0e4 * std::norm(hardware[h]);
            const double amount = 100.0 * std::abs(model[h]);
            const double wanted = 100.0 * std::abs(hardware[h]);
            score.amountError += (amount - wanted) * (amount - wanted);

            if (h < 2)
            {
                score.modelAmount[h] += amount;
                score.hardwareAmount[h] += wanted;
            }
        }

        ++score.windows;
    }

    for (const long onset : places.onsets)
        for (std::size_t bin = 0; bin + 1 < fine::onsetEdges.size(); ++bin)
        {
            const long from = onset + fine::onsetEdges[bin], to = onset + fine::onsetEdges[bin + 1];

            if (to > n)
                break;

            double ex = 0.0, em = 0.0, eh = 0.0;

            for (long i = from; i < to; ++i)
            {
                ex += static_cast<double>(row.x[i]) * row.x[i];
                em += static_cast<double>(row.y[i + 1]) * row.y[i + 1];
                eh += output[static_cast<std::size_t>(i)] * output[static_cast<std::size_t>(i)];
            }

            if (db(ex / static_cast<double>(to - from)) > -35.0 && em > 0.0)
            {
                const double e = db(eh) - db(em);
                score.onsetError += e * e;
                ++score.onsetBins;
            }
        }
}

/** Runs one row; returns its score. trace, if given, receives one line per frame. */
Score evaluateRow(const Row& row, const Params& p, long samples, const FinePlaces& places,
                  std::ostream* trace = nullptr)
{
    dsp::ControlSettings s;
    s.thresholdDbfs = row.thresholdDbu - p.datasetOffsetDbu;
    s.ratio = row.ratio;
    // The row's knob markings; the model's law turns them into p.attack / p.release.
    using HW = dsp::HardwareRanges;
    s.attackSeconds = 1.0e-3 * marking(HW::attackMinMs, HW::attackMaxMs, 2 * row.attackIndex);
    s.releaseSeconds = marking(HW::releaseMinSeconds, HW::releaseMaxSeconds, 2 * row.releaseIndex);
    s.timing = dsp::TimingMode::Manual;

    dsp::ControlPath path;
    path.setModel(p.model);
    path.setSettings(s);
    path.prepare(sampleRate);

    const long n = std::min(samples, row.length - 1);
    const long warmup = static_cast<long>(warmupSeconds * sampleRate);
    Score score;
    double ex = 0.0, em = 0.0, eh = 0.0;

    const bool scoreFine = row.thresholdDbu < -15.0 && (!places.sweep.empty() || !places.onsets.empty());
    std::vector<double> output(scoreFine ? static_cast<std::size_t>(n) : 0);

    for (long i = 0; i < n; ++i)
    {
        const double x = static_cast<double>(row.x[i]);
        double gain = 1.0;
        path.process(&x, 1, &gain, 1);

        const double predicted = row.referenceGain * gain * x;
        const double measured = static_cast<double>(row.y[i + 1]);

        if (scoreFine)
            output[static_cast<std::size_t>(i)] = predicted;

        ex += x * x;
        em += measured * measured;
        eh += predicted * predicted;

        if ((i + 1) % frameSamples == 0)
        {
            const double inputDb = db(ex / frameSamples);

            if (i >= warmup && inputDb > minInputDbfs && em > 0.0)
            {
                const double e = db(eh) - db(em);
                score.sumSquares += e * e;
                score.sum += e;
                ++score.frames;
            }

            if (trace != nullptr)
                *trace << static_cast<double>(i + 1) / sampleRate << ',' << inputDb << ','
                       << db(em / ex) << ',' << db(eh / ex) << '\n';

            ex = em = eh = 0.0;
            path.flushDenormals();
        }
    }

    if (scoreFine)
        scoreFineDetail(row, output, places, score);

    return score;
}

/** Scores all rows on a pool of threads. */
std::vector<Score> evaluateAll(const std::vector<Row>& rows, const Params& p, long samples,
                               int threads, const FinePlaces& places)
{
    std::vector<Score> scores(rows.size());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;

    for (int t = 0; t < threads; ++t)
        pool.emplace_back(
            [&]
            {
                for (std::size_t i = next++; i < rows.size(); i = next++)
                    scores[i] = evaluateRow(rows[i], p, samples, places);
            });

    for (auto& t : pool)
        t.join();

    return scores;
}

double totalRms(const std::vector<Score>& scores)
{
    double ss = 0.0;
    long frames = 0;

    for (const auto& s : scores)
    {
        ss += s.sumSquares;
        frames += s.frames;
    }

    return frames > 0 ? std::sqrt(ss / static_cast<double>(frames)) : 0.0;
}

//==============================================================================
// The scores FineScores.h adds, over all rows.

struct FineTotals
{
    double harmonicError = 0.0; ///< % of the fundamental, RMS over the windows
    double harmonicSize = 0.0;  ///< the hardware's own harmonics, likewise
    double balanced = 0.0;      ///< see below
    std::array<std::array<double, 9>, 4> amounts{}; ///< model H2, hardware H2, model H3, hardware H3
    double onsetDb = 0.0;       ///< RMS over onsets and bins
};

/** balanced: per attack/release pair the harmonic error over the hardware's own harmonics (plus
    0.3 %, the level where the tubes and noise take over), RMS over the nine pairs. Without it only
    the fastest release would count: its distortion is several times the others'. The error counts
    the harmonics' sizes three times on top of the complex difference: on that alone the fit makes
    a harmonic too weak wherever its phase is off, and the ear hears the amount, not the phase. */
FineTotals fineTotals(const std::vector<Row>& rows, const std::vector<Score>& scores)
{
    FineTotals t;
    std::array<double, 9> error{}, amount{}, sizeOf{}, windows{};
    double onset = 0.0, bins = 0.0;

    for (std::size_t i = 0; i < rows.size(); ++i)
    {
        const auto pair = static_cast<std::size_t>(rows[i].attackIndex * 3 + rows[i].releaseIndex);
        error[pair] += scores[i].harmonicError;
        amount[pair] += scores[i].amountError;
        t.amounts[0][pair] += scores[i].modelAmount[0];
        t.amounts[1][pair] += scores[i].hardwareAmount[0];
        t.amounts[2][pair] += scores[i].modelAmount[1];
        t.amounts[3][pair] += scores[i].hardwareAmount[1];
        sizeOf[pair] += scores[i].harmonicSize;
        windows[pair] += scores[i].windows;
        onset += scores[i].onsetError;
        bins += scores[i].onsetBins;
    }

    t.onsetDb = bins > 0.0 ? std::sqrt(onset / bins) : 0.0;
    const double all = std::accumulate(windows.begin(), windows.end(), 0.0);

    if (all <= 0.0)
        return t;

    t.harmonicError = std::sqrt(std::accumulate(error.begin(), error.end(), 0.0) / all);
    t.harmonicSize = std::sqrt(std::accumulate(sizeOf.begin(), sizeOf.end(), 0.0) / all);

    for (std::size_t k = 0; k < 9; ++k)
        if (windows[k] > 0.0)
        {
            for (auto& a : t.amounts)
                a[k] /= windows[k];

            const double ratio = std::sqrt((error[k] + 3.0 * amount[k]) / windows[k]) /
                                 (std::sqrt(sizeOf[k] / windows[k]) + 0.3);
            t.balanced += ratio * ratio / 9.0;
        }

    t.balanced = std::sqrt(t.balanced);
    return t;
}

/** Seconds from 10 dB of GR to 0.25 dB at the slowest Release with no signal: the release law
    (dsp::TimingNetwork) solved for time. The service manual's calibration says "approx. 10 sec";
    ControlPathTests.cpp accepts 5...15 s. */
double manualCalibrationSeconds(const Params& p)
{
    return p.release[2] * ((10.0 - 0.25) / p.model.releaseKneeDb + std::log(10.0 / 0.25));
}

double steadyToneError(const Params& p)
{
    return fine::steadyToneError(p.model.kneeDb, p.model.slopeAtRatio2, p.model.slopePerRatioStep,
                                 p.datasetOffsetDbu);
}

void printFine(const Params& p, const FineTotals& t)
{
    if (t.harmonicSize > 0.0)
    {
        std::printf("  bass sweep: harmonic error %.3f %% (the hardware's harmonics: %.3f %%), "
                    "balanced %.3f\n",
                    t.harmonicError, t.harmonicSize, t.balanced);
        const std::array<const char*, 4> names{"H2 model   ", "H2 hardware", "H3 model   ",
                                               "H3 hardware"};
        std::printf("    %%, mean over the sweep: atk0 rel0/2/4, atk2 rel0/2/4, atk4 rel0/2/4\n");

        for (std::size_t n = 0; n < names.size(); ++n)
        {
            std::printf("    %s", names[n]);
            for (const double a : t.amounts[n])
                std::printf(" %5.2f", a);
            std::printf("\n");
        }
    }

    std::printf("  onsets, first 30 ms: %.3f dB RMS\n", t.onsetDb);

    if (p.model.topology == dsp::Topology::FeedForward)
        std::printf("  steady tones %.3f dB RMS; slowest release, 10 dB to 0.25 dB: %.2f s\n",
                    steadyToneError(p), manualCalibrationSeconds(p));
}

//==============================================================================
// Reference gain per ratio: median frame gain of the threshold-0 rows with the input between -50
// and -30 dBFS.

void setReferenceGains(std::vector<Row>& rows, long samples)
{
    std::map<double, std::vector<double>> gains;

    for (const auto& row : rows)
    {
        if (row.thresholdDbu != 0.0)
            continue;

        const long n = std::min(samples, row.length - 1);

        for (long start = 0; start + frameSamples <= n; start += frameSamples)
        {
            double ex = 0.0, ey = 0.0;

            for (long i = start; i < start + frameSamples; ++i)
            {
                ex += static_cast<double>(row.x[i]) * row.x[i];
                ey += static_cast<double>(row.y[i + 1]) * row.y[i + 1];
            }

            const double level = db(ex / frameSamples);

            if (level > -50.0 && level < -30.0 && ey > 0.0)
                gains[row.ratio].push_back(db(ey) - db(ex));
        }
    }

    for (auto& row : rows)
    {
        auto& g = gains[row.ratio];

        if (g.empty())
            throw std::runtime_error("no quiet frames for the reference gain");

        std::nth_element(g.begin(), g.begin() + static_cast<long>(g.size() / 2), g.end());
        row.referenceGain = std::pow(10.0, g[g.size() / 2] / 20.0);
    }
}

std::vector<Row> loadRows(const std::string& root, const std::string& split, NpyArray& x,
                          NpyArray& y)
{
    x = mapNpy(root + "/" + split + "/x.npy");
    y = mapNpy(root + "/" + split + "/y.npy");
    const NpyArray z = mapNpy(root + "/" + split + "/z.npy");

    if (x.shape.size() != 2 || y.shape != x.shape || z.shape.size() != 2 || z.shape[1] != 4 ||
        z.shape[0] != x.shape[0] || x.fortranOrder || y.fortranOrder)
        throw std::runtime_error("unexpected array shapes");

    const std::size_t count = x.shape[0];
    const auto length = static_cast<long>(x.shape[1]);
    const auto zAt = [&](std::size_t r, std::size_t c)
    { return static_cast<double>(z.fortranOrder ? z.data[c * count + r] : z.data[r * 4 + c]); };

    std::vector<Row> rows;

    for (std::size_t r = 0; r < count; ++r)
    {
        Row row;
        row.index = static_cast<int>(r);
        // Columns [threshold, ratio, attack, release] (docs/RESEARCH_AND_PLAN.md §7.1).
        row.thresholdDbu = -40.0 * zAt(r, 0);
        row.ratio = 2.0 + 8.0 * zAt(r, 1);
        row.attackIndex = static_cast<int>(std::lround(zAt(r, 2) * 2.0));
        row.releaseIndex = static_cast<int>(std::lround(zAt(r, 3) * 2.0));
        row.x = x.data + r * static_cast<std::size_t>(length);
        row.y = y.data + r * static_cast<std::size_t>(length);
        row.length = length;
        rows.push_back(row);
    }

    return rows;
}

//==============================================================================
// Nelder-Mead in log space over the free parameters.

std::vector<double> nelderMead(const std::function<double(const std::vector<double>&)>& f,
                               std::vector<double> start, double step, int iterations)
{
    const std::size_t n = start.size();
    std::vector<std::vector<double>> simplex{start};
    std::vector<double> values{f(start)};

    for (std::size_t i = 0; i < n; ++i)
    {
        auto v = start;
        v[i] += step;
        simplex.push_back(v);
        values.push_back(f(v));
    }

    const auto combine = [](const std::vector<double>& a, const std::vector<double>& b, double t)
    {
        std::vector<double> r(a.size());

        for (std::size_t i = 0; i < a.size(); ++i)
            r[i] = a[i] + t * (b[i] - a[i]);

        return r;
    };

    for (int it = 0; it < iterations; ++it)
    {
        std::vector<std::size_t> order(n + 1);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](std::size_t a, std::size_t b) { return values[a] < values[b]; });
        std::vector<std::vector<double>> s2;
        std::vector<double> v2;

        for (auto i : order)
        {
            s2.push_back(simplex[i]);
            v2.push_back(values[i]);
        }

        simplex = std::move(s2);
        values = std::move(v2);

        if (it % 10 == 0)
            std::cerr << "iteration " << it << ": best " << values[0] << " dB, worst "
                      << values[n] << " dB\n";

        if (values[n] - values[0] < 1.0e-5)
            break;

        std::vector<double> centroid(n, 0.0);

        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                centroid[j] += simplex[i][j] / static_cast<double>(n);

        const auto reflected = combine(centroid, simplex[n], -1.0);
        const double fr = f(reflected);

        if (fr < values[0])
        {
            const auto expanded = combine(centroid, simplex[n], -2.0);
            const double fe = f(expanded);
            simplex[n] = fe < fr ? expanded : reflected;
            values[n] = std::min(fe, fr);
        }
        else if (fr < values[n - 1])
        {
            simplex[n] = reflected;
            values[n] = fr;
        }
        else
        {
            const auto contracted = combine(centroid, simplex[n], 0.5);
            const double fc = f(contracted);

            if (fc < values[n])
            {
                simplex[n] = contracted;
                values[n] = fc;
            }
            else
                for (std::size_t i = 1; i <= n; ++i)
                {
                    simplex[i] = combine(simplex[0], simplex[i], 0.5);
                    values[i] = f(simplex[i]);
                }
        }
    }

    const auto best = std::min_element(values.begin(), values.end()) - values.begin();
    return simplex[static_cast<std::size_t>(best)];
}

void printParams(const Params& p)
{
    std::printf("  attack  idx0 %.4g ms   idx2 %.4g ms   idx4 %.4g ms\n", p.attack[0] * 1e3,
                p.attack[1] * 1e3, p.attack[2] * 1e3);
    std::printf("  release idx0 %.4g s    idx2 %.4g s    idx4 %.4g s\n", p.release[0],
                p.release[1], p.release[2]);
    if (useScaleLaw)
        std::printf("  scale law: attack %.4g x marking, release %.4g x marking\n", p.attackScale,
                    p.releaseScale);

    if (p.model.topology != dsp::Topology::Network)
        std::printf("  release knee %.4g dB, detector's negative half x %.4g\n",
                    p.model.releaseKneeDb, p.model.detectorNegativeGain);

    std::printf("  static: knee %.4g dB, slope %.4g + %.4g (m - 2), dataset 0 dBFS = %.4g dBu\n",
                p.model.kneeDb, p.model.slopeAtRatio2, p.model.slopePerRatioStep,
                p.datasetOffsetDbu);
    if (p.model.topology == dsp::Topology::Network)
        std::printf("  network: gamma %.4g, Ratio %.4g / %.4g / %.4g ohm at 2 / 6 / 10, release "
                    "offset %.4g V\n",
                    p.model.cellGamma, p.model.ratioOhms[0], p.model.ratioOhms[1],
                    p.model.ratioOhms[2], p.model.releaseOffsetVolts);

    std::printf("  opto on %.4g ms, off %.4g ms, slow fraction %.4g, slow %.4g s; detector LPF "
                "%.4g Hz\n",
                p.model.optoOnSeconds * 1e3, p.model.optoOffSeconds * 1e3,
                p.model.optoSlowFraction, p.model.optoSlowSeconds, p.model.detectorLowpassHz);
}

void printTable(const std::vector<Row>& rows, const std::vector<Score>& scores)
{
    std::printf("  row  thr dBu  ratio  atk  rel   frames   RMS dB   mean dB\n");

    for (std::size_t i = 0; i < rows.size(); ++i)
        std::printf("  %3d  %6.0f  %5.0f  %3d  %3d  %7ld  %7.3f  %+7.3f\n", rows[i].index,
                    rows[i].thresholdDbu, rows[i].ratio, rows[i].attackIndex * 2,
                    rows[i].releaseIndex * 2, scores[i].frames, scores[i].rms(),
                    scores[i].mean());

    // Per attack x release index: where the timing fits and where it doesn't.
    std::printf("  by attack/release index (RMS dB):\n          rel0    rel2    rel4\n");

    for (int a = 0; a < 3; ++a)
    {
        std::printf("  atk%d ", a * 2);

        for (int r = 0; r < 3; ++r)
        {
            double ss = 0.0;
            long frames = 0;

            for (std::size_t i = 0; i < rows.size(); ++i)
                if (rows[i].attackIndex == a && rows[i].releaseIndex == r)
                {
                    ss += scores[i].sumSquares;
                    frames += scores[i].frames;
                }

            std::printf("  %6.3f", frames > 0 ? std::sqrt(ss / static_cast<double>(frames)) : 0.0);
        }

        std::printf("\n");
    }
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 3)
        {
            std::cerr << "usage: lustreopto-fit <data/converted> eval|fit [options]\n";
            return 1;
        }

        const std::string root = argv[1];
        const std::string mode = argv[2];
        std::string split = "train";
        double seconds = 40.0;
        int threads = 16, iterations = 800;
        dsp::Topology topology = dsp::Topology::FeedForward;
        std::vector<std::string> frozen;
        Params start;

        // --topology net starts from the network's own fit (dsp::NetworkFit), not the
        // feed-forward one; --set still overrides it.
        for (int i = 3; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--topology" && std::string(argv[i + 1]) == "net")
            {
                start.model = dsp::networkFitModel();
                start.attack = dsp::NetworkFit::attackSeconds;
                start.release = dsp::NetworkFit::releaseSeconds;
                start.datasetOffsetDbu = dsp::NetworkFit::datasetDbuAtZeroDbfs;
            }

        auto startVector = toVector(start);
        bool envelopeOnly = false;
        int traceRow = -1;
        std::string traceFile;

        for (int i = 3; i < argc; ++i)
        {
            const std::string a = argv[i];
            const auto next = [&]
            {
                if (i + 1 >= argc)
                    throw std::runtime_error("missing value after " + a);
                return std::string(argv[++i]);
            };

            if (a == "--topology")
            {
                const auto t = next();
                topology = t == "fb"    ? dsp::Topology::Feedback
                           : t == "net" ? dsp::Topology::Network
                                        : dsp::Topology::FeedForward;
            }
            else if (a == "--split")
                split = next();
            else if (a == "--seconds")
                seconds = std::stod(next());
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--iterations")
                iterations = std::stoi(next());
            else if (a == "--freeze")
            {
                std::stringstream list(next());
                std::string name;

                while (std::getline(list, name, ','))
                    frozen.push_back(name);
            }
            else if (a == "--set")
            {
                const auto kv = next();
                const auto eq = kv.find('=');
                const auto it = std::find(parameterNames.begin(), parameterNames.end(),
                                          kv.substr(0, eq));

                if (eq == std::string::npos || it == parameterNames.end())
                    throw std::runtime_error("bad --set " + kv);

                startVector[static_cast<std::size_t>(it - parameterNames.begin())] =
                    std::stod(kv.substr(eq + 1));
            }
            else if (a == "--law")
                useScaleLaw = next() == "scale";
            else if (a == "--loss")
                envelopeOnly = next() == "envelope";
            else if (a == "--trace")
            {
                traceRow = std::stoi(next());
                traceFile = next();
            }
            else
                throw std::runtime_error("unknown option " + a);
        }

        NpyArray x, y;
        auto rows = loadRows(root, split, x, y);
        const auto samples = static_cast<long>(seconds * sampleRate);
        setReferenceGains(rows, samples);

        FinePlaces places;
        places.onsets = fine::findOnsets(rows.front().x, std::min(samples, rows.front().length));

        if (split == "train" && seconds >= 40.0)
            places.sweep = fine::sweepWindows(rows.front().x);

        std::printf("%s, %zu rows, %.0f s each, topology %s\n", split.c_str(), rows.size(),
                    seconds,
                    topology == dsp::Topology::Feedback  ? "feedback"
                    : topology == dsp::Topology::Network ? "network"
                                                         : "feed-forward");

        if (traceRow >= 0)
        {
            std::ofstream out(traceFile);
            out << "seconds,input_dbfs,measured_gain_db,model_gain_db\n";
            const auto p = fromVector(startVector, topology);
            const auto& row = rows.at(static_cast<std::size_t>(traceRow));
            const auto s = evaluateRow(row, p, samples, {}, &out);
            std::printf("trace of row %d written to %s (RMS %.3f dB)\n", traceRow,
                        traceFile.c_str(), s.rms());
            return 0;
        }

        if (mode == "eval")
        {
            const auto p = fromVector(startVector, topology);
            printParams(p);
            const auto scores = evaluateAll(rows, p, samples, threads, places);
            printTable(rows, scores);
            printFine(p, fineTotals(rows, scores));
            std::printf("TOTAL RMS %.4f dB\n", totalRms(scores));
            return 0;
        }

        if (mode != "fit")
            throw std::runtime_error("mode must be eval or fit");

        // Free parameters in log space. The scale law and the per-index times exclude each other.
        const std::vector<const char*> perIndex{"a0", "a2", "a4", "r0", "r2", "r4"};
        const std::vector<const char*> scales{"ka", "kr"};

        for (const char* name : useScaleLaw ? perIndex : scales)
            frozen.emplace_back(name);

        // The static curve and the network's parameters belong to different topologies.
        const std::vector<const char*> staticCurve{"knee", "s2", "sb"};
        const std::vector<const char*> networkOnly{"gamma", "rr2", "rr6", "rr10", "vk"};
        const std::vector<const char*> decibelTiming{"neg", "rk"};

        for (const char* name : topology == dsp::Topology::Network ? staticCurve : networkOnly)
            frozen.emplace_back(name);

        if (topology == dsp::Topology::Network)
            for (const char* name : decibelTiming)
                frozen.emplace_back(name);

        if (!envelopeOnly && places.sweep.empty())
            throw std::runtime_error("--loss all needs --split train and --seconds 40 or more");

        std::vector<std::size_t> free;

        for (std::size_t i = 0; i < parameterNames.size(); ++i)
            if (std::find(frozen.begin(), frozen.end(), parameterNames[i]) == frozen.end())
                free.push_back(i);

        const auto expand = [&](const std::vector<double>& logFree)
        {
            auto v = startVector;

            for (std::size_t k = 0; k < free.size(); ++k)
                v[free[k]] = std::exp(logFree[k]);

            return v;
        };

        std::vector<double> logStart;

        for (auto i : free)
            logStart.push_back(std::log(startVector[i]));

        long evaluations = 0;
        const auto loss = [&](const std::vector<double>& logFree)
        {
            ++evaluations;
            const auto v = expand(logFree);

            // Keep the physics sane: the slow trap must be slower than the release, the low-pass
            // inside 20 kHz, the fraction below 1.
            if (v[8] > 1.0 || v[10] > 20000.0 || v[10] < 200.0)
                return 1.0e9;

            // The Ratio rheostat is 10 kOhm; the cell exponent stays physical.
            if (topology == dsp::Topology::Network &&
                (v[18] > 10.0e3 || v[19] > 10.0e3 || v[20] > 10.0e3 || v[17] < 0.2 || v[17] > 3.0))
                return 1.0e9;

            // The rectifier's halves are nearly equal, and "negative" is the weaker one.
            if (v[22] < 0.7 || v[22] > 1.0)
                return 1.0e9;

            const auto params = fromVector(v, topology);
            const auto scores = evaluateAll(rows, params, samples, threads, places);
            const double envelope = totalRms(scores);

            if (envelopeOnly)
                return envelope;

            // Weights: the envelope error stays the largest term (about 1 dB); the bass and onset
            // terms come to about a quarter and half of it. The last two only act as limits.
            const auto detail = fineTotals(rows, scores);
            const bool isFeedForward = topology == dsp::Topology::FeedForward;
            const double steady =
                isFeedForward ? 3.0 * std::max(0.0, steadyToneError(params) - 0.6) : 0.0;
            const double calibration =
                isFeedForward
                    ? 2.0 * std::max(0.0, std::log(5.5 / manualCalibrationSeconds(params)))
                    : 0.0;
            return std::hypot(std::hypot(envelope, 0.6 * detail.balanced, 0.25 * detail.onsetDb),
                              steady, calibration);
        };

        const auto best = nelderMead(loss, logStart, 0.3, iterations);
        const auto p = fromVector(expand(best), topology);
        std::printf("fit done after %ld evaluations\n", evaluations);
        printParams(p);
        const auto scores = evaluateAll(rows, p, samples, threads, places);
        printTable(rows, scores);
        printFine(p, fineTotals(rows, scores));
        std::printf("TOTAL RMS %.4f dB\n", totalRms(scores));

        std::printf("as options:");

        for (std::size_t i = 0; i < parameterNames.size(); ++i)
            std::printf(" --set %s=%.6g", parameterNames[i].c_str(), toVector(p)[i]);

        std::printf("\n");
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
