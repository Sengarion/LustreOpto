// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Renders the dataset's input through the plugin, one row per setting, for the colour comparison
// (tools/dataset/colour.py; DECISIONS 2026-11-24). Hidden ([.]): run by name with
//   LUSTREOPTO_DATA=<data/converted> LUSTREOPTO_COLOUR_OUT=<file.npy> [LUSTREOPTO_COLOUR_SECONDS=20]
//   LustreOptoTests "[colour]"
// Options (also for tools/dataset/response.py): LUSTREOPTO_COLOUR_SPLIT=test|train,
// LUSTREOPTO_COLOUR_ROWS=<the first N rows>, LUSTREOPTO_COLOUR_OVERSAMPLING=0...3 (Off...8x; 4x by
// default), LUSTREOPTO_COLOUR_THRESHOLD=<dBu for every row, instead of the row's own>.
//
// Each row of the test split: threshold, ratio and the attack/release knob markings from its z
// (columns [threshold, ratio, attack, release], plan §7.1), MANUAL timing, 4x, everything else at
// its default. Levels: the dataset's 0 dBFS is dsp::StaticFit::datasetDbuAtZeroDbfs, the
// plugin's is +22 dBu, so the input is scaled into the plugin's calibration and the output back.
// The output is shifted by the plugin's latency, so it lines up with x as the hardware's y does
// (give or take its one-sample lag).

#include <catch2/catch_test_macros.hpp>

#include "Parameters.h"
#include "PluginProcessor.h"
#include "FittedProcessor.h"
#include "dsp/Calibration.h"
#include "dsp/GainComputer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace params = lustreopto::params;
namespace dsp = lustreopto::dsp;

namespace
{
struct Npy
{
    std::vector<std::size_t> shape;
    bool fortran = false;
    std::streamoff dataOffset = 0;
};

Npy readHeader(std::ifstream& in)
{
    char magic[8];
    in.read(magic, 8);
    REQUIRE(std::string(magic + 1, 5) == "NUMPY");
    std::size_t length = 0;

    if (magic[6] == 1)
    {
        unsigned char b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        length = b[0] | (static_cast<std::size_t>(b[1]) << 8);
    }
    else
    {
        unsigned char b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        length = b[0] | (static_cast<std::size_t>(b[1]) << 8) |
                 (static_cast<std::size_t>(b[2]) << 16) | (static_cast<std::size_t>(b[3]) << 24);
    }

    std::string header(length, ' ');
    in.read(header.data(), static_cast<std::streamsize>(length));
    REQUIRE(header.find("'<f4'") != std::string::npos);
    Npy npy;
    npy.fortran = header.find("'fortran_order': True") != std::string::npos;
    const auto open = header.find('(', header.find("'shape'"));
    const auto close = header.find(')', open);
    std::string dims = header.substr(open + 1, close - open - 1);
    std::size_t start = 0;

    while (start < dims.size())
    {
        const auto comma = dims.find(',', start);
        const auto item = dims.substr(start, comma == std::string::npos ? std::string::npos
                                                                         : comma - start);

        if (item.find_first_of("0123456789") != std::string::npos)
            npy.shape.push_back(std::stoul(item));

        if (comma == std::string::npos)
            break;

        start = comma + 1;
    }

    npy.dataOffset = in.tellg();
    return npy;
}

void writeNpy(const std::string& path, std::size_t rows, std::size_t columns,
              const std::vector<float>& data)
{
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                         std::to_string(rows) + ", " + std::to_string(columns) + "), }";

    while ((10 + header.size() + 1) % 64 != 0)
        header += ' ';

    header += '\n';
    std::ofstream out(path, std::ios::binary);
    REQUIRE(out.good());
    out.write("\x93NUMPY\x01\x00", 8);
    const auto length = static_cast<unsigned short>(header.size());
    out.put(static_cast<char>(length & 0xff));
    out.put(static_cast<char>(length >> 8));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void set(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    REQUIRE(p != nullptr);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}
} // namespace

TEST_CASE("Colour: render the dataset's test split through the plugin (hidden)", "[.][colour]")
{
    const auto root = juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_DATA", "");
    const auto outPath = juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_OUT", "");
    const double seconds =
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_SECONDS", "20").getDoubleValue();
    const auto split = juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_SPLIT", "test");
    const int rowLimit =
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_ROWS", "0").getIntValue();
    const auto oversampling = static_cast<float>(
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_OVERSAMPLING", "2")
            .getIntValue());
    const auto thresholdOverride =
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_COLOUR_THRESHOLD", "");
    REQUIRE(root.isNotEmpty());
    REQUIRE(outPath.isNotEmpty());
    REQUIRE((split == "test" || split == "train"));

    std::ifstream xFile((root + "/" + split + "/x.npy").toStdString(), std::ios::binary);
    std::ifstream zFile((root + "/" + split + "/z.npy").toStdString(), std::ios::binary);
    REQUIRE(xFile.good());
    REQUIRE(zFile.good());
    const auto x = readHeader(xFile);
    const auto z = readHeader(zFile);
    REQUIRE(x.shape.size() == 2);
    REQUIRE(!x.fortran);
    const std::size_t allRows = x.shape[0];
    const std::size_t rows = rowLimit > 0 ? std::min(allRows, static_cast<std::size_t>(rowLimit))
                                          : allRows;
    const std::size_t length = x.shape[1];
    std::vector<float> zData(allRows * 4);
    zFile.seekg(z.dataOffset);
    zFile.read(reinterpret_cast<char*>(zData.data()),
               static_cast<std::streamsize>(zData.size() * sizeof(float)));
    const auto zAt = [&](std::size_t r, std::size_t c)
    { return static_cast<double>(z.fortran ? zData[c * allRows + r] : zData[r * 4 + c]); };

    constexpr double fs = 48000.0;
    constexpr int blockSize = 512;
    const auto count = static_cast<std::size_t>(std::min(seconds * fs, static_cast<double>(length)));
    // Dataset units -> plugin units: the same dBu, different 0 dBFS.
    const double toPlugin = std::pow(10.0, (dsp::StaticFit::datasetDbuAtZeroDbfs -
                                            dsp::Calibration::dbuAtZeroDbfs) / 20.0);
    std::vector<float> out(rows * count, 0.0f);
    std::vector<float> input(length);
    using HW = dsp::HardwareRanges;

    for (std::size_t r = 0; r < rows; ++r)
    {
        xFile.seekg(x.dataOffset + static_cast<std::streamoff>(r * length * sizeof(float)));
        xFile.read(reinterpret_cast<char*>(input.data()),
                   static_cast<std::streamsize>(length * sizeof(float)));

        const double threshold = thresholdOverride.isNotEmpty()
                                     ? thresholdOverride.getDoubleValue()
                                     : -40.0 * zAt(r, 0);
        const double ratio = 2.0 + 8.0 * zAt(r, 1);
        const int attackIndex = static_cast<int>(std::lround(zAt(r, 2) * 2.0));
        const int releaseIndex = static_cast<int>(std::lround(zAt(r, 3) * 2.0));

        FittedProcessor processor;
        set(processor, params::threshold, static_cast<float>(threshold));
        set(processor, params::ratio, static_cast<float>(ratio));
        set(processor, params::attack,
            static_cast<float>(dsp::logKnobValue(HW::attackMinMs, HW::attackMaxMs,
                                                 0.5 * attackIndex)));
        set(processor, params::release,
            static_cast<float>(dsp::logKnobValue(HW::releaseMinSeconds, HW::releaseMaxSeconds,
                                                 0.5 * releaseIndex)));
        set(processor, params::timing, static_cast<float>(params::Timing::Manual));
        set(processor, params::oversampling, oversampling);
        processor.prepareToPlay(fs, blockSize);
        const auto latency = static_cast<std::size_t>(processor.getLatencySamples());

        juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
        juce::MidiBuffer midi;

        for (std::size_t start = 0; start < count + latency; start += blockSize)
        {
            buffer.clear();

            for (int i = 0; i < blockSize; ++i)
            {
                const std::size_t n = start + static_cast<std::size_t>(i);
                const auto v = n < length ? static_cast<float>(input[n] * toPlugin) : 0.0f;
                buffer.setSample(0, i, v);
                buffer.setSample(1, i, v);
            }

            processor.processBlock(buffer, midi);

            for (int i = 0; i < blockSize; ++i)
            {
                const std::size_t n = start + static_cast<std::size_t>(i);

                if (n >= latency && n - latency < count)
                    out[r * count + n - latency] =
                        static_cast<float>(buffer.getSample(0, i) / toPlugin);
            }
        }

        std::printf("row %3zu: thr %5.1f dBu, ratio %4.1f, attack %d, release %d, GR %5.1f dB\n",
                    r, threshold, ratio, attackIndex * 2, releaseIndex * 2,
                    static_cast<double>(processor.getGainReductionDb()));
    }

    writeNpy(outPath.toStdString(), rows, count, out);
}
