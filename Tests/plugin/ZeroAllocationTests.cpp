// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// Real-time rule (CLAUDE.md §3, from DynSat): processBlock never allocates. Global operator new is
// replaced for this test executable; it counts only while armed, around processBlock.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "PluginProcessor.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>

namespace
{
std::atomic<bool> armed{false};
std::atomic<long> allocations{0};

void* countedAllocate(std::size_t size)
{
    if (armed.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);

    if (void* p = std::malloc(size == 0 ? 1 : size))
        return p;

    throw std::bad_alloc();
}
} // namespace

void* operator new(std::size_t size)
{
    return countedAllocate(size);
}

void* operator new[](std::size_t size)
{
    return countedAllocate(size);
}

void operator delete(void* p) noexcept
{
    std::free(p);
}

void operator delete[](void* p) noexcept
{
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept
{
    std::free(p);
}

TEST_CASE("processBlock allocates nothing, while parameters move", "[realtime]")
{
    const int blockSize = GENERATE(1, 7, 64, 511, 512, 513, 4096);

    LustreOptoAudioProcessor processor;
    processor.prepareToPlay(48000.0, blockSize);

    juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
    juce::MidiBuffer midi;
    int switches = 0; // no play head: stopped, so Oversampling commits on the audio thread

    for (int block = 0; block < 32; ++block)
    {
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            for (int i = 0; i < blockSize; ++i)
                buffer.setSample(ch, i, 0.25f * std::sin(0.01f * static_cast<float>(i + block)));

        // The analysis drawer's views in turn: Harmonics switches the clean twins on and off.
        processor.drawerView.store(block % 3);

        // Move every parameter between blocks, as automation would. setValue() alone would not
        // reach the raw values the processor reads: the wrappers also notify the listeners.
        for (auto* p : processor.getParameters())
            p->setValueNotifyingHost(
                static_cast<float>((block * 7 + p->getParameterIndex()) % 11) / 10.0f);

        if (block % 5 == 0)
            processor.redrawUnits(); // message thread; the next blocks fade over to them

        const int active = processor.getActivePipeline();
        allocations = 0;
        armed = true;
        if (block == 16)
            processor.reset();
        if (block % 3 == 1)
            processor.processBlockBypassed(buffer, midi);
        else
            processor.processBlock(buffer, midi);
        armed = false;
        REQUIRE(allocations.load() == 0);
        switches += processor.getActivePipeline() != active ? 1 : 0;
    }

    CHECK(switches > 4);
}
