// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

// A whole-sample delay for blocks, one channel. The past stays in one piece in front of the block,
// so delaying is two copies. No JUCE in Source/dsp/.

#include <algorithm>
#include <cstddef>
#include <vector>

namespace lustreopto::dsp
{
class BlockDelay
{
public:
    /** Allocates. */
    void prepare(int maxDelay, int maxBlock)
    {
        past = static_cast<std::size_t>(std::max(0, maxDelay));
        line.assign(past + static_cast<std::size_t>(maxBlock), 0.0f);
        delay = std::min(delay, past);
    }

    void reset() noexcept { std::fill(line.begin(), line.end(), 0.0f); }

    /** 0...maxDelay; keeps what is in the line. */
    void setDelay(int samples) noexcept
    {
        delay = std::min(static_cast<std::size_t>(std::max(0, samples)), past);
    }

    /** n (at most maxBlock) samples; in and out may be the same. */
    void process(const float* in, float* out, int n) noexcept
    {
        const auto count = static_cast<std::ptrdiff_t>(n);
        const auto fresh = line.begin() + static_cast<std::ptrdiff_t>(past);
        std::copy(in, in + count, fresh);
        const auto from = fresh - static_cast<std::ptrdiff_t>(delay);
        std::copy(from, from + count, out);
        std::copy(line.begin() + count, fresh + count, line.begin());
    }

private:
    std::vector<float> line; ///< the last `past` samples, then the block
    std::size_t past = 0, delay = 0;
};
} // namespace lustreopto::dsp
