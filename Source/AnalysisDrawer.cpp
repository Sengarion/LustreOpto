// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#include "AnalysisDrawer.h"

#include "Parameters.h"
#include "PluginProcessor.h"

#include <algorithm>
#include <cmath>

namespace lustreopto::ui
{
namespace
{
const juce::Colour background{0xff15181c};
const juce::Colour legend{0xfff0eee8};
const juce::Colour legendDim{0xffb4b3ae};
const juce::Colour amber{0xffffa21f};
const juce::Colour secondChannel{0xff8cc4f0};
const juce::Colour greyLine{0xffaeb2b9};
constexpr double lowHz = 20.0, highHz = 20000.0;


juce::Font legendFont(float size, bool bold = true)
{
    juce::Font f(juce::FontOptions(size, bold ? juce::Font::bold : juce::Font::plain));
    f.setExtraKerningFactor(0.12f);
    return f;
}

/** Legend keys from the right edge leftwards: a short bar in the colour, then the text. */
struct LegendWriter
{
    juce::Graphics& g;
    float x;

    void key(const juce::String& text, juce::Colour colour, bool filled = false)
    {
        const float width = juce::GlyphArrangement::getStringWidth(g.getCurrentFont(), text) + 4.0f;
        x -= width;
        g.setColour(legendDim);
        g.drawText(text, juce::Rectangle<float>(x, 6.0f, width, 16.0f),
                   juce::Justification::centredRight, false);
        x -= 20.0f;
        g.setColour(colour);

        if (filled)
            g.fillRect(x, 9.5f, 14.0f, 8.0f);
        else
            g.fillRect(x, 13.0f, 14.0f, 2.0f);

        x -= 16.0f;
    }
};

juce::String hzLabel(double hz)
{
    return hz >= 1000.0 ? juce::String(juce::roundToInt(hz / 1000.0)) + "k"
                        : juce::String(juce::roundToInt(hz));
}
} // namespace

//==============================================================================
HarmonicsView::HarmonicsView(LustreOptoAudioProcessor& owner) : processor(owner)
{
    setOpaque(true);
    setInterceptsMouseClicks(false, false);
    cleanDb.fill(minDb);
    addedDb.fill(minDb);
}

double HarmonicsView::pointHz(int index) noexcept
{
    return lowHz * std::pow(highHz / lowHz, static_cast<double>(index) / (numPoints - 1));
}

void HarmonicsView::prepareFft(double sampleRate)
{
    rate = sampleRate;
    // About 170 ms at any rate: 8192 points up to 48 kHz, 16384 up to 96 kHz, 32768 above.
    int order = 13;

    while (order < 15 && sampleRate / static_cast<double>(1 << order) > 6.0)
        ++order;

    size = 1 << order;
    fft = std::make_unique<juce::dsp::FFT>(order);
    window.resize(static_cast<std::size_t>(size));

    for (int i = 0; i < size; ++i) // periodic Hann
        window[static_cast<std::size_t>(i)] =
            0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * static_cast<float>(i) /
                                   static_cast<float>(size));

    const auto n = static_cast<std::size_t>(size);
    clean.assign(n, 0.0f);
    added.assign(n, 0.0f);
    fftData.assign(2 * n, 0.0f);

    for (auto* v : {&cleanPower, &addedPower})
        v->assign(n / 2 + 1, 0.0f);

    for (auto* v : {&cleanSum, &addedSum})
        v->assign(n / 2 + 2, 0.0f);
}

void HarmonicsView::setRunning(bool running)
{
    if (running)
    {
        cleanDb.fill(minDb);
        addedDb.fill(minDb);
        startTimerHz(30);
    }
    else
    {
        stopTimer();
    }

    repaint();
}

void HarmonicsView::updateNow()
{
    analyse(false);
    repaint();
}

void HarmonicsView::timerCallback()
{
    analyse(true);
    repaint(plotArea().toNearestInt().expanded(2));
}

void HarmonicsView::analyse(bool smooth)
{
    const double sampleRate = processor.getPreparedSampleRate();

    if (sampleRate <= 0.0)
        return;

    if (fft == nullptr || std::abs(sampleRate - rate) > 1.0e-6)
        prepareFft(sampleRate);

    if (processor.getScope().readLatest(clean.data(), added.data(), size) != size)
        return;

    const double binHz = rate / static_cast<double>(size);
    // A full-scale sine peaks at N/4 with a Hann window.
    const float norm = 1.0f / (static_cast<float>(size) * 0.25f);

    const auto spectrum =
        [&](const std::vector<float>& x, std::vector<float>& power, std::vector<double>& sum)
    {
        for (std::size_t i = 0; i < static_cast<std::size_t>(size); ++i)
            fftData[i] = x[i] * window[i];

        std::fill(fftData.begin() + size, fftData.end(), 0.0f);
        fft->performFrequencyOnlyForwardTransform(fftData.data(), true);

        for (std::size_t k = 0; k <= static_cast<std::size_t>(size / 2); ++k)
        {
            const float m = fftData[k] * norm;
            power[k] = m * m;
            sum[k + 1] = sum[k] + static_cast<double>(power[k]);
        }
    };

    spectrum(clean, cleanPower, cleanSum);
    spectrum(added, addedPower, addedSum);

    const int last = size / 2;

    // Each bin is a unit-wide rectangle centred on it; integral(x) = power from bin -0.5 to x.
    const auto integral = [last](const std::vector<float>& power, const std::vector<double>& sum,
                                 double x)
    {
        x = std::clamp(x, -0.5, static_cast<double>(last) + 0.5);
        const int k = std::clamp(static_cast<int>(std::floor(x + 0.5)), 0, last);
        return sum[static_cast<std::size_t>(k)] +
               (x + 0.5 - k) * static_cast<double>(power[static_cast<std::size_t>(k)]);
    };
    const auto interpolate = [last](const std::vector<float>& power, double bin)
    {
        const int k = std::clamp(static_cast<int>(std::floor(bin)), 0, last - 1);
        const double t = std::clamp(bin - k, 0.0, 1.0);
        return static_cast<double>(power[static_cast<std::size_t>(k)]) * (1.0 - t) +
               static_cast<double>(power[static_cast<std::size_t>(k) + 1]) * t;
    };
    const double half = std::pow(2.0, 1.0 / 24.0); // 1/12-octave bands
    const auto band = [&](const std::vector<float>& power, const std::vector<double>& sum,
                          double hz)
    {
        const double centre = hz / binHz, lo = centre / half, hi = centre * half, width = hi - lo;

        if (width < 1.0)
            return interpolate(power, centre);

        // 1.5 bins: the Hann window's noise bandwidth.
        return (integral(power, sum, hi) - integral(power, sum, lo)) / std::min(width, 1.5);
    };

    // Quick rise, about 0.2 s fall at 30 frames a second.
    const auto glide = [](float& v, float target)
    { v += (target > v ? 0.6f : 0.15f) * (target - v); };

    for (std::size_t i = 0; i < static_cast<std::size_t>(numPoints); ++i)
    {
        const double hz = pointHz(static_cast<int>(i));
        const bool above = hz > 0.5 * rate * 0.999;
        const auto toDb = [&](double power)
        {
            return above ? minDb
                         : std::max(minDb - 20.0f,
                                    static_cast<float>(10.0 * std::log10(power + 1.0e-14)));
        };
        const float o = toDb(band(cleanPower, cleanSum, hz));
        const float a = toDb(band(addedPower, addedSum, hz));

        if (smooth)
        {
            glide(cleanDb[i], o);
            glide(addedDb[i], a);
        }
        else
        {
            cleanDb[i] = o;
            addedDb[i] = a;
        }
    }
}

juce::Rectangle<float> HarmonicsView::plotArea() const
{
    return getLocalBounds().toFloat().withTrimmedLeft(40.0f).withTrimmedRight(16.0f)
        .withTrimmedTop(30.0f).withTrimmedBottom(22.0f);
}

float HarmonicsView::xFor(double hz) const
{
    const auto r = plotArea();
    return r.getX() +
           r.getWidth() * static_cast<float>(std::log(hz / lowHz) / std::log(highHz / lowHz));
}

float HarmonicsView::yFor(float db) const
{
    const auto r = plotArea();
    return r.getY() + r.getHeight() * (maxDb - std::clamp(db, minDb, maxDb)) / (maxDb - minDb);
}

void HarmonicsView::paint(juce::Graphics& g)
{
    const float scale = g.getInternalContext().getPhysicalPixelScaleFactor();
    const int pw = juce::roundToInt(static_cast<float>(getWidth()) * scale);
    const int ph = juce::roundToInt(static_cast<float>(getHeight()) * scale);

    if (grid.isNull() || grid.getWidth() != pw || grid.getHeight() != ph)
    {
        grid = juce::Image(juce::Image::RGB, std::max(1, pw), std::max(1, ph), false);
        juce::Graphics gg(grid);
        gg.addTransform(juce::AffineTransform::scale(scale));
        gg.fillAll(background);
        const auto r = plotArea();

        // The title line is the drawer's (its view names).
        gg.setFont(legendFont(9.5f, false));
        LegendWriter keys{gg, r.getRight()};
        keys.key("added by the circuit", amber);
        keys.key("clean", greyLine);

        // Grid: every 20 dB; decades and their 2 and 5 steps.
        gg.setFont(legendFont(8.5f, false));

        for (int db = 0; db >= static_cast<int>(minDb); db -= 20)
        {
            const float y = yFor(static_cast<float>(db));
            gg.setColour(legend.withAlpha(db == 0 ? 0.16f : 0.09f));
            gg.fillRect(r.getX(), y - 0.5f, r.getWidth(), 1.0f);
            gg.setColour(legendDim.withAlpha(0.8f));
            gg.drawText(juce::String(db), juce::Rectangle<float>(0.0f, y - 7.0f, r.getX() - 8.0f, 14.0f),
                        juce::Justification::centredRight, false);
        }

        for (double decade = 10.0; decade <= 10000.0; decade *= 10.0)
            for (int m = 1; m <= 9; ++m)
            {
                const double hz = decade * m;

                if (hz < lowHz || hz > highHz)
                    continue;

                const bool labelled = m == 1 || m == 2 || m == 5;
                gg.setColour(legend.withAlpha(labelled ? 0.09f : 0.035f));
                gg.fillRect(xFor(hz) - 0.5f, r.getY(), 1.0f, r.getHeight());

                if (labelled)
                {
                    gg.setColour(legendDim.withAlpha(0.8f));
                    gg.drawText(hzLabel(hz),
                                juce::Rectangle<float>(xFor(hz) - 20.0f, r.getBottom() + 4.0f,
                                                       40.0f, 14.0f),
                                juce::Justification::centred, false);
                }
            }

        gg.setColour(legendDim.withAlpha(0.8f));
        gg.drawText("20k",
                    juce::Rectangle<float>(xFor(highHz) - 20.0f, r.getBottom() + 4.0f, 40.0f, 14.0f),
                    juce::Justification::centred, false);
    }

    g.drawImage(grid, getLocalBounds().toFloat());

    const auto r = plotArea();
    juce::Graphics::ScopedSaveState state(g);
    g.reduceClipRegion(r.toNearestInt().expanded(1, 0));

    const auto curve = [&](const std::array<float, numPoints>& db)
    {
        juce::Path p;

        for (int i = 0; i < numPoints; ++i)
        {
            const float x = xFor(pointHz(i)), y = yFor(db[static_cast<std::size_t>(i)]);

            if (i == 0)
                p.startNewSubPath(x, y);
            else
                p.lineTo(x, y);
        }

        return p;
    };

    const juce::Path addedPath = curve(addedDb), cleanPath = curve(cleanDb);
    juce::Path fill(addedPath);
    fill.lineTo(r.getRight(), r.getBottom() + 1.0f);
    fill.lineTo(r.getX(), r.getBottom() + 1.0f);
    fill.closeSubPath();
    g.setGradientFill(juce::ColourGradient(amber.withAlpha(0.20f), 0.0f, r.getY(),
                                           amber.withAlpha(0.02f), 0.0f, r.getBottom(), false));
    g.fillPath(fill);
    g.setColour(greyLine.withAlpha(0.85f));
    g.strokePath(cleanPath, juce::PathStrokeType(1.3f, juce::PathStrokeType::curved,
                                                  juce::PathStrokeType::rounded));
    g.setColour(amber);
    g.strokePath(addedPath, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved,
                                                 juce::PathStrokeType::rounded));
}

//==============================================================================
GainReductionView::GainReductionView(LustreOptoAudioProcessor& owner)
    : processor(owner), entries(static_cast<std::size_t>(dsp::GainReductionHistory::size))
{
    setOpaque(true);
    setInterceptsMouseClicks(false, false);
}

float GainReductionView::rangeFor(float maxGrDb, float currentRange) noexcept
{
    float range = std::clamp(currentRange, 12.0f, 48.0f);

    while (range < 48.0f && maxGrDb > 0.98f * range)
        range *= 2.0f;

    while (range > 12.0f && maxGrDb < 0.25f * range)
        range *= 0.5f;

    return range;
}

void GainReductionView::setRunning(bool running)
{
    if (running)
    {
        read();
        startTimerHz(30);
    }
    else
    {
        stopTimer();
    }

    repaint();
}

void GainReductionView::updateNow()
{
    read();
    repaint();
}

void GainReductionView::timerCallback()
{
    read();
    repaint(plotArea().toNearestInt().expanded(2).withTop(0));
}

void GainReductionView::read()
{
    const auto& history = processor.getGainReductionHistory();
    const int n = std::clamp(
        static_cast<int>(std::lround(windowSeconds / history.getSegmentSeconds())), 2,
        dsp::GainReductionHistory::size);
    entries.resize(static_cast<std::size_t>(n));
    history.readLatest(entries.data(), n);

    const int mode = juce::roundToInt(processor.getValueTreeState()
                                          .getRawParameterValue(params::stereoMode)
                                          ->load(std::memory_order_relaxed));
    const bool split = processor.getMainBusNumInputChannels() > 1 &&
                       (mode == static_cast<int>(params::StereoMode::DualMono) ||
                        mode == static_cast<int>(params::StereoMode::MidSide));
    channelsShown = split ? 2 : 1;

    if (mode != modeShown)
    {
        modeShown = mode;
        grid = {};
    }

    float largest = 0.0f;

    for (const auto& entry : entries)
        for (int ch = 0; ch < channelsShown; ++ch)
            largest = std::max(largest, entry.grDb[ch]);

    rangeDb = rangeFor(largest, rangeDb);
}

juce::Rectangle<float> GainReductionView::plotArea() const
{
    return getLocalBounds().toFloat().withTrimmedLeft(40.0f).withTrimmedRight(16.0f)
        .withTrimmedTop(30.0f).withTrimmedBottom(22.0f);
}

void GainReductionView::paint(juce::Graphics& g)
{
    const auto r = plotArea();
    const float scale = g.getInternalContext().getPhysicalPixelScaleFactor();
    const int pw = juce::roundToInt(static_cast<float>(getWidth()) * scale);
    const int ph = juce::roundToInt(static_cast<float>(getHeight()) * scale);
    const float step = rangeDb <= 12.0f ? 3.0f : (rangeDb <= 24.0f ? 6.0f : 12.0f);
    const bool split = channelsShown > 1;
    const bool midSide = modeShown == static_cast<int>(params::StereoMode::MidSide);

    if (grid.isNull() || grid.getWidth() != pw || grid.getHeight() != ph ||
        std::abs(rangeShown - rangeDb) > 1.0e-3f)
    {
        rangeShown = rangeDb;
        grid = juce::Image(juce::Image::RGB, std::max(1, pw), std::max(1, ph), false);
        juce::Graphics gg(grid);
        gg.addTransform(juce::AffineTransform::scale(scale));
        gg.fillAll(background);

        // The title line is the drawer's (its view names).
        gg.setFont(legendFont(9.5f, false));
        LegendWriter keys{gg, r.getRight()};

        if (split)
        {
            keys.key(midSide ? "side" : "right", secondChannel);
            keys.key(midSide ? "mid" : "left", amber);
        }
        else
        {
            keys.key("gain reduction", amber);
        }

        keys.key("input", greyLine.withAlpha(0.35f), true);

        // dB of GR, down from the top; seconds, now at the right.
        gg.setFont(legendFont(8.5f, false));

        for (float db = 0.0f; db <= rangeDb + 1.0e-3f; db += step)
        {
            const float y = r.getY() + r.getHeight() * db / rangeDb;
            gg.setColour(legend.withAlpha(db == 0.0f ? 0.16f : 0.09f));
            gg.fillRect(r.getX(), y - 0.5f, r.getWidth(), 1.0f);
            gg.setColour(legendDim.withAlpha(0.8f));
            gg.drawText(db == 0.0f ? juce::String("0") : "-" + juce::String(juce::roundToInt(db)),
                        juce::Rectangle<float>(0.0f, y - 7.0f, r.getX() - 8.0f, 14.0f),
                        juce::Justification::centredRight, false);
        }

        for (int s = 0; s <= static_cast<int>(windowSeconds); ++s)
        {
            const float x = r.getRight() - r.getWidth() * static_cast<float>(s / windowSeconds);
            gg.setColour(legend.withAlpha(s % 2 == 0 ? 0.09f : 0.04f));
            gg.fillRect(x - 0.5f, r.getY(), 1.0f, r.getHeight());

            if (s % 2 == 0)
            {
                gg.setColour(legendDim.withAlpha(0.8f));
                gg.drawText(s == 0 ? juce::String("now")
                                   : "-" + juce::String(s) + (s == 10 ? " s" : ""),
                            juce::Rectangle<float>(x - 22.0f, r.getBottom() + 4.0f, 44.0f, 14.0f),
                            juce::Justification::centred, false);
            }
        }
    }

    g.drawImage(grid, getLocalBounds().toFloat());

    // The readout: the latest GR and the largest in the window.
    if (!entries.empty())
    {
        float now = 0.0f, largest = 0.0f;

        for (int ch = 0; ch < channelsShown; ++ch)
            now = std::max(now, entries.back().grDb[ch]);

        for (const auto& entry : entries)
            for (int ch = 0; ch < channelsShown; ++ch)
                largest = std::max(largest, entry.grDb[ch]);

        g.setFont(legendFont(9.5f, false));
        g.setColour(legendDim);
        const auto text = "now " + juce::String(-now, 1) + " dB   max " +
                          juce::String(-largest, 1) + " dB";
        g.drawText(text.replace("-0.0", "0.0"),
                   juce::Rectangle<float>(r.getX() + 270.0f, 6.0f, 220.0f, 16.0f),
                   juce::Justification::centredLeft, false);
    }

    juce::Graphics::ScopedSaveState state(g);
    g.reduceClipRegion(r.toNearestInt().expanded(1, 0));

    const int count = static_cast<int>(entries.size());
    const int columns = std::max(2, juce::roundToInt(r.getWidth()));
    const auto columnX = [&](int c)
    { return r.getX() + r.getWidth() * static_cast<float>(c) / static_cast<float>(columns - 1); };

    // Each column takes the largest value of the segments that fall in it.
    const auto columnMax = [&](int c, auto&& value)
    {
        const int first = c * count / columns;
        const int last = std::max(first + 1, (c + 1) * count / columns);
        float v = 0.0f;

        for (int i = first; i < last && i < count; ++i)
            v = std::max(v, value(entries[static_cast<std::size_t>(i)]));

        return v;
    };

    // The input's peak level, up from the bottom (-60 dBFS ... 0 dBFS).
    {
        juce::Path level;
        level.startNewSubPath(r.getX(), r.getBottom() + 1.0f);

        for (int c = 0; c < columns; ++c)
        {
            const float peak = columnMax(c, [](const auto& e) { return e.inputPeak; });
            const float db = peak > 0.0f ? 20.0f * std::log10(peak) : inputFloorDb;
            const float t = std::clamp((db - inputFloorDb) / -inputFloorDb, 0.0f, 1.0f);
            level.lineTo(columnX(c), r.getBottom() - r.getHeight() * t);
        }

        level.lineTo(r.getRight(), r.getBottom() + 1.0f);
        level.closeSubPath();
        g.setColour(greyLine.withAlpha(0.16f));
        g.fillPath(level);
    }

    // Gain reduction, down from the top.
    for (int ch = channelsShown - 1; ch >= 0; --ch)
    {
        juce::Path line;

        for (int c = 0; c < columns; ++c)
        {
            const float gr = columnMax(c, [ch](const auto& e) { return e.grDb[ch]; });
            const float y = r.getY() + r.getHeight() * std::min(gr, rangeDb) / rangeDb;

            if (c == 0)
                line.startNewSubPath(columnX(c), y);
            else
                line.lineTo(columnX(c), y);
        }

        const auto colour = ch == 0 ? amber : secondChannel;

        if (ch == 0)
        {
            juce::Path fill(line);
            fill.lineTo(r.getRight(), r.getY() - 1.0f);
            fill.lineTo(r.getX(), r.getY() - 1.0f);
            fill.closeSubPath();
            g.setGradientFill(juce::ColourGradient(colour.withAlpha(0.14f), 0.0f, r.getY(),
                                                   colour.withAlpha(0.03f), 0.0f, r.getBottom(),
                                                   false));
            g.fillPath(fill);
        }

        g.setColour(colour);
        g.strokePath(line, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved,
                                                juce::PathStrokeType::rounded));
    }
}

//==============================================================================
AnalysisDrawer::AnalysisDrawer(LustreOptoAudioProcessor& owner)
    : processor(owner), harmonics(owner), gainReduction(owner)
{
    addChildComponent(harmonics);
    addChildComponent(gainReduction);
    setRepaintsOnMouseActivity(false);
    page = std::clamp(processor.drawerPage.load(), 1, 2);
    const bool open = processor.drawerView.load() != 0;
    amount = target = open ? 1.0f : 0.0f;
    updateViews();
}

juce::Rectangle<int> AnalysisDrawer::tabArea() const
{
    return {tabCentreX - baseX - tabWidth / 2, 0, tabWidth, tabHeight};
}

juce::Rectangle<int> AnalysisDrawer::pageArea(int index) const
{
    // Over the views' title line (view y 6...22): the views sit 6 in and 4 down in the body,
    // their plot 40 further in.
    const int x = 6 + 40 + (index == 0 ? 0 : 112);
    return {x, tabHeight + 4 + 3, index == 0 ? 96 : 128, 22};
}

void AnalysisDrawer::place(int x, int width, int editorHeight)
{
    baseX = x;
    baseWidth = width;
    editorH = editorHeight;
    applyPosition();
    const auto body = bodyArea().reduced(6, 4);
    harmonics.setBounds(body);
    gainReduction.setBounds(body);
}

void AnalysisDrawer::applyPosition()
{
    const int y = editorH - tabHeight - juce::roundToInt(amount * static_cast<float>(bodyHeight));
    setBounds(baseX, y, baseWidth, tabHeight + bodyHeight);
}

void AnalysisDrawer::updateViews()
{
    const bool open = target > 0.5f;
    processor.drawerPage.store(page);
    processor.drawerView.store(open ? page : 0);
    harmonics.setVisible(page == 1);
    gainReduction.setVisible(page == 2);
    harmonics.setRunning(open && page == 1);
    gainReduction.setRunning(open && page == 2);
    repaint();
}

void AnalysisDrawer::setPage(int newPage)
{
    page = std::clamp(newPage, 1, 2);
    updateViews();
}

void AnalysisDrawer::setOpen(bool open, bool animate)
{
    const float t = open ? 1.0f : 0.0f;

    if (std::abs(t - target) < 0.5f && (!animate || std::abs(amount - t) < 1.0e-6f))
        return;

    target = t;
    updateViews();

    if (animate)
    {
        from = amount;
        animationStart = juce::Time::getMillisecondCounterHiRes();
        startTimerHz(60);
    }
    else
    {
        stopTimer();
        amount = target;
        applyPosition();
    }
}

void AnalysisDrawer::timerCallback()
{
    const double t = std::clamp(
        (juce::Time::getMillisecondCounterHiRes() - animationStart) / 180.0, 0.0, 1.0);
    const float eased = 1.0f - static_cast<float>(std::pow(1.0 - t, 3.0)); // ease out
    amount = from + (target - from) * eased;
    applyPosition();

    if (t >= 1.0)
        stopTimer();
}

bool AnalysisDrawer::hitTest(int x, int y)
{
    return tabArea().contains(x, y) || (amount > 0.0f && bodyArea().contains(x, y));
}

void AnalysisDrawer::mouseUp(const juce::MouseEvent& e)
{
    if (e.mouseWasDraggedSinceMouseDown())
        return;

    if (tabArea().contains(e.getPosition()))
        setOpen(!isOpen(), true);
    else if (isOpen())
        for (int i = 0; i < 2; ++i)
            if (pageArea(i).contains(e.getPosition()))
                setPage(i + 1);
}

juce::String AnalysisDrawer::getTooltip()
{
    const auto mouse = getMouseXYRelative();

    if (tabArea().contains(mouse))
        return isOpen() ? juce::String() : "ANALYSIS - the harmonics the circuit adds, and the gain "
                                           "reduction of the last 10 seconds";

    if (isOpen() && pageArea(0).contains(mouse))
        return "HARMONICS - what the transformers and valves add (amber) next to the same signal "
               "through a clean, linear copy of the circuit (grey), both at the circuit's output, "
               "before Mix, Output and Level Match. Drive, Gain, the gain reduction and Heat "
               "change it; filtering and the gain riding itself are not in it";

    if (isOpen() && pageArea(1).contains(mouse))
        return "GAIN REDUCTION - the last 10 seconds of gain reduction, over the input's level; "
               "left and right (or mid and side) apart in DUAL and M/S";

    return {};
}

void AnalysisDrawer::paint(juce::Graphics& g)
{
    const auto outline = legend.withAlpha(0.45f);
    const auto body = bodyArea().toFloat();
    const auto tab = tabArea().toFloat();
    const bool overTab = isMouseOver(true) && tabArea().contains(getMouseXYRelative());

    // The drawer: rounded top corners, a light outline; it runs on below the editor's edge.
    juce::Path shape;
    shape.addRoundedRectangle(body.getX() + 0.5f, body.getY() + 0.5f, body.getWidth() - 1.0f,
                              body.getHeight() + 8.0f, 6.0f, 6.0f, true, true, false, false);
    g.setColour(background);
    g.fillPath(shape);
    g.setColour(outline);
    g.strokePath(shape, juce::PathStrokeType(1.0f));

    // The tab, joined to the drawer's top edge.
    const auto tabFill = overTab ? background.brighter(0.12f) : background;
    juce::Path t;
    t.addRoundedRectangle(tab.getX() + 0.5f, tab.getY() + 0.5f, tab.getWidth() - 1.0f,
                          tab.getHeight() + 1.0f, 5.0f, 5.0f, true, true, false, false);
    g.setColour(tabFill);
    g.fillPath(t);
    g.setColour(outline);
    g.strokePath(t, juce::PathStrokeType(1.0f));
    g.setColour(tabFill); // open the outline under the tab
    g.fillRect(tab.getX() + 1.0f, body.getY() - 0.5f, tab.getWidth() - 2.0f, 2.0f);

    // Chevron: up when closed, down when open.
    const float cx = tab.getCentreX(), cy = tab.getCentreY() + 1.0f, w = 9.0f, h = 3.5f;
    const float dir = isOpen() ? 1.0f : -1.0f;
    juce::Path c;
    c.startNewSubPath(cx - w, cy - dir * h);
    c.lineTo(cx, cy + dir * h);
    c.lineTo(cx + w, cy - dir * h);
    g.setColour(legend.withAlpha(overTab ? 1.0f : 0.8f));
    g.strokePath(c, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved,
                                         juce::PathStrokeType::rounded));
}

void AnalysisDrawer::paintOverChildren(juce::Graphics& g)
{
    // The title line: the two views' names, the shown one bright and underlined.
    const auto mouse = getMouseXYRelative();
    g.setFont(legendFont(11.0f));

    for (int i = 0; i < 2; ++i)
    {
        const auto area = pageArea(i).toFloat();
        const bool shown = page == i + 1;
        const bool hovered = isMouseOver(true) && pageArea(i).contains(mouse);
        g.setColour(legend.withAlpha(shown ? 1.0f : (hovered ? 0.75f : 0.45f)));
        g.drawText(i == 0 ? "HARMONICS" : "GAIN REDUCTION", area, juce::Justification::centredLeft,
                   false);

        if (shown)
        {
            const float width =
                juce::GlyphArrangement::getStringWidth(g.getCurrentFont(),
                                                       i == 0 ? "HARMONICS" : "GAIN REDUCTION");
            g.setColour(amber);
            g.fillRect(area.getX(), area.getBottom() - 2.0f, width - 1.5f, 1.5f);
        }
    }
}
} // namespace lustreopto::ui
