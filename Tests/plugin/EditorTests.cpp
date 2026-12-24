// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

// The editor (Source/PluginEditor.h, Phase 7): every parameter has a control on the panel, the
// controls drive their parameters, and the VU meter reads to the spec: 0 VU = +4 dBu, which is
// -18 dBFS with 0 dBFS = +22 dBu (plan §2.1); in GR mode the needle rests on 0 VU and falls by
// the gain reduction in dB on the VU scale.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "Parameters.h"
#include "PluginEditor.h"
#include "PluginProcessor.h"
#include "FittedProcessor.h"
#include "TestPlayHead.h"

#include <array>
#include <cmath>
#include <numbers>

using Catch::Matchers::WithinAbs;
namespace params = lustreopto::params;

namespace
{
constexpr double fs = 48000.0;
constexpr int blockSize = 512;

void set(LustreOptoAudioProcessor& processor, const char* id, float value)
{
    auto* p = processor.getValueTreeState().getParameter(id);
    REQUIRE(p != nullptr);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

/** A left click at `at` in `c`, delivered to it and to the listeners on its parents. */
void click(juce::Component& c, juce::Point<float> at)
{
    const auto source = juce::Desktop::getInstance().getMainMouseSource();
    const juce::MouseEvent e(source, at, juce::ModifierKeys(), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, &c, &c,
                             juce::Time::getCurrentTime(), at, juce::Time::getCurrentTime(), 1, false);
    c.mouseDown(e);

    if (auto* editor = c.findParentComponentOfClass<LustreOptoAudioProcessorEditor>())
        editor->getSettingsMenu().mouseDown(e);
}

void click(juce::Component& c)
{
    click(c, c.getLocalBounds().toFloat().getCentre());
}

/** `seconds` of a stereo 1 kHz sine at `rmsDbfs` through the processor, with the editor's needle
    advanced block by block. */
void play(LustreOptoAudioProcessor& processor, LustreOptoAudioProcessorEditor& editor,
          double rmsDbfs, double seconds)
{
    juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
    juce::MidiBuffer midi;
    const double amplitude = std::sqrt(2.0) * std::pow(10.0, rmsDbfs / 20.0);
    static long n = 0;

    for (long done = 0; done < std::lround(seconds * fs); done += blockSize)
    {
        buffer.clear();

        for (int i = 0; i < blockSize; ++i, ++n)
        {
            const auto x = static_cast<float>(
                amplitude * std::sin(2.0 * std::numbers::pi * 1000.0 * static_cast<double>(n) / fs));
            buffer.setSample(0, i, x);
            buffer.setSample(1, i, x);
        }

        processor.processBlock(buffer, midi);
        editor.advanceMeter(blockSize / fs);
    }
}

juce::Component* child(juce::Component& editor, const juce::String& id)
{
    for (auto* c : editor.getChildren())
        if (c->getComponentID() == id)
            return c;

    return nullptr;
}

/** On the panel or in the settings menu. */
juce::Component* control(LustreOptoAudioProcessorEditor& editor, const juce::String& id)
{
    auto* onPanel = child(editor, id);
    return onPanel != nullptr ? onPanel : child(editor.getSettingsMenu(), id);
}
} // namespace

TEST_CASE("Every parameter has a control: on the panel, or in the settings menu", "[editor]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditorAndMakeActive());
    REQUIRE(editor != nullptr);
    CHECK(editor->getWidth() == LustreOptoAudioProcessorEditor::editorWidth);
    CHECK(editor->getHeight() == LustreOptoAudioProcessorEditor::editorHeight);
    auto& ours = dynamic_cast<LustreOptoAudioProcessorEditor&>(*editor);

    for (const auto* id : params::allIds)
    {
        INFO(id);
        auto* c = control(ours, id);
        REQUIRE(c != nullptr);
        // Inside the rack ears.
        const auto centre = editor->getLocalArea(c, c->getLocalBounds()).getCentre();
        CHECK(centre.x > 40);
        CHECK(centre.x < 1060);
        // The panel keeps what is played with; the menu has what is set once.
        const bool inMenu = c->getParentComponent() == &ours.getSettingsMenu();
        CHECK(inMenu == (juce::String(id) == params::oversampling || juce::String(id) == params::tolerance));
    }

    CHECK(child(*editor, "vu") != nullptr);
}

TEST_CASE("Selectors and toggles drive their parameters", "[editor]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditorAndMakeActive());
    auto& state = processor.getValueTreeState();
    const auto index = [&](const char* id)
    { return juce::roundToInt(state.getRawParameterValue(id)->load()); };

    // Timing: Manual by default; a click on the knob steps to Fix./Man., then Fix./2A, then
    // wraps to Fixed.
    auto* timing = child(*editor, params::timing);
    REQUIRE(timing != nullptr);
    REQUIRE(index(params::timing) == static_cast<int>(params::Timing::Manual));
    const auto centre = timing->getLocalBounds().toFloat().getCentre();
    click(*timing, centre);
    CHECK(index(params::timing) == static_cast<int>(params::Timing::FixedManual));
    click(*timing, centre);
    CHECK(index(params::timing) == static_cast<int>(params::Timing::FixedOpto));
    click(*timing, centre);
    CHECK(index(params::timing) == static_cast<int>(params::Timing::Fixed));

    // A click by a legend selects that position: SC low cut, the legend at -20 degrees is 60 Hz.
    auto* hpf = child(*editor, params::scHpf);
    REQUIRE(hpf != nullptr);
    const auto hpfCentre = hpf->getLocalBounds().toFloat().getCentre();
    const auto at60 = hpfCentre.getPointOnCircumference(0.45f * static_cast<float>(hpf->getWidth()),
                                                        juce::degreesToRadians(-20.0f));
    click(*hpf, at60);
    CHECK(index(params::scHpf) == static_cast<int>(params::SidechainHpf::Hz60));

    // The source toggle flips Internal <-> External.
    {
        auto* toggle = child(*editor, params::scSource);
        REQUIRE(toggle != nullptr);
        const int before = index(params::scSource);
        click(*toggle, toggle->getLocalBounds().toFloat().getCentre());
        CHECK(index(params::scSource) == 1 - before);
    }

    // Stereo: four positions LINK / DUAL / M/S / MONO; the legend at +60 degrees is MONO.
    auto* stereo = child(*editor, params::stereoMode);
    REQUIRE(stereo != nullptr);
    const auto stereoCentre = stereo->getLocalBounds().toFloat().getCentre();
    click(*stereo, stereoCentre.getPointOnCircumference(
                       0.45f * static_cast<float>(stereo->getWidth()), juce::degreesToRadians(60.0f)));
    CHECK(index(params::stereoMode) == static_cast<int>(params::StereoMode::Mono));
    click(*stereo, stereoCentre);
    CHECK(index(params::stereoMode) == static_cast<int>(params::StereoMode::Linked));
    const auto stereoTip = dynamic_cast<lustreopto::ui::RotarySwitch&>(*stereo).getTooltip();
    CHECK(stereoTip.contains("M/S"));
    CHECK(stereoTip.contains("MONO"));

    // Timing explains its positions on hover.
    const auto tip = dynamic_cast<lustreopto::ui::RotarySwitch&>(*timing).getTooltip();
    CHECK(tip.contains("FIXED"));
    CHECK(tip.contains("MANUAL"));
    CHECK(tip.contains("FIX/MAN"));
    CHECK(tip.contains("FIX/2A"));

    // And the controls follow the parameters (host automation).
    set(processor, params::timing, static_cast<float>(params::Timing::Manual));
    CHECK(dynamic_cast<lustreopto::ui::RotarySwitch&>(*timing).getIndex() ==
          static_cast<int>(params::Timing::Manual));
}

TEST_CASE("The settings menu opens from the top strip, sets its parameters and closes on a click elsewhere",
          "[editor]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
    auto& editor = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base);
    auto& menu = editor.getSettingsMenu();
    auto* button = child(editor, "settings");
    REQUIRE(button != nullptr);
    CHECK_FALSE(menu.isVisible());
    click(*button);
    CHECK(menu.isVisible());
    CHECK(editor.getLocalBounds().contains(menu.getBounds()));
    CHECK_FALSE(menu.getBounds().intersects(button->getBounds()));

    // Four equal segments: Off, 2x, 4x, 8x. Using the menu leaves it open.
    auto* oversampling = child(menu, params::oversampling);
    REQUIRE(oversampling != nullptr);
    const auto value = [&](const char* id)
    { return processor.getValueTreeState().getRawParameterValue(id)->load(); };
    for (const int choice : {3, 0, 2, 1})
    {
        click(*oversampling, {(static_cast<float>(choice) + 0.5f) * 0.25f *
                                  static_cast<float>(oversampling->getWidth()),
                              5.0f});
        CHECK(juce::roundToInt(value(params::oversampling)) == choice);
    }
    CHECK(menu.isVisible());

    auto* tolerance = dynamic_cast<juce::Slider*>(child(menu, params::tolerance));
    REQUIRE(tolerance != nullptr);
    tolerance->setValue(40.0, juce::sendNotificationSync);
    CHECK_THAT(value(params::tolerance), WithinAbs(40.0, 1.0e-3));
    CHECK(tolerance->getTextFromValue(40.0).contains("%"));

    // A click on a panel control closes it, and so does the button.
    click(*child(editor, params::threshold));
    CHECK_FALSE(menu.isVisible());
    click(*button);
    click(*button);
    CHECK_FALSE(menu.isVisible());
}

TEST_CASE("FIXED timing locks Attack and Release; MANUAL and FIX./MAN. free them", "[editor]")
{
    // In FIXED the compressor uses its own times, so those two knobs do nothing; in FIX./MAN.
    // they set the manual branch, so they stay live.
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditorAndMakeActive());
    auto* attack = child(*editor, params::attack);
    auto* release = child(*editor, params::release);
    REQUIRE(attack != nullptr);
    REQUIRE(release != nullptr);

    const auto check = [&](params::Timing timing, bool locked)
    {
        set(processor, params::timing, static_cast<float>(timing));
        // Set on the message thread, so the attachment updates the switch at once.
        INFO("timing " << static_cast<int>(timing));
        CHECK(attack->isEnabled() == !locked);
        CHECK(release->isEnabled() == !locked);
    };

    check(params::Timing::Manual, false);
    check(params::Timing::Fixed, true);
    check(params::Timing::FixedManual, false);
    check(params::Timing::FixedOpto, true);
    check(params::Timing::Fixed, true);

    // The knobs keep their values while locked.
    auto& state = processor.getValueTreeState();
    CHECK(state.getRawParameterValue(params::attack)->load() > 0.0f);
    check(params::Timing::Manual, false);
}

TEST_CASE("VU meter: 0 VU at -18 dBFS in and out; GR mode rests on 0 VU and falls with the GR",
          "[editor][vu]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    processor.prepareToPlay(fs, blockSize);
    set(processor, params::threshold, 20.0f); // no compression
    std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
    auto& editor = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base);

    // GR mode (the default), no reduction: 0 VU.
    play(processor, editor, -18.0, 1.5);
    CHECK_THAT(editor.getVuMeter().getDeflection(), WithinAbs(1.0, 0.005));

    // Input and output at -18 dBFS RMS: 0 VU (a VU reads a sine's RMS).
    set(processor, params::meter, static_cast<float>(params::Meter::Input));
    play(processor, editor, -18.0, 1.5);
    CHECK_THAT(editor.getVuMeter().getDeflection(), WithinAbs(1.0, 0.02));
    set(processor, params::meter, static_cast<float>(params::Meter::Output));
    play(processor, editor, -18.0, 1.5);
    CHECK_THAT(editor.getVuMeter().getDeflection(), WithinAbs(1.0, 0.03));

    // -28 dBFS: -10 VU, about 0.316 of the 0 VU deflection.
    set(processor, params::meter, static_cast<float>(params::Meter::Input));
    play(processor, editor, -28.0, 1.5);
    CHECK_THAT(editor.getVuMeter().getDeflection(), WithinAbs(std::pow(10.0, -0.5), 0.01));

    // GR mode with compression: the needle sits at -GR on the VU scale.
    set(processor, params::meter, static_cast<float>(params::Meter::GainReduction));
    set(processor, params::threshold, -20.0f);
    play(processor, editor, -6.0, 3.0);
    const double gr = processor.getGainReductionDb();
    INFO("GR " << gr << " dB");
    REQUIRE(gr > 6.0);
    CHECK_THAT(editor.getVuMeter().getDeflection(), WithinAbs(std::pow(10.0, -gr / 20.0), 0.01));
}

TEST_CASE("Snapshot: the editor at 2x to a PNG (hidden; run by name)", "[.][snapshot]")
{
    // LUSTREOPTO_SNAPSHOT=<path> chooses the file (default: editor.png in the working directory);
    // LUSTREOPTO_SNAPSHOT_TIMING=0...3 the Timing position (default Manual).
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    processor.prepareToPlay(fs, blockSize);
    set(processor, params::threshold, -12.0f);
    set(processor, params::timing,
        juce::SystemStats::getEnvironmentVariable("LUSTREOPTO_SNAPSHOT_TIMING", "1").getFloatValue());
    std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
    auto& editor = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base);
    play(processor, editor, -10.0, 2.0);

    juce::Image image(juce::Image::RGB, editor.getWidth() * 2, editor.getHeight() * 2, true);
    {
        juce::Graphics g(image);
        g.addTransform(juce::AffineTransform::scale(2.0f));
        editor.paintEntireComponent(g, true);
    }

    const auto path = juce::SystemStats::getEnvironmentVariable(
        "LUSTREOPTO_SNAPSHOT",
        juce::File::getCurrentWorkingDirectory().getChildFile("editor.png").getFullPathName());
    const auto write = [](const juce::Image& picture, const juce::File& file)
    {
        file.deleteFile();
        juce::FileOutputStream stream(file);
        REQUIRE(stream.openedOk());
        REQUIRE(juce::PNGImageFormat().writeImageToStream(picture, stream));
    };
    const juce::File file(path);
    write(image, file);

    // The settings menu, in a new editor opened while an Oversampling change waits for the
    // transport to stop, at the default Tolerance.
    lustreopto::test::TestPlayHead playHead;
    playHead.playing = true;
    processor.setPlayHead(&playHead);
    set(processor, params::oversampling, 3.0f);
    set(processor, params::tolerance, 100.0f);
    play(processor, editor, -10.0, 0.1);
    REQUIRE(processor.isOversamplingPending());
    {
        LustreOptoAudioProcessorEditor pending(processor);
        pending.getSettingsMenu().setOpen(true);
        juce::Graphics g(image);
        g.addTransform(juce::AffineTransform::scale(2.0f));
        pending.paintEntireComponent(g, true);
    }
    processor.setPlayHead(nullptr);
    write(image, file.getSiblingFile(file.getFileNameWithoutExtension() + "_settings.png"));

    // The Timing switch's hover popup, drawn by the editor's look and feel, next to it.
    auto* timing = dynamic_cast<lustreopto::ui::RotarySwitch*>(
        editor.findChildWithID(params::timing));
    REQUIRE(timing != nullptr);
    auto& lookAndFeel = editor.getLookAndFeel();
    const auto tip = timing->getTooltip();
    const auto area = lookAndFeel.getTooltipBounds(tip, {0, 0}, {0, 0, 2000, 2000});
    juce::Image popup(juce::Image::ARGB, area.getWidth() * 2, area.getHeight() * 2, true);
    {
        juce::Graphics g(popup);
        g.addTransform(juce::AffineTransform::scale(2.0f));
        lookAndFeel.drawTooltip(g, tip, area.getWidth(), area.getHeight());
    }
    write(popup, file.getSiblingFile(file.getFileNameWithoutExtension() + "_tooltip.png"));
}

TEST_CASE("Snapshot: the analysis drawer's two views to PNGs (hidden; run by name)",
          "[.][snapshot]")
{
    // LUSTREOPTO_SNAPSHOT=<path> chooses the base name (default: drawer.png in the working
    // directory); the views go to <base>_harmonics.png and <base>_gr.png. The programme: a 110 Hz
    // and 1.3 kHz pair whose level steps every 0.7 s over 12 s, in Dual Mono with the right
    // channel 8 dB quieter, so both GR lines and the input's level have shape.
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    processor.prepareToPlay(fs, blockSize);
    set(processor, params::threshold, -16.0f);
    set(processor, params::ratio, 6.0f);
    set(processor, params::stereoMode, static_cast<float>(params::StereoMode::DualMono));
    set(processor, params::gain, 12.0f);
    std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
    auto& editor = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base);
    editor.getDrawer().setPage(1);
    editor.getDrawer().setOpen(true, false);

    juce::AudioBuffer<float> buffer(processor.getTotalNumInputChannels(), blockSize);
    juce::MidiBuffer midi;
    constexpr std::array<double, 8> stepsDbfs{-30.0, -12.0, -20.0, -6.0, -24.0, -9.0, -40.0, -14.0};
    long n = 0;

    for (long done = 0; done < std::lround(12.0 * fs); done += blockSize)
    {
        buffer.clear();

        for (int i = 0; i < blockSize; ++i, ++n)
        {
            const double t = static_cast<double>(n) / fs;
            const auto step = static_cast<std::size_t>(t / 0.7) % stepsDbfs.size();
            const double a = std::pow(10.0, stepsDbfs[step] / 20.0);
            const double x = a * (0.8 * std::sin(2.0 * std::numbers::pi * 110.0 * t) +
                                  0.3 * std::sin(2.0 * std::numbers::pi * 1300.0 * t));
            buffer.setSample(0, i, static_cast<float>(x));
            buffer.setSample(1, i, static_cast<float>(x * 0.4));
        }

        processor.processBlock(buffer, midi);
    }

    const auto path = juce::SystemStats::getEnvironmentVariable(
        "LUSTREOPTO_SNAPSHOT",
        juce::File::getCurrentWorkingDirectory().getChildFile("drawer.png").getFullPathName());
    const juce::File file(path);
    const auto render = [&](const juce::String& suffix)
    {
        juce::Image image(juce::Image::RGB, editor.getWidth() * 2, editor.getHeight() * 2, true);
        {
            juce::Graphics g(image);
            g.addTransform(juce::AffineTransform::scale(2.0f));
            editor.paintEntireComponent(g, true);
        }
        const auto out = file.getSiblingFile(file.getFileNameWithoutExtension() + suffix + ".png");
        out.deleteFile();
        juce::FileOutputStream stream(out);
        REQUIRE(stream.openedOk());
        REQUIRE(juce::PNGImageFormat().writeImageToStream(image, stream));
    };

    editor.getDrawer().getHarmonics().updateNow();
    render("_harmonics");
    editor.getDrawer().setPage(2);
    editor.getDrawer().getGainReduction().updateNow();
    render("_gr");
    editor.getDrawer().setOpen(false, false);
    render("_closed");
}

TEST_CASE("Analysis drawer: the tab opens and closes it, the title line picks the view")
{
    juce::ScopedJuceInitialiser_GUI gui;
    FittedProcessor processor;
    processor.prepareToPlay(fs, blockSize);
    using View = LustreOptoAudioProcessor::DrawerView;

    {
        std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
        auto& editor = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base);
        auto& drawer = editor.getDrawer();
        editor.setVisible(true); // getComponentAt() only finds visible components

        // Closed: only the tab shows, on the bottom edge, and it takes its own clicks only.
        REQUIRE_FALSE(drawer.isOpen());
        CHECK(drawer.getBottom() == editor.getHeight() + lustreopto::ui::AnalysisDrawer::bodyHeight);
        const auto tab = drawer.tabArea() + drawer.getPosition();
        CHECK(tab.getBottom() == editor.getHeight());
        CHECK(editor.getComponentAt(tab.getCentre()) == &drawer);
        CHECK(editor.getComponentAt(juce::Point<int>(200, 300)) != &drawer);
        CHECK(processor.drawerView.load() == static_cast<int>(View::Closed));

        // Open: it covers the lower part of the panel, Harmonics first.
        drawer.setOpen(true, false);
        CHECK(drawer.getBottom() == editor.getHeight());
        CHECK(editor.getComponentAt(juce::Point<int>(200, 300)) == &drawer);
        CHECK(processor.drawerView.load() == static_cast<int>(View::Harmonics));
        CHECK(drawer.getHarmonics().isVisible());

        drawer.setPage(2);
        CHECK(processor.drawerView.load() == static_cast<int>(View::GainReduction));
        CHECK(drawer.getGainReduction().isVisible());
        CHECK_FALSE(drawer.getHarmonics().isVisible());
        processor.editorBeingDeleted(base.get()); // as a host does before closing it
    }

    // A new editor opens as the last one was left.
    std::unique_ptr<juce::AudioProcessorEditor> base(processor.createEditorAndMakeActive());
    auto& drawer = dynamic_cast<LustreOptoAudioProcessorEditor&>(*base).getDrawer();
    CHECK(drawer.isOpen());
    CHECK(drawer.getPage() == 2);

    // Closed, the view is remembered but nothing is analysed.
    drawer.setOpen(false, false);
    CHECK(processor.drawerView.load() == static_cast<int>(View::Closed));
    CHECK(processor.drawerPage.load() == static_cast<int>(View::GainReduction));
}

TEST_CASE("Gain Reduction view: the scale grows at once and shrinks with room to spare")
{
    using lustreopto::ui::GainReductionView;
    CHECK_THAT(GainReductionView::rangeFor(5.0f, 12.0f), WithinAbs(12.0, 0.0));
    CHECK_THAT(GainReductionView::rangeFor(13.0f, 12.0f), WithinAbs(24.0, 0.0));
    CHECK_THAT(GainReductionView::rangeFor(30.0f, 12.0f), WithinAbs(48.0, 0.0));
    CHECK_THAT(GainReductionView::rangeFor(60.0f, 12.0f), WithinAbs(48.0, 0.0)); // the largest; the curve clips
    CHECK_THAT(GainReductionView::rangeFor(10.0f, 48.0f), WithinAbs(24.0, 0.0)); // fits in 12, not in half of 24
    CHECK_THAT(GainReductionView::rangeFor(5.0f, 48.0f), WithinAbs(12.0, 0.0));
    CHECK_THAT(GainReductionView::rangeFor(7.0f, 24.0f), WithinAbs(24.0, 0.0)); // 7 > a quarter of 24: stays
}
