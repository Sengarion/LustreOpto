// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "AnalysisDrawer.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <functional>
#include <map>
#include <memory>
#include <vector>

class LustreOptoAudioProcessor;

namespace lustreopto::ui
{
/** The rendered UI images (Blender, tools/ui/render_assets.py), shared by every open editor in the
    process. Nothing is decoded up front: an image is decoded when first drawn, scaled once
    (area-averaged) to the exact physical pixel size it is shown at, and only that copy is kept.
    Painting is then a 1:1 copy. Adapted from LustreTX. Without built-in images has() is false and
    the editor draws plain shapes instead. */
class UiImages
{
public:
    UiImages();

    bool has(const juce::String& name) const { return sources.count(name) > 0; }

    /** Draws image `name` (file name without extension) stretched over `dest`, from a cached copy
        at the physical size. False if there is no such image. */
    bool draw(juce::Graphics& g, const juce::String& name, juce::Rectangle<float> dest,
              float opacity = 1.0f);

    /** As draw(), but nothing is cached (for images that are drawn into a cache of their own). */
    bool drawOnce(juce::Graphics& g, const juce::String& name, juce::Rectangle<float> dest);

    /** Bytes held by the scaled copies. */
    size_t cachedBytes() const;

private:
    juce::Image decodeScaled(const juce::String& name, int width, int height) const;

    struct Source
    {
        const char* data;
        int size;
    };

    std::map<juce::String, Source> sources;
    std::map<juce::String, juce::Image> scaled; ///< "<name>@<w>x<h>", physical pixels
};

/** Knob caps (static rendered images, so their lighting never turns) with a painted pointer. */
class PanelLookAndFeel final : public juce::LookAndFeel_V4
{
public:
    PanelLookAndFeel();

    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height, float position,
                          float startAngle, float endAngle, juce::Slider& slider) override;

    juce::Font getTextButtonFont(juce::TextButton&, int buttonHeight) override;

    /** Tooltips: left-aligned lines; on each line the part before " - " is bold. */
    juce::Rectangle<int> getTooltipBounds(const juce::String& text, juce::Point<int> screenPosition,
                                          juce::Rectangle<int> parentArea) override;
    void drawTooltip(juce::Graphics& g, const juce::String& text, int width, int height) override;

    juce::SharedResourcePointer<UiImages> images;
};

/** A slider that opens the host's menu for its parameter (its component ID) on a right-click. */
class ParameterSlider : public juce::Slider
{
public:
    void mouseDown(const juce::MouseEvent& e) override;
};

/** A knob: rotary slider whose cap radius (editor units) is the "capRadius" property. Only the
    cap and its skirt take mouse clicks. */
class Knob final : public ParameterSlider
{
public:
    Knob();
    bool hitTest(int x, int y) override;

    float capRadius = 30.0f;
};

/** A chicken-head selector for a choice parameter: one rendered image per position. A click on
    the knob steps to the next position (Shift: the previous one); a click on a position's legend
    selects it; the mouse wheel steps. An optional tooltip explains the positions. */
class RotarySwitch final : public juce::Component, public juce::SettableTooltipClient
{
public:
    RotarySwitch(juce::RangedAudioParameter& parameter, std::vector<int> anglesDegrees,
                 float skirtDiameter, juce::UndoManager* undoManager);

    int getIndex() const noexcept { return index; }

    /** Called (message thread) with the new position whenever it changes, by click or automation. */
    std::function<void(int)> onChange;

    float getSkirtDiameter() const noexcept { return skirt; }
    const std::vector<int>& getAngles() const noexcept { return angles; }

    void paint(juce::Graphics& g) override;
    bool hitTest(int x, int y) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

private:
    void select(int newIndex);

    juce::RangedAudioParameter& parameter;
    std::vector<int> angles;
    float skirt;
    int index = 0;
    float wheelAccumulator = 0.0f;
    juce::SharedResourcePointer<UiImages> images;
    juce::ParameterAttachment attachment;
};

/** A chrome bat toggle for a two-choice parameter; choice `upIndex` is the bat up. */
class ToggleSwitch final : public juce::Component, public juce::SettableTooltipClient
{
public:
    ToggleSwitch(juce::RangedAudioParameter& parameter, int upIndex, float washerDiameter,
                 juce::UndoManager* undoManager);

    bool isUp() const noexcept { return index == upChoice; }
    float getWasherDiameter() const noexcept { return washer; }

    void paint(juce::Graphics& g) override;
    bool hitTest(int x, int y) override;
    void mouseDown(const juce::MouseEvent& e) override;

private:
    juce::RangedAudioParameter& parameter;
    int upChoice;
    float washer;
    int index = 0;
    juce::SharedResourcePointer<UiImages> images;
    juce::ParameterAttachment attachment;
};

/** A choice parameter as a row of equal segments, the chosen one lit (in the settings menu). */
class ChoiceRow final : public juce::Component, public juce::SettableTooltipClient
{
public:
    ChoiceRow(juce::RangedAudioParameter& parameter, juce::StringArray names,
              juce::UndoManager* undoManager);

    int getIndex() const noexcept { return index; }

    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;

private:
    juce::RangedAudioParameter& parameter;
    juce::StringArray names;
    int index = 0;
    juce::ParameterAttachment attachment;
};

/** "SETTINGS" with a chevron, printed in the panel's top strip. */
class MenuButton final : public juce::Component
{
public:
    MenuButton();

    std::function<void()> onClick;
    void setOpen(bool shouldPointUp);

    void paint(juce::Graphics& g) override;
    void mouseDown(const juce::MouseEvent& e) override;

private:
    bool open = false;
};

/** The settings menu, under MenuButton: what is set once and left alone. Oversampling, Tolerance and
    the instance's two units. It stays open while its controls are used; a click anywhere else in the
    editor closes it (it listens to the editor's mouse events). */
class SettingsMenu final : public juce::Component
{
public:
    static constexpr int menuWidth = 300, rowHeight = 34, padding = 8;
    static constexpr int menuHeight = 3 * rowHeight + 2 * padding;

    SettingsMenu(juce::AudioProcessorValueTreeState& state, MenuButton& opener);

    void setOpen(bool shouldBeOpen);

    /** Called when the units' button is clicked. */
    std::function<void()> onRedraw;

    /** The units' line, e.g. "UNITS 7 . 19" (one number in mono). */
    void setUnitsText(const juce::String& newText);
    const juce::String& getUnitsText() const noexcept { return unitsText; }

    void paint(juce::Graphics& g) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent& e) override;

private:
    MenuButton& button;
    ChoiceRow oversampling;
    ParameterSlider tolerance;
    juce::SliderParameterAttachment toleranceAttachment;
    juce::TextButton redraw{"REDRAW"};
    juce::String unitsText;
};

/** The VU meter: rendered body (bezel and backlit face), the printed scale, the needle, then the
    cover glass. The needle position is the meter's linear deflection, 1 = 0 VU. */
class VuMeter final : public juce::Component
{
public:
    VuMeter();

    /** Deflection (1 = 0 VU); repaints when it moved visibly. */
    void setDeflection(double deflection);
    double getDeflection() const noexcept { return shown; }

    void paint(juce::Graphics& g) override;

    /** Needle angle (radians, clockwise from up) for a deflection. */
    static float angleFor(double deflection) noexcept;

private:
    void paintStatic(juce::Graphics& g) const;
    juce::Point<float> toLocal(juce::Point<float> imagePixels) const noexcept;

    double shown = 0.0;
    juce::Image staticLayer; ///< body and printed scale, at the physical pixel size
    float staticScale = 0.0f;
    juce::SharedResourcePointer<UiImages> images;
};
} // namespace lustreopto::ui

/** LustreOpto's editor (Phase 7): a rendered champagne rack panel. Knobs, selectors, toggles and the
    VU meter are children whose component IDs are their parameter IDs (the meter's is "vu");
    Oversampling and Tolerance are in the settings menu, opened from the top strip. The
    panel, its legends and scales are painted once into a cached image. */
class LustreOptoAudioProcessorEditor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit LustreOptoAudioProcessorEditor(LustreOptoAudioProcessor& owner);
    ~LustreOptoAudioProcessorEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;

    static constexpr int editorWidth = 1100;
    static constexpr int editorHeight = 420;

    /** Runs the needle mechanics for `seconds` with the current readings (the timer's work). */
    void advanceMeter(double seconds);

    const lustreopto::ui::VuMeter& getVuMeter() const noexcept { return vu; }
    lustreopto::ui::AnalysisDrawer& getDrawer() noexcept { return drawer; }
    lustreopto::ui::SettingsMenu& getSettingsMenu() noexcept { return settingsMenu; }

    /** The drawer's span: the faceplate between the rack ears. */
    static constexpr int drawerLeft = 36;
    static constexpr int drawerWidth = editorWidth - 2 * drawerLeft;

private:
    struct NeedleMechanics
    {
        double zeta = 0.0;
        double omega = 0.0;
        double position = 0.0;
        double velocity = 0.0;

        void step(double target, double seconds, double omegaScale) noexcept;
    };

    void timerCallback() override;
    void updateTimingLock();
    void updateOversamplingStatus();
    void updateUnits();
    juce::String oversamplingStatus;
    void paintPanel(juce::Graphics& g);
    lustreopto::ui::Knob& addKnob(const char* parameterID, float capRadius);

    LustreOptoAudioProcessor& audioProcessor;
    lustreopto::ui::PanelLookAndFeel lookAndFeel;

    std::vector<std::unique_ptr<lustreopto::ui::Knob>> knobs;
    std::vector<std::unique_ptr<juce::SliderParameterAttachment>> knobAttachments;
    std::unique_ptr<lustreopto::ui::RotarySwitch> timingSwitch, scHpfSwitch, meterSwitch,
        stereoSwitch;
    std::unique_ptr<lustreopto::ui::ToggleSwitch> sourceToggle, matchToggle;
    lustreopto::ui::VuMeter vu;
    lustreopto::ui::AnalysisDrawer drawer; ///< over the panel; rises from the bottom edge
    lustreopto::ui::MenuButton settingsButton;
    lustreopto::ui::SettingsMenu settingsMenu; ///< on top of everything

    NeedleMechanics needle;
    double lastTick = 0.0;

    juce::Image panelCache; ///< panel, legends and scales at the physical pixel size

    /** Hover popups (after a second), e.g. what each Timing position does. */
    juce::TooltipWindow tooltips{this, 1000};
    float panelCacheScale = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LustreOptoAudioProcessorEditor)
};
