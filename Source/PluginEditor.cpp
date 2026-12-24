// SPDX-FileCopyrightText: 2026 Holtackers
// SPDX-License-Identifier: AGPL-3.0-only

#include "PluginEditor.h"

#include "Parameters.h"
#include "PluginProcessor.h"
#include "dsp/VUMeterBallistics.h"

#if LUSTREOPTO_UI_ASSETS
    #include "LustreOptoUiAssets.h"
#endif

#include <algorithm>
#include <cmath>
#include <utility>

using lustreopto::ui::ChoiceRow;
using lustreopto::ui::Knob;
using lustreopto::ui::MenuButton;
using lustreopto::ui::ParameterSlider;
using lustreopto::ui::RotarySwitch;
using lustreopto::ui::SettingsMenu;
using lustreopto::ui::ToggleSwitch;
using lustreopto::ui::UiImages;
using lustreopto::ui::VuMeter;
namespace params = lustreopto::params;

namespace
{
// Panel colours: champagne enamel, screen-printed in near-black ink.
const juce::Colour panelColour{0xffc9bda4};
const juce::Colour ink{0xff1c1814};
const juce::Colour inkSoft{0xff3a332a};
const juce::Colour pointerWhite{0xfff4f1e8};
const juce::Colour faceInk{0xff1b1a17};
const juce::Colour faceRed{0xffb3261e};

// The settings menu: the analysis drawer's and the tooltips' colours.
const juce::Colour menuBackground{0xff15181c};
const juce::Colour menuOutline{0xff4a525c};
const juce::Colour menuText{0xfff0eee8};
const juce::Colour menuAmber{0xffffa21f};

// Geometry of the rendered images (tools/ui/render_assets.py). If an image changes, change these.
constexpr float knobImageSize = 640.0f;   ///< frame
constexpr float knobImageFace = 360.0f;   ///< cap outline, centred in the frame
constexpr float knobSkirtRatio = 1.22f;   ///< skirt radius / cap radius
constexpr float switchImageSize = 320.0f; ///< frame, axis at the centre
constexpr float switchImageSkirt = 156.0f;
constexpr float toggleImageSize = 288.0f; ///< frame, axis at the centre
constexpr float toggleImageWasher = 88.0f;
constexpr float vuImageWidth = 720.0f;
constexpr float vuImageHeight = 448.0f;
constexpr float vuImageBezelWidth = 640.0f;
const juce::Rectangle<float> vuImageFace{76.0f, 80.0f, 568.0f, 280.5f}; ///< visible face, px
constexpr float vuImageFaceCorner = 14.0f;

// The VU scale, printed on the face (image pixels): an arc about a pivot below the window.
const juce::Point<float> vuPivot{360.0f, 500.0f};
constexpr float vuArcRadius = 326.0f;
constexpr float vuHalfSweepDegrees = 47.0f;
constexpr double vuFullScale = 1.4125375446227544; ///< +3 VU, linear (10^(3/20))
constexpr double vuRestPin = -0.05;                ///< deflection at the left stop
constexpr double vuEndPin = 1.06 * vuFullScale;    ///< and at the right stop

// Knob travel (radians clockwise from 12 o'clock), as on most hardware dials: 288 degrees.
constexpr float knobStart = juce::MathConstants<float>::pi * 1.2f;
constexpr float knobEnd = juce::MathConstants<float>::pi * 2.8f;

juce::Font panelFont(float size, bool bold = true, float kerning = 0.10f)
{
    juce::Font f(juce::FontOptions(size, bold ? juce::Font::bold : juce::Font::plain));
    f.setExtraKerningFactor(kerning);
    return f;
}

/** Screen print: ink, with the faintest lighter edge below where the enamel catches the light. */
void print(juce::Graphics& g, const juce::String& text, juce::Rectangle<float> area, float size,
           juce::Justification justification = juce::Justification::centred,
           juce::Colour colour = ink, bool bold = true)
{
    g.setFont(panelFont(size, bold));
    g.setColour(juce::Colours::white.withAlpha(0.22f));
    g.drawText(text, area.translated(0.0f, 0.7f), justification, false);
    g.setColour(colour);
    g.drawText(text, area, justification, false);
}

void printAt(juce::Graphics& g, const juce::String& text, juce::Point<float> centre, float size,
             juce::Colour colour = ink, bool bold = true)
{
    print(g, text, juce::Rectangle<float>(size * 14.0f, size * 1.6f).withCentre(centre), size,
          juce::Justification::centred, colour, bold);
}

void showHostMenu(juce::Component& component, juce::RangedAudioParameter& parameter)
{
    if (auto* editor = component.findParentComponentOfClass<juce::AudioProcessorEditor>())
        if (auto* context = editor->getHostContext())
            if (auto menu = context->getContextMenuForParameter(&parameter))
                menu->getEquivalentPopupMenu().showMenuAsync(
                    juce::PopupMenu::Options().withTargetComponent(&component).withMousePosition());
}

int choiceCount(const juce::RangedAudioParameter& parameter)
{
    if (const auto* choice = dynamic_cast<const juce::AudioParameterChoice*>(&parameter))
        return choice->choices.size();

    return 2;
}

/** Halves an ARGB image (2 x 2 box average of premultiplied pixels). From LustreTX. */
juce::Image halve(const juce::Image& source)
{
    const int width = std::max(1, source.getWidth() / 2);
    const int height = std::max(1, source.getHeight() / 2);
    juce::Image result(juce::Image::ARGB, width, height, false);
    const juce::Image::BitmapData in(source, juce::Image::BitmapData::readOnly);
    juce::Image::BitmapData out(result, juce::Image::BitmapData::writeOnly);

    for (int y = 0; y < height; ++y)
    {
        const juce::uint8* row0 = in.getLinePointer(std::min(2 * y, in.height - 1));
        const juce::uint8* row1 = in.getLinePointer(std::min(2 * y + 1, in.height - 1));
        juce::uint8* target = out.getLinePointer(y);

        for (int x = 0; x < width; ++x)
        {
            const int x0 = std::min(2 * x, in.width - 1) * 4;
            const int x1 = std::min(2 * x + 1, in.width - 1) * 4;

            for (int k = 0; k < 4; ++k)
                target[x * 4 + k] = static_cast<juce::uint8>(
                    (row0[x0 + k] + row0[x1 + k] + row1[x0 + k] + row1[x1 + k] + 2) >> 2);
        }
    }

    return result;
}

/** Halves while the image is more than twice the target, then resamples once. From LustreTX. */
juce::Image resizedFor(juce::Image image, int width, int height)
{
    image = image.convertedToFormat(juce::Image::ARGB);

    while (image.getWidth() >= 2 * width && image.getHeight() >= 2 * height)
        image = halve(image);

    if (image.getWidth() == width && image.getHeight() == height)
        return image;

    juce::Image result(juce::Image::ARGB, width, height, true);
    juce::Graphics g(result);
    g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
    g.drawImage(image, juce::Rectangle<float>(static_cast<float>(width), static_cast<float>(height)),
                juce::RectanglePlacement::stretchToFit);
    return result;
}

float physicalScale(juce::Graphics& g)
{
    return std::max(0.25f, g.getInternalContext().getPhysicalPixelScaleFactor());
}

/** dsp::logKnob-aware position (0...1) of a value on a parameter's range. */
float positionOf(const juce::RangedAudioParameter& parameter, float value)
{
    return parameter.getNormalisableRange().convertTo0to1(value);
}
} // namespace

//==============================================================================
UiImages::UiImages()
{
#if LUSTREOPTO_UI_ASSETS
    for (int i = 0; i < LustreOptoUi::namedResourceListSize; ++i)
    {
        int size = 0;

        if (const auto* data =
                LustreOptoUi::getNamedResource(LustreOptoUi::namedResourceList[i], size))
            sources[juce::File::createFileWithoutCheckingPath(
                        LustreOptoUi::getNamedResourceOriginalFilename(
                            LustreOptoUi::namedResourceList[i]))
                        .getFileNameWithoutExtension()] = {data, size};
    }
#endif
}

juce::Image UiImages::decodeScaled(const juce::String& name, int width, int height) const
{
    const auto source = sources.find(name);

    if (source == sources.end())
        return {};

    auto image = juce::ImageFileFormat::loadFrom(source->second.data,
                                                 static_cast<size_t>(source->second.size));
    return image.isValid() ? resizedFor(image, width, height) : juce::Image{};
}

bool UiImages::draw(juce::Graphics& g, const juce::String& name, juce::Rectangle<float> dest,
                    float opacity)
{
    if (!has(name) || dest.isEmpty())
        return false;

    // Snap to the physical pixel grid, so the cached copy lands 1:1.
    const float scale = physicalScale(g);
    const float x0 = std::round(dest.getX() * scale);
    const float y0 = std::round(dest.getY() * scale);
    const int width = std::max(1, juce::roundToInt(dest.getWidth() * scale));
    const int height = std::max(1, juce::roundToInt(dest.getHeight() * scale));
    const auto key = name + "@" + juce::String(width) + "x" + juce::String(height);
    auto cached = scaled.find(key);

    if (cached == scaled.end())
    {
        auto image = decodeScaled(name, width, height);

        if (!image.isValid())
            return false;

        cached = scaled.emplace(key, image).first;
    }

    juce::Graphics::ScopedSaveState state(g);
    g.setImageResamplingQuality(juce::Graphics::mediumResamplingQuality);

    if (opacity < 1.0f)
        g.setOpacity(std::clamp(opacity, 0.0f, 1.0f));

    g.drawImage(cached->second,
                juce::Rectangle<float>(x0 / scale, y0 / scale, static_cast<float>(width) / scale,
                                       static_cast<float>(height) / scale),
                juce::RectanglePlacement::stretchToFit);
    return true;
}

bool UiImages::drawOnce(juce::Graphics& g, const juce::String& name, juce::Rectangle<float> dest)
{
    const float scale = physicalScale(g);
    auto image = decodeScaled(name, std::max(1, juce::roundToInt(dest.getWidth() * scale)),
                              std::max(1, juce::roundToInt(dest.getHeight() * scale)));

    if (!image.isValid())
        return false;

    juce::Graphics::ScopedSaveState state(g);
    g.setImageResamplingQuality(juce::Graphics::mediumResamplingQuality);
    g.drawImage(image, dest, juce::RectanglePlacement::stretchToFit);
    return true;
}

size_t UiImages::cachedBytes() const
{
    size_t bytes = 0;

    for (const auto& entry : scaled)
        bytes += static_cast<size_t>(entry.second.getWidth()) *
                 static_cast<size_t>(entry.second.getHeight()) * 4;

    return bytes;
}

//==============================================================================
lustreopto::ui::PanelLookAndFeel::PanelLookAndFeel()
{
    setColour(juce::BubbleComponent::backgroundColourId, juce::Colour(0xff15181c));
    setColour(juce::BubbleComponent::outlineColourId, juce::Colour(0xff4a525c));
    setColour(juce::TooltipWindow::textColourId, juce::Colour(0xfff0eee8));
    setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xff1d2227));
    setColour(juce::TooltipWindow::backgroundColourId, juce::Colour(0xf015181c));
    setColour(juce::TooltipWindow::outlineColourId, juce::Colour(0xff4a525c));
    setColour(juce::Slider::backgroundColourId, menuOutline);
    setColour(juce::Slider::trackColourId, menuAmber);
    setColour(juce::Slider::thumbColourId, menuText);
    setColour(juce::TextButton::buttonColourId, menuBackground.brighter(0.12f));
    setColour(juce::TextButton::textColourOffId, menuText);
    setColour(juce::ComboBox::outlineColourId, menuOutline); // a TextButton's outline too
}

juce::Font lustreopto::ui::PanelLookAndFeel::getTextButtonFont(juce::TextButton&, int)
{
    return panelFont(10.0f);
}

void lustreopto::ui::PanelLookAndFeel::drawRotarySlider(juce::Graphics& g, int x, int y,
                                                        int width, int height, float position,
                                                        float startAngle, float endAngle,
                                                        juce::Slider& slider)
{
    const auto bounds = juce::Rectangle<int>(x, y, width, height).toFloat();
    const auto centre = bounds.getCentre();
    const auto* knob = dynamic_cast<const Knob*>(&slider);
    const float r = knob != nullptr ? knob->capRadius : 0.3f * static_cast<float>(width);
    // A locked knob (Attack and Release in FIXED timing) points straight down, at the printed FIX.
    const float angle = slider.isEnabled() ? startAngle + position * (endAngle - startAngle)
                                           : juce::MathConstants<float>::pi;
    const float size = knobImageSize * 2.0f * r / knobImageFace;

    if (!images->draw(g, "knob", juce::Rectangle<float>(size, size).withCentre(centre)))
    {
        g.setColour(juce::Colour(0xff111112));
        g.fillEllipse(juce::Rectangle<float>(2.0f * r * knobSkirtRatio, 2.0f * r * knobSkirtRatio)
                          .withCentre(centre.translated(0.0f, 3.0f)));
        g.setColour(juce::Colour(0xff1d1d1f));
        g.fillEllipse(juce::Rectangle<float>(2.0f * r, 2.0f * r).withCentre(centre));
    }

    // The painted index line on the cap.
    const float lineWidth = std::max(2.0f, r * 0.075f);
    juce::Path line;
    line.addRoundedRectangle(-0.5f * lineWidth, -0.86f * r, lineWidth, 0.50f * r,
                             0.5f * lineWidth);
    g.setColour(juce::Colours::black.withAlpha(0.45f));
    g.fillPath(line, juce::AffineTransform::rotation(angle).translated(centre.translated(0.0f,
                                                                                         0.8f)));
    g.setColour(pointerWhite);
    g.fillPath(line, juce::AffineTransform::rotation(angle).translated(centre));
}

namespace
{
constexpr float tooltipPadding = 9.0f;
constexpr float tooltipMaxWidth = 520.0f;

juce::TextLayout tooltipLayout(const juce::String& text)
{
    juce::AttributedString attributed;
    const auto colour = juce::Colour(0xfff0eee8);
    juce::StringArray lines;
    lines.addLines(text);

    for (int i = 0; i < lines.size(); ++i)
    {
        const auto& line = lines[i];
        const int split = line.indexOf(" - ");
        const auto end = i + 1 < lines.size() ? juce::String("\n") : juce::String();

        if (split > 0)
        {
            attributed.append(line.substring(0, split), panelFont(12.5f, true, 0.02f), colour);
            attributed.append(line.substring(split) + end, panelFont(12.5f, false, 0.0f),
                              colour.withAlpha(0.85f));
        }
        else
        {
            attributed.append(line + end, panelFont(12.5f, false, 0.0f), colour);
        }
    }

    attributed.setLineSpacing(3.0f);
    juce::TextLayout layout;
    layout.createLayout(attributed, tooltipMaxWidth);
    return layout;
}
} // namespace

juce::Rectangle<int> lustreopto::ui::PanelLookAndFeel::getTooltipBounds(
    const juce::String& text, juce::Point<int> screenPosition, juce::Rectangle<int> parentArea)
{
    const auto layout = tooltipLayout(text);
    float width = 0.0f;

    for (int i = 0; i < layout.getNumLines(); ++i)
        width = std::max(width, layout.getLine(i).getLineBoundsX().getLength());

    const int w = juce::roundToInt(width + 2.0f * tooltipPadding + 1.0f);
    const int h = juce::roundToInt(layout.getHeight() + 2.0f * tooltipPadding);
    return juce::Rectangle<int>(screenPosition.x > parentArea.getCentreX() ? screenPosition.x - (w + 12)
                                                                           : screenPosition.x + 24,
                                screenPosition.y > parentArea.getCentreY() ? screenPosition.y - (h + 6)
                                                                           : screenPosition.y + 6,
                                w, h)
        .constrainedWithin(parentArea);
}

void lustreopto::ui::PanelLookAndFeel::drawTooltip(juce::Graphics& g, const juce::String& text,
                                                   int width, int height)
{
    const auto bounds = juce::Rectangle<int>(width, height).toFloat();
    g.setColour(findColour(juce::TooltipWindow::backgroundColourId));
    g.fillRoundedRectangle(bounds, 5.0f);
    g.setColour(findColour(juce::TooltipWindow::outlineColourId));
    g.drawRoundedRectangle(bounds.reduced(0.5f), 5.0f, 1.0f);
    tooltipLayout(text).draw(g, bounds.reduced(tooltipPadding));
}

//==============================================================================
Knob::Knob()
{
    setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
    setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    setRotaryParameters(knobStart, knobEnd, true);
    setMouseDragSensitivity(250);
    setVelocityBasedMode(false);
    setScrollWheelEnabled(true);
}

bool Knob::hitTest(int x, int y)
{
    const auto centre = getLocalBounds().toFloat().getCentre();
    return centre.getDistanceFrom({static_cast<float>(x), static_cast<float>(y)}) <=
           capRadius * knobSkirtRatio + 2.0f;
}

//==============================================================================
void ParameterSlider::mouseDown(const juce::MouseEvent& e)
{
    if (e.mods.isPopupMenu())
    {
        if (auto* editor = findParentComponentOfClass<juce::AudioProcessorEditor>())
            if (auto* processor = editor->getAudioProcessor())
                for (auto* parameter : processor->getParameters())
                    if (auto* ranged = dynamic_cast<juce::RangedAudioParameter*>(parameter))
                        if (ranged->getParameterID() == getComponentID())
                        {
                            showHostMenu(*this, *ranged);
                            return;
                        }

        return;
    }

    juce::Slider::mouseDown(e);
}

//==============================================================================
RotarySwitch::RotarySwitch(juce::RangedAudioParameter& parameterIn,
                           std::vector<int> anglesDegrees, float skirtDiameter,
                           juce::UndoManager* undoManager)
    : parameter(parameterIn), angles(std::move(anglesDegrees)), skirt(skirtDiameter),
      attachment(
          parameterIn,
          [this](float value)
          {
              index = std::clamp(juce::roundToInt(value), 0,
                                 static_cast<int>(angles.size()) - 1);
              repaint();

              if (onChange)
                  onChange(index);
          },
          undoManager)
{
    setComponentID(parameter.getParameterID());
    setTitle(parameter.getName(64));
    setRepaintsOnMouseActivity(false);
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
    attachment.sendInitialUpdate();
}

void RotarySwitch::select(int newIndex)
{
    const int count = static_cast<int>(angles.size());
    newIndex = ((newIndex % count) + count) % count;

    if (newIndex != index)
        attachment.setValueAsCompleteGesture(static_cast<float>(newIndex));
}

void RotarySwitch::paint(juce::Graphics& g)
{
    const auto centre = getLocalBounds().toFloat().getCentre();
    const float size = switchImageSize * skirt / switchImageSkirt;
    const int angle = angles[static_cast<std::size_t>(index)];

    if (images->draw(g, "switch_" + juce::String(angle),
                     juce::Rectangle<float>(size, size).withCentre(centre)))
        return;

    // Plain fallback: a dark disc and a pointer.
    const float radians = juce::degreesToRadians(static_cast<float>(angle));
    g.setColour(juce::Colour(0xff151516));
    g.fillEllipse(juce::Rectangle<float>(skirt, skirt).withCentre(centre));
    g.setColour(pointerWhite);
    g.drawLine({centre, centre.getPointOnCircumference(0.7f * skirt, radians)}, 3.0f);
}

bool RotarySwitch::hitTest(int x, int y)
{
    // The knob and its legends.
    const auto centre = getLocalBounds().toFloat().getCentre();
    return centre.getDistanceFrom({static_cast<float>(x), static_cast<float>(y)}) <=
           0.5f * static_cast<float>(getWidth());
}

void RotarySwitch::mouseDown(const juce::MouseEvent& e)
{
    if (e.mods.isPopupMenu())
    {
        showHostMenu(*this, parameter);
        return;
    }

    const auto centre = getLocalBounds().toFloat().getCentre();
    const auto click = e.position;

    if (centre.getDistanceFrom(click) > 0.62f * skirt)
    {
        // A click near a legend selects that position.
        const float clicked = juce::radiansToDegrees(std::atan2(click.x - centre.x,
                                                                centre.y - click.y));
        int nearest = 0;

        for (std::size_t i = 1; i < angles.size(); ++i)
            if (std::abs(static_cast<float>(angles[i]) - clicked) <
                std::abs(static_cast<float>(angles[static_cast<std::size_t>(nearest)]) - clicked))
                nearest = static_cast<int>(i);

        select(nearest);
        return;
    }

    select(index + (e.mods.isShiftDown() ? -1 : 1));
}

void RotarySwitch::mouseWheelMove(const juce::MouseEvent&, const juce::MouseWheelDetails& wheel)
{
    wheelAccumulator += wheel.deltaY;

    if (std::abs(wheelAccumulator) < 0.12f)
        return;

    const int step = wheelAccumulator > 0.0f ? 1 : -1;
    wheelAccumulator = 0.0f;
    const int target = std::clamp(index + step, 0, static_cast<int>(angles.size()) - 1);

    if (target != index)
        select(target);
}

//==============================================================================
ToggleSwitch::ToggleSwitch(juce::RangedAudioParameter& parameterIn, int upIndex,
                           float washerDiameter, juce::UndoManager* undoManager)
    : parameter(parameterIn), upChoice(upIndex), washer(washerDiameter),
      attachment(
          parameterIn,
          [this](float value)
          {
              index = juce::roundToInt(value);
              repaint();
          },
          undoManager)
{
    setComponentID(parameter.getParameterID());
    setTitle(parameter.getName(64));
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
    attachment.sendInitialUpdate();
}

void ToggleSwitch::paint(juce::Graphics& g)
{
    const auto centre = getLocalBounds().toFloat().getCentre();
    const float size = toggleImageSize * washer / toggleImageWasher;

    if (images->draw(g, isUp() ? "toggle_up" : "toggle_down",
                     juce::Rectangle<float>(size, size).withCentre(centre)))
        return;

    g.setColour(juce::Colour(0xff9a9a96));
    g.fillEllipse(juce::Rectangle<float>(washer, washer).withCentre(centre));
    g.setColour(juce::Colour(0xffdedfe2));
    g.drawLine({centre, centre.translated(0.0f, isUp() ? -0.9f * washer : 0.3f * washer)},
               0.22f * washer);
}

bool ToggleSwitch::hitTest(int x, int y)
{
    const auto centre = getLocalBounds().toFloat().getCentre();
    const auto point = juce::Point<float>(static_cast<float>(x), static_cast<float>(y));
    return std::abs(point.x - centre.x) <= 0.6f * washer &&
           std::abs(point.y - centre.y) <= 1.1f * washer;
}

void ToggleSwitch::mouseDown(const juce::MouseEvent& e)
{
    if (e.mods.isPopupMenu())
    {
        showHostMenu(*this, parameter);
        return;
    }

    const int count = choiceCount(parameter);
    attachment.setValueAsCompleteGesture(static_cast<float>((index + 1) % count));
}

//==============================================================================
ChoiceRow::ChoiceRow(juce::RangedAudioParameter& parameterIn, juce::StringArray segmentNames,
                     juce::UndoManager* undoManager)
    : parameter(parameterIn), names(std::move(segmentNames)),
      attachment(
          parameterIn,
          [this](float value)
          {
              index = juce::roundToInt(value);
              repaint();
          },
          undoManager)
{
    setComponentID(parameter.getParameterID());
    setTitle(parameter.getName(64));
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
    attachment.sendInitialUpdate();
}

void ChoiceRow::paint(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat().reduced(0.5f);
    const float width = bounds.getWidth() / static_cast<float>(names.size());
    g.setFont(panelFont(10.0f));

    for (int i = 0; i < names.size(); ++i)
    {
        const auto segment = bounds.withWidth(width).translated(static_cast<float>(i) * width, 0.0f);

        if (i == index)
        {
            g.setColour(menuAmber);
            g.fillRoundedRectangle(segment.reduced(1.5f), 3.0f);
        }

        g.setColour(i == index ? menuBackground : menuText);
        g.drawText(names[i], segment, juce::Justification::centred, false);
    }

    g.setColour(menuOutline);
    g.drawRoundedRectangle(bounds, 4.0f, 1.0f);
}

void ChoiceRow::mouseDown(const juce::MouseEvent& e)
{
    if (e.mods.isPopupMenu())
    {
        showHostMenu(*this, parameter);
        return;
    }

    const int clicked = std::clamp(e.x * names.size() / std::max(1, getWidth()), 0, names.size() - 1);

    if (clicked != index)
        attachment.setValueAsCompleteGesture(static_cast<float>(clicked));
}

//==============================================================================
MenuButton::MenuButton()
{
    setComponentID("settings");
    setTitle("Settings");
    setRepaintsOnMouseActivity(true);
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void MenuButton::setOpen(bool shouldPointUp)
{
    open = shouldPointUp;
    repaint();
}

void MenuButton::paint(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();
    const auto colour = isMouseOver() ? ink : inkSoft;
    print(g, "SETTINGS", bounds, 10.0f, juce::Justification::centredLeft, colour);

    const float x = juce::GlyphArrangement::getStringWidth(panelFont(10.0f), "SETTINGS") + 6.0f;
    const float y = bounds.getCentreY(), tip = open ? -2.0f : 2.0f;
    juce::Path chevron;
    chevron.startNewSubPath(x, y - tip);
    chevron.lineTo(x + 4.0f, y + tip);
    chevron.lineTo(x + 8.0f, y - tip);
    g.setColour(colour);
    g.strokePath(chevron, juce::PathStrokeType(1.5f));
}

void MenuButton::mouseDown(const juce::MouseEvent& e)
{
    if (!e.mods.isPopupMenu() && onClick)
        onClick();
}

//==============================================================================
SettingsMenu::SettingsMenu(juce::AudioProcessorValueTreeState& state, MenuButton& opener)
    : button(opener),
      oversampling(*state.getParameter(params::oversampling), {"OFF", "2x", "4x", "8x"},
                   state.undoManager),
      toleranceAttachment(*state.getParameter(params::tolerance), tolerance, state.undoManager)
{
    setComponentID("settingsMenu");

    oversampling.setTooltip("Oversampling changes when playback stops (PENDING until then). "
                            "Off has zero latency and more aliasing.");
    addAndMakeVisible(oversampling);

    const auto& parameter = *state.getParameter(params::tolerance);
    tolerance.setComponentID(params::tolerance);
    tolerance.setTitle(parameter.getName(64));
    tolerance.setSliderStyle(juce::Slider::LinearHorizontal);
    tolerance.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0); // paint() prints the value
    tolerance.onValueChange = [this] { repaint(); };
    tolerance.setDoubleClickReturnValue(
        true, static_cast<double>(parameter.convertFrom0to1(parameter.getDefaultValue())));
    tolerance.setTooltip(
        "TOLERANCE - every instance is its own pair of units, out of 25 with slightly "
        "different opto cells, timing, tubes and transformers\n"
        "0 - both channels are the exact fitted model, the same in every instance\n"
        "100 - the units' full differences");
    addAndMakeVisible(tolerance);

    redraw.setComponentID("redraw");
    redraw.setTooltip(
        "UNITS - the two units this instance drew, left and right (mid and side in M/S; one in "
        "mono), saved with the session\n"
        "REDRAW - draw two others, for instance after copying the plugin to another track: a copy "
        "keeps the original's units");
    redraw.onClick = [this]
    {
        if (onRedraw)
            onRedraw();
    };
    addAndMakeVisible(redraw);
}

void SettingsMenu::setOpen(bool shouldBeOpen)
{
    setVisible(shouldBeOpen);
    button.setOpen(shouldBeOpen);
}

void SettingsMenu::setUnitsText(const juce::String& newText)
{
    if (newText == unitsText)
        return;

    unitsText = newText;
    repaint();
}

void SettingsMenu::paint(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();
    g.setColour(menuBackground);
    g.fillRoundedRectangle(bounds, 5.0f);
    g.setColour(menuOutline);
    g.drawRoundedRectangle(bounds.reduced(0.5f), 5.0f, 1.0f);

    g.setColour(menuText);
    g.setFont(panelFont(10.0f));
    auto rows = getLocalBounds().reduced(14, padding);

    for (const auto& text : {juce::String("OVERSAMPLING"), juce::String("TOLERANCE"), unitsText})
        g.drawText(text, rows.removeFromTop(rowHeight), juce::Justification::centredLeft, false);

    g.drawText(tolerance.getTextFromValue(tolerance.getValue()),
               tolerance.getBounds().withX(tolerance.getRight()).withRight(getWidth() - 14),
               juce::Justification::centredRight, false);
}

void SettingsMenu::resized()
{
    auto rows = getLocalBounds().reduced(14, padding).withTrimmedLeft(98);
    oversampling.setBounds(rows.removeFromTop(rowHeight).withSizeKeepingCentre(rows.getWidth(), 22));
    tolerance.setBounds(rows.removeFromTop(rowHeight)
                            .withSizeKeepingCentre(rows.getWidth(), 22)
                            .withTrimmedRight(44));
    redraw.setBounds(rows.removeFromTop(rowHeight).removeFromRight(80).withSizeKeepingCentre(80, 22));
}

void SettingsMenu::mouseDown(const juce::MouseEvent& e)
{
    // The editor's clicks arrive here too (addMouseListener). The button opens and closes by itself.
    const auto* clicked = e.eventComponent;

    if (isVisible() && clicked != this && clicked != &button && !isParentOf(clicked))
        setOpen(false);
}

//==============================================================================
VuMeter::VuMeter()
{
    setComponentID("vu");
    setInterceptsMouseClicks(false, false);
}

float VuMeter::angleFor(double deflection) noexcept
{
    const double fraction = std::clamp(deflection, vuRestPin, vuEndPin) / vuFullScale;
    return juce::degreesToRadians(static_cast<float>(-vuHalfSweepDegrees +
                                                     2.0 * vuHalfSweepDegrees * fraction));
}

void VuMeter::setDeflection(double deflection)
{
    deflection = std::clamp(deflection, vuRestPin, vuEndPin);

    // Repaint only for a visible move (about a tenth of a pixel at the needle's tip).
    if (std::abs(angleFor(deflection) - angleFor(shown)) < 2.0e-4f)
        return;

    shown = deflection;
    repaint();
}

juce::Point<float> VuMeter::toLocal(juce::Point<float> imagePixels) const noexcept
{
    const float k = static_cast<float>(getWidth()) / vuImageWidth;
    return imagePixels * k;
}

void VuMeter::paintStatic(juce::Graphics& g) const
{
    const auto bounds = getLocalBounds().toFloat();
    const float k = bounds.getWidth() / vuImageWidth;
    const auto face = vuImageFace * k;

    if (!images->drawOnce(g, "vu_body", bounds))
    {
        const float bezelWidth = vuImageBezelWidth * k;
        g.setColour(juce::Colour(0xff121213));
        g.fillRoundedRectangle(
            juce::Rectangle<float>(bezelWidth, bezelWidth * 368.0f / 640.0f)
                .withCentre(bounds.getCentre()),
            13.0f * k * 2.0f);
        g.setColour(juce::Colour(0xfff0e3c2));
        g.fillRoundedRectangle(face, vuImageFaceCorner * k);
    }

    // The printed scale: -20...+3 VU on an arc, red from 0 VU up, the reading proportional to
    // voltage (a VU meter's movement), so 0 VU sits at 1 / 1.4125 of the travel.
    juce::Graphics::ScopedSaveState state(g);
    juce::Path clip;
    clip.addRoundedRectangle(face, vuImageFaceCorner * k);
    g.reduceClipRegion(clip);

    const auto pivot = vuPivot * k;
    const float arc = vuArcRadius * k;
    const auto at = [&](double vu, float radius)
    { return pivot.getPointOnCircumference(radius, angleFor(std::pow(10.0, vu / 20.0))); };

    juce::Path arcLine;
    arcLine.addCentredArc(pivot.x, pivot.y, arc, arc, 0.0f, angleFor(std::pow(10.0, -20.0 / 20.0)),
                          angleFor(1.0), true);
    g.setColour(faceInk);
    g.strokePath(arcLine, juce::PathStrokeType(1.6f * k * 2.0f));

    juce::Path red;
    red.addCentredArc(pivot.x, pivot.y, arc + 5.0f * k, arc + 5.0f * k, 0.0f, angleFor(1.0),
                      angleFor(vuFullScale), true);
    g.setColour(faceRed);
    g.strokePath(red, juce::PathStrokeType(10.0f * k));

    struct Mark
    {
        double vu;
        const char* text;
        bool major;
    };

    const Mark marks[] = {{-20.0, "20", true}, {-10.0, "10", true}, {-7.0, "7", true},
                          {-5.0, "5", true},   {-4.0, "", false},   {-3.0, "3", true},
                          {-2.0, "2", true},   {-1.0, "1", true},   {-0.5, "", false},
                          {0.0, "0", true},    {0.5, "", false},    {1.0, "1", true},
                          {1.5, "", false},    {2.0, "2", true},    {2.5, "", false},
                          {3.0, "3", true}};

    for (const auto& mark : marks)
    {
        const bool hot = mark.vu > 0.0;
        g.setColour(hot ? faceRed : faceInk);
        const float length = (mark.major ? 22.0f : 13.0f) * k;
        g.drawLine({at(mark.vu, arc), at(mark.vu, arc + length)}, (mark.major ? 2.6f : 1.8f) * k);

        if (*mark.text != '\0')
        {
            g.setFont(panelFont(25.0f * k, false, 0.0f));
            g.drawText(mark.text,
                       juce::Rectangle<float>(60.0f * k, 30.0f * k).withCentre(at(mark.vu,
                                                                                    arc + 44.0f * k)),
                       juce::Justification::centred, false);
        }
    }

    // Minus and plus just inside the ends of the arc, "VU" in the middle.
    g.setFont(panelFont(34.0f * k, false, 0.0f));
    g.setColour(faceInk);
    g.drawText(juce::String::fromUTF8("\xe2\x80\x93"),
               juce::Rectangle<float>(40.0f * k, 40.0f * k)
                   .withCentre(at(-20.0, arc - 30.0f * k).translated(10.0f * k, 0.0f)),
               juce::Justification::centred, false);
    g.setColour(faceRed);
    g.drawText("+", juce::Rectangle<float>(40.0f * k, 40.0f * k)
                        .withCentre(at(3.0, arc - 30.0f * k).translated(-10.0f * k, 0.0f)),
               juce::Justification::centred, false);
    g.setColour(faceInk);
    g.setFont(panelFont(44.0f * k, false, 0.04f));
    g.drawText("VU", juce::Rectangle<float>(160.0f * k, 50.0f * k).withCentre(toLocal({360.0f, 300.0f})),
               juce::Justification::centred, false);
}

void VuMeter::paint(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();
    const float scale = physicalScale(g);

    if (!staticLayer.isValid() || std::abs(scale - staticScale) > 1.0e-3f ||
        staticLayer.getWidth() != juce::roundToInt(bounds.getWidth() * scale))
    {
        staticScale = scale;
        staticLayer = juce::Image(juce::Image::ARGB, juce::roundToInt(bounds.getWidth() * scale),
                                  juce::roundToInt(bounds.getHeight() * scale), true);
        juce::Graphics layer(staticLayer);
        layer.addTransform(juce::AffineTransform::scale(scale));
        paintStatic(layer);
    }

    g.drawImage(staticLayer, bounds, juce::RectanglePlacement::stretchToFit);

    // The needle (with its shadow on the face), inside the window only.
    const float k = bounds.getWidth() / vuImageWidth;
    {
        juce::Graphics::ScopedSaveState state(g);
        juce::Path clip;
        clip.addRoundedRectangle(vuImageFace * k, vuImageFaceCorner * k);
        g.reduceClipRegion(clip);

        const auto pivot = vuPivot * k;
        const float angle = angleFor(shown);
        juce::Path needlePath;
        const float length = (vuArcRadius + 30.0f) * k;
        needlePath.startNewSubPath(-2.2f * k, 0.0f);
        needlePath.lineTo(2.2f * k, 0.0f);
        needlePath.lineTo(0.9f * k, -length);
        needlePath.lineTo(-0.9f * k, -length);
        needlePath.closeSubPath();

        g.setColour(juce::Colours::black.withAlpha(0.16f));
        g.fillPath(needlePath, juce::AffineTransform::rotation(angle).translated(
                                   pivot.translated(5.0f * k, 7.0f * k)));
        g.setColour(juce::Colour(0xff121110));
        g.fillPath(needlePath, juce::AffineTransform::rotation(angle).translated(pivot));
    }

    images->draw(g, "vu_glass", bounds);
}

//==============================================================================
namespace
{
struct KnobSpec
{
    const char* id;
    float x, y, capRadius;
    const char* name;
    const char* unit;
    std::vector<std::pair<float, const char*>> marks;
    int ticks;
};

const std::vector<KnobSpec>& knobSpecs()
{
    static const std::vector<KnobSpec> specs{
        {params::threshold, 112.0f, 178.0f, 34.0f, "THRESHOLD", "dBu",
         {{-40.0f, "-40"}, {-30.0f, "-30"}, {-20.0f, "-20"}, {-10.0f, "-10"}, {0.0f, "0"},
          {10.0f, "+10"}, {20.0f, "+20"}},
         31},
        {params::ratio, 250.0f, 178.0f, 34.0f, "RATIO", ": 1",
         {{2.0f, "2"}, {3.0f, "3"}, {4.0f, "4"}, {6.0f, "6"}, {8.0f, "8"}, {10.0f, "10"}},
         31},
        {params::attack, 388.0f, 178.0f, 34.0f, "ATTACK", "ms",
         {{0.5f, ".5"}, {1.0f, "1"}, {3.0f, "3"}, {10.0f, "10"}, {30.0f, "30"},
          {100.0f, "100"}, {300.0f, "300"}},
         31},
        {params::release, 526.0f, 178.0f, 34.0f, "RELEASE", "s",
         {{0.05f, ".05"}, {0.1f, ".1"}, {0.3f, ".3"}, {1.0f, "1"}, {3.0f, "3"}, {10.0f, "10"}},
         31},
        {params::gain, 664.0f, 178.0f, 34.0f, "GAIN", "dB",
         {{0.0f, "0"}, {5.0f, "5"}, {10.0f, "10"}, {15.0f, "15"}, {20.0f, "20"}, {25.0f, "25"},
          {30.0f, "30"}},
         31},
        {params::inputDrive, 75.5f, 348.0f, 24.0f, "DRIVE", "dB",
         {{-12.0f, "-12"}, {0.0f, "0"}, {12.0f, "+12"}, {24.0f, "+24"}},
         19},
        {params::heat, 617.1f, 348.0f, 24.0f, "HEAT", "%",
         {{0.0f, "0"}, {50.0f, "50"}, {100.0f, "100"}},
         21},
        {params::mix, 711.0f, 348.0f, 24.0f, "MIX", "",
         {{0.0f, "DRY"}, {50.0f, "50"}, {100.0f, "WET"}},
         21},
        {params::outputTrim, 922.3f, 348.0f, 24.0f, "OUTPUT", "dB",
         {{-24.0f, "-24"}, {-12.0f, "-12"}, {0.0f, "0"}, {12.0f, "+12"}, {24.0f, "+24"}},
         17},
    };
    return specs;
}

struct SwitchSpec
{
    float x, y, skirt;
    const char* name;
    std::vector<const char*> legends;
};

/** Bottom row: the knobs' caps are centred on y 348, but their skirts reach further down, so their
    bodies centre at about 351.25 (measured on 2x renders). The selectors' skirts and the toggles'
    washers are centred on 347.5 and 350 at their own centre lines, so these put every body's
    centre on the same line. */
constexpr float selectorY = 351.75f;
constexpr float toggleY = 349.25f;

const SwitchSpec scHpfSpec{184.9f, selectorY, 40.0f, "LOW CUT", {"OFF", "60", "90", "150"}};
const SwitchSpec stereoSpec{352.2f, selectorY, 40.0f, "STEREO", {"LINK", "DUAL", "M/S", "MONO"}};
const SwitchSpec timingSpec{495.2f, selectorY, 44.0f, "TIMING",
                            {"FIXED", "MANUAL", "FIX/MAN", "FIX/2A"}};
const SwitchSpec meterSpec{803.9f, selectorY, 40.0f, "METER", {"IN", "GR", "OUT"}};
const std::vector<int> threeWay{-45, 0, 45};
const std::vector<int> fourWay{-60, -20, 20, 60};

constexpr float toggleWasher = 28.0f;
const juce::Point<float> sourceToggleAt{261.2f, toggleY};
const juce::Point<float> matchToggleAt{1019.0f, toggleY};

/** SETTINGS and its menu line up with the left edge of the VU meter's bezel. */
constexpr int settingsLeft = 735;

/** The VU meter's bezel at the panel: vuBezelUnits wide, centred here. */
const juce::Point<float> vuCentre{885.0f, 172.0f};
constexpr float vuBezelUnits = 300.0f;

/** Bottom row: every control's name is centred on this line, and the topmost legend of every
    selector and toggle (and the top figure of the small knobs) sits on legendTopY. */
constexpr float bottomNameY = 402.0f;
constexpr float legendTopY = 306.0f;

float switchLegendRadius(float skirt)
{
    return 0.5f * skirt * 1.52f + 12.0f;
}

/** The radius the legends sit on: at least switchLegendRadius(), and far enough out that the
    topmost legend lands on legendTopY. */
float legendRadiusFor(const SwitchSpec& spec, const std::vector<int>& angles)
{
    int nearestUp = 90;

    for (const int a : angles)
        nearestUp = std::min(nearestUp, std::abs(a));

    const float reach = (spec.y - legendTopY) /
                        std::cos(juce::degreesToRadians(static_cast<float>(nearestUp)));
    return std::max(switchLegendRadius(spec.skirt), reach);
}

float knobSizeFor(float capRadius)
{
    return knobImageSize * 2.0f * capRadius / knobImageFace;
}
} // namespace

//==============================================================================
void LustreOptoAudioProcessorEditor::NeedleMechanics::step(double target, double seconds,
                                                           double omegaScale) noexcept
{
    // The meter movement: the same 2nd-order system as dsp::VUMeterBallistics, stepped exactly
    // for a constant input over `seconds`.
    const double w = omega * omegaScale;
    const double sigma = zeta * w;
    const double wd = w * std::sqrt(1.0 - zeta * zeta);
    const double e = std::exp(-sigma * seconds);
    const double c = std::cos(wd * seconds);
    const double s = std::sin(wd * seconds);
    const double ey = position - target;
    const double nextY = e * (c + sigma / wd * s) * ey + e * s / wd * velocity;
    velocity = -e * w * w / wd * s * ey + e * (c - sigma / wd * s) * velocity;
    position = target + nextY;

    // The pins.
    if (position < vuRestPin || position > vuEndPin)
    {
        position = std::clamp(position, vuRestPin, vuEndPin);
        velocity = 0.0;
    }
}

LustreOptoAudioProcessorEditor::LustreOptoAudioProcessorEditor(LustreOptoAudioProcessor& owner)
    : AudioProcessorEditor(owner), audioProcessor(owner), drawer(owner),
      settingsMenu(owner.getValueTreeState(), settingsButton)
{
    setLookAndFeel(&lookAndFeel);
    setOpaque(true);

    for (const auto& spec : knobSpecs())
        addKnob(spec.id, spec.capRadius);

    auto& state = audioProcessor.getValueTreeState();
    const auto makeSwitch = [&](const char* id, const std::vector<int>& angles, float skirt)
    {
        auto created = std::make_unique<RotarySwitch>(*state.getParameter(id), angles, skirt,
                                                      state.undoManager);
        addAndMakeVisible(*created);
        return created;
    };

    scHpfSwitch = makeSwitch(params::scHpf, fourWay, scHpfSpec.skirt);
    timingSwitch = makeSwitch(params::timing, fourWay, timingSpec.skirt);
    meterSwitch = makeSwitch(params::meter, threeWay, meterSpec.skirt);
    updateOversamplingStatus();
    stereoSwitch = makeSwitch(params::stereoMode, fourWay, stereoSpec.skirt);
    stereoSwitch->setTooltip(
        "LINK - both channels share one gain reduction (stereo)\n"
        "DUAL - left and right compress independently (dual mono)\n"
        "M/S - mid and side compress independently\n"
        "MONO - the sum of left and right, compressed, on both outputs");
    timingSwitch->onChange = [this](int) { updateTimingLock(); };
    timingSwitch->setTooltip(
        "FIXED - fixed fast timing (1 ms / 50 ms); Attack and Release locked\n"
        "MANUAL - your Attack and Release only\n"
        "FIX/MAN - your Attack and Release, plus the fixed timing catching peaks\n"
        "FIX/2A - the fixed timing catching peaks, plus a classic two-stage opto release: "
        "10 ms attack, half the GR back in 60 ms, then a slow tail that grows the longer and "
        "harder it compresses (fully back in about 0.3 s after a brief peak, 1 s after a phrase, "
        "6 s after long heavy compression); Attack and Release locked");
    updateTimingLock();

    sourceToggle = std::make_unique<ToggleSwitch>(
        *state.getParameter(params::scSource),
        static_cast<int>(params::SidechainSource::External), toggleWasher, state.undoManager);
    matchToggle = std::make_unique<ToggleSwitch>(*state.getParameter(params::levelMatch),
                                                 static_cast<int>(params::LevelMatch::On),
                                                 toggleWasher, state.undoManager);
    matchToggle->setTooltip("LEVEL MATCH - holds the output at the input's loudness (measured over "
                            "about 1.5 s), so a comparison with bypass isn't won by level alone");
    addAndMakeVisible(*sourceToggle);
    addAndMakeVisible(*matchToggle);
    addAndMakeVisible(vu);
    addAndMakeVisible(drawer); // after the panel's controls, so it covers them when open

    settingsMenu.onRedraw = [this]
    {
        audioProcessor.redrawUnits();
        updateUnits();
    };
    settingsButton.onClick = [this] { settingsMenu.setOpen(!settingsMenu.isVisible()); };
    addAndMakeVisible(settingsButton);
    addChildComponent(settingsMenu);        // closed, and over everything when open
    addMouseListener(&settingsMenu, true); // a click elsewhere closes it
    updateUnits();

    needle.zeta = lustreopto::dsp::vuDampingRatio(lustreopto::dsp::VUConstants::overshoot);
    needle.omega = lustreopto::dsp::vuNaturalFrequency(
        needle.zeta, lustreopto::dsp::VUConstants::riseFraction,
        lustreopto::dsp::VUConstants::riseSeconds);

    setSize(editorWidth, editorHeight);
    lastTick = juce::Time::getMillisecondCounterHiRes();
    startTimerHz(60);
}

LustreOptoAudioProcessorEditor::~LustreOptoAudioProcessorEditor()
{
    stopTimer();
    removeMouseListener(&settingsMenu);
    setLookAndFeel(nullptr);
}

Knob& LustreOptoAudioProcessorEditor::addKnob(const char* parameterID, float capRadius)
{
    auto& state = audioProcessor.getValueTreeState();
    auto knob = std::make_unique<Knob>();
    knob->capRadius = capRadius;
    knob->setComponentID(parameterID);
    knob->setPopupDisplayEnabled(true, true, this);
    knob->setTitle(state.getParameter(parameterID)->getName(64));
    addAndMakeVisible(*knob);
    knobAttachments.push_back(std::make_unique<juce::SliderParameterAttachment>(
        *state.getParameter(parameterID), *knob, state.undoManager));
    const auto* parameter = state.getParameter(parameterID);
    knob->setDoubleClickReturnValue(
        true, static_cast<double>(parameter->convertFrom0to1(parameter->getDefaultValue())));
    knobs.push_back(std::move(knob));
    return *knobs.back();
}

void LustreOptoAudioProcessorEditor::updateOversamplingStatus()
{
    juce::String next;
    if (audioProcessor.isOversamplingPending())
        next = "OVERSAMPLING PENDING (" + params::oversamplingChoices()[audioProcessor.getActivePipeline()] +
               " active)";

    if (next != oversamplingStatus)
    {
        oversamplingStatus = next;
        panelCache = {};
        repaint();
    }
}

void LustreOptoAudioProcessorEditor::updateUnits()
{
    const auto units = audioProcessor.getUnits();
    const bool mono = audioProcessor.getMainBusNumInputChannels() == 1 ||
                      stereoSwitch->getIndex() == static_cast<int>(params::StereoMode::Mono);
    settingsMenu.setUnitsText(mono ? "UNIT " + juce::String(units.first + 1)
                              : "UNITS " + juce::String(units.first + 1) +
                                    juce::String::fromUTF8(" \xc2\xb7 ") +
                                    juce::String(units.second + 1));
}

void LustreOptoAudioProcessorEditor::updateTimingLock()
{
    // FIXED and FIX./2A have their own times: Attack and Release do nothing there, so they lock
    // at FIX. In MANUAL and FIX./MAN. they set the manual timing and turn as usual.
    const int mode = timingSwitch->getIndex();
    const bool fixed = mode == static_cast<int>(params::Timing::Fixed) ||
                       mode == static_cast<int>(params::Timing::FixedOpto);

    for (auto& knob : knobs)
        if (knob->getComponentID() == params::attack || knob->getComponentID() == params::release)
        {
            knob->setEnabled(!fixed);
            knob->setMouseCursor(fixed ? juce::MouseCursor::NormalCursor
                                       : juce::MouseCursor::ParentCursor);
            knob->repaint();
        }
}

void LustreOptoAudioProcessorEditor::resized()
{
    for (std::size_t i = 0; i < knobs.size(); ++i)
    {
        const auto& spec = knobSpecs()[i];
        const float size = knobSizeFor(spec.capRadius);
        knobs[i]->setBounds(juce::Rectangle<float>(size, size)
                                .withCentre({spec.x, spec.y})
                                .getSmallestIntegerContainer());
    }

    const auto placeSwitch = [](RotarySwitch& control, const SwitchSpec& spec)
    {
        const float image = switchImageSize * spec.skirt / switchImageSkirt;
        // Wide enough that a click on any legend lands inside (RotarySwitch::hitTest).
        const float size =
            std::max(image, 2.0f * (legendRadiusFor(spec, control.getAngles()) + 10.0f));
        control.setBounds(juce::Rectangle<float>(size, size)
                              .withCentre({spec.x, spec.y})
                              .getSmallestIntegerContainer());
    };

    placeSwitch(*scHpfSwitch, scHpfSpec);
    placeSwitch(*timingSwitch, timingSpec);
    placeSwitch(*meterSwitch, meterSpec);
    placeSwitch(*stereoSwitch, stereoSpec);

    const float toggleSize = toggleImageSize * toggleWasher / toggleImageWasher;
    sourceToggle->setBounds(juce::Rectangle<float>(toggleSize, toggleSize)
                                .withCentre(sourceToggleAt)
                                .getSmallestIntegerContainer());
    matchToggle->setBounds(juce::Rectangle<float>(toggleSize, toggleSize)
                               .withCentre(matchToggleAt)
                               .getSmallestIntegerContainer());

    settingsButton.setBounds(settingsLeft, 19, 90, 24);
    settingsMenu.setBounds(settingsLeft, 50, SettingsMenu::menuWidth, SettingsMenu::menuHeight);

    // The meter image is 720 x 448 px for a 640 px bezel.
    const float k = vuBezelUnits / vuImageBezelWidth;
    vu.setBounds(juce::Rectangle<float>(vuImageWidth * k, vuImageHeight * k)
                     .withCentre(vuCentre)
                     .getSmallestIntegerContainer());

    drawer.place(drawerLeft, drawerWidth, editorHeight);
}

void LustreOptoAudioProcessorEditor::paint(juce::Graphics& g)
{
    const float scale = physicalScale(g);

    if (!panelCache.isValid() || std::abs(scale - panelCacheScale) > 1.0e-3f)
    {
        panelCacheScale = scale;
        panelCache = juce::Image(juce::Image::RGB, juce::roundToInt(editorWidth * scale),
                                 juce::roundToInt(editorHeight * scale), true);
        juce::Graphics layer(panelCache);
        layer.addTransform(juce::AffineTransform::scale(scale));
        paintPanel(layer);
    }

    g.drawImage(panelCache, getLocalBounds().toFloat(), juce::RectanglePlacement::stretchToFit);
}

void LustreOptoAudioProcessorEditor::paintPanel(juce::Graphics& g)
{
    const auto bounds = getLocalBounds().toFloat();

    if (!lookAndFeel.images->drawOnce(g, "faceplate", bounds))
    {
        g.fillAll(panelColour);
        g.setColour(panelColour.darker(0.08f));
        g.fillRect(bounds.withWidth(34.0f));
        g.fillRect(bounds.withLeft(bounds.getRight() - 34.0f));
    }

    // A soft fall-off towards the corners, for depth.
    g.setGradientFill(juce::ColourGradient(juce::Colours::transparentBlack, bounds.getWidth() * 0.5f,
                                           bounds.getHeight() * 0.45f,
                                           juce::Colours::black.withAlpha(0.13f), 0.0f, 0.0f,
                                           true));
    g.fillRect(bounds);

    // Header.
    print(g, "LUSTRE", {58.0f, 14.0f, 160.0f, 34.0f}, 27.0f, juce::Justification::centredLeft);
    print(g, "OPTO", {186.0f, 17.0f, 90.0f, 30.0f}, 20.0f, juce::Justification::centredLeft,
          inkSoft, false);
    print(g, juce::String::fromUTF8("OPTICAL COMPRESSOR  \xc2\xb7  VALVE AMPLIFIER  \xc2\xb7  "
                                    "TRANSFORMER BALANCED"),
          {262.0f, 19.0f, 420.0f, 24.0f}, 9.5f, juce::Justification::centredLeft, inkSoft);
    print(g, "HOLTACKERS", {880.0f, 19.0f, 160.0f, 24.0f}, 10.0f,
          juce::Justification::centredRight, inkSoft);
    // The version, from CMake's project(VERSION ...), the same one the hosts read.
    print(g, "v" + juce::String(JucePlugin_VersionString), {880.0f, 35.0f, 160.0f, 14.0f}, 8.0f,
          juce::Justification::centredRight, inkSoft, false);
    // Under SETTINGS, so a waiting Oversampling change shows with the menu closed too.
    print(g, oversamplingStatus, {static_cast<float>(settingsLeft), 35.0f, 200.0f, 14.0f}, 8.0f,
          juce::Justification::centredLeft, faceRed);

    // Knob scales: evenly spaced fine ticks, longer ticks with figures at the marked values.
    auto& state = audioProcessor.getValueTreeState();

    for (const auto& spec : knobSpecs())
    {
        const auto& parameter = *state.getParameter(spec.id);
        const juce::Point<float> c{spec.x, spec.y};
        const float r = spec.capRadius;
        const float tickIn = knobSkirtRatio * r + 3.5f;
        const float majorOut = tickIn + 0.18f * r + 1.0f;
        const float minorOut = tickIn + 0.09f * r + 1.0f;
        const float figure = r > 30.0f ? 9.5f : 8.0f;
        const float labelRadius = majorOut + 4.0f + 0.8f * figure;
        const auto figureFont = panelFont(figure);

        // A figure's nearest edge sits just outside its tick, whichever side of the knob it is on.
        const auto figureCentre = [&](const juce::String& text, float a)
        {
            const float halfWidth = 0.5f * juce::GlyphArrangement::getStringWidth(figureFont, text);
            const float halfHeight = 0.36f * figure;
            const float reach = majorOut + 2.5f + std::abs(std::sin(a)) * halfWidth +
                                std::abs(std::cos(a)) * halfHeight;
            return c.getPointOnCircumference(reach, a);
        };
        const auto angleAt = [](float position) { return knobStart + position * (knobEnd - knobStart); };

        g.setColour(ink.withAlpha(0.85f));

        for (int i = 0; i < spec.ticks; ++i)
        {
            const float a = angleAt(static_cast<float>(i) / static_cast<float>(spec.ticks - 1));
            g.drawLine({c.getPointOnCircumference(tickIn, a), c.getPointOnCircumference(minorOut, a)},
                       1.0f);
        }

        for (const auto& [value, text] : spec.marks)
        {
            const float a = angleAt(positionOf(parameter, value));
            g.setColour(ink);
            g.drawLine({c.getPointOnCircumference(tickIn, a), c.getPointOnCircumference(majorOut, a)},
                       1.6f);
            printAt(g, text, figureCentre(text, a), figure);
        }

        // Attack and Release have a FIX position straight down, where FIXED timing parks them;
        // their unit moves up beside the name.
        const bool hasFix = juce::String(spec.id) == params::attack ||
                            juce::String(spec.id) == params::release;
        const float nameSize = r > 30.0f ? 13.0f : 11.0f;
        const auto nameAt = r > 30.0f ? c.translated(0.0f, -(labelRadius + 16.0f))
                                      : juce::Point<float>(c.x, bottomNameY);
        printAt(g, spec.name, nameAt, nameSize);

        if (hasFix)
        {
            const float down = juce::MathConstants<float>::pi;
            g.setColour(ink);
            g.drawLine({c.getPointOnCircumference(tickIn, down),
                        c.getPointOnCircumference(majorOut, down)},
                       1.6f);
            printAt(g, "FIX", figureCentre("FIX", down), figure);

            const float nameWidth =
                juce::GlyphArrangement::getStringWidth(panelFont(nameSize), spec.name);
            const float unitWidth =
                juce::GlyphArrangement::getStringWidth(panelFont(figure, false), spec.unit);
            printAt(g, spec.unit,
                    nameAt.translated(0.5f * nameWidth + 5.0f + 0.5f * unitWidth, 1.0f), figure,
                    inkSoft, false);
        }
        else if (*spec.unit != '\0')
        {
            printAt(g, spec.unit, c.translated(0.0f, knobSkirtRatio * r + 8.0f), figure - 1.0f,
                    inkSoft, false);
        }
    }

    // Selector legends around each chicken head, the name below.
    const auto legends = [&](const SwitchSpec& spec, const std::vector<int>& angles)
    {
        const juce::Point<float> c{spec.x, spec.y};
        const float radius = legendRadiusFor(spec, angles);

        for (std::size_t i = 0; i < angles.size(); ++i)
        {
            const float a = juce::degreesToRadians(static_cast<float>(angles[i]));
            const auto at = c.getPointOnCircumference(radius, a);
            const auto justification = angles[i] < -10   ? juce::Justification::centredRight
                                       : angles[i] > 10 ? juce::Justification::centredLeft
                                                        : juce::Justification::centred;
            auto area = juce::Rectangle<float>(60.0f, 12.0f).withCentre(at);

            if (angles[i] < -10)
                area = area.withRightX(at.x + 8.0f);
            else if (angles[i] > 10)
                area = area.withX(at.x - 8.0f);

            print(g, spec.legends[i], area, 8.5f, justification);
            g.setColour(ink);
            g.fillEllipse(juce::Rectangle<float>(2.4f, 2.4f)
                              .withCentre(c.getPointOnCircumference(0.5f * spec.skirt * 1.52f + 3.0f,
                                                                    a)));
        }

        printAt(g, spec.name, {c.x, bottomNameY}, 11.0f);
    };

    legends(scHpfSpec, fourWay);
    legends(timingSpec, fourWay);
    legends(meterSpec, threeWay);
    legends(stereoSpec, fourWay);

    // Toggles: the position legends above and below the bat.
    const auto toggleLegends = [&](juce::Point<float> c, const char* up, const char* down,
                                   const char* name)
    {
        printAt(g, up, {c.x, legendTopY}, 8.5f);
        printAt(g, down, c.translated(0.0f, 26.0f), 8.5f);
        printAt(g, name, {c.x, bottomNameY}, 11.0f);
    };

    toggleLegends(sourceToggleAt, "EXT", "INT", "KEY");
    toggleLegends(matchToggleAt, "ON", "OFF", "MATCH");

    // The side chain group: a title over its two controls, the rule from Low Cut's leftmost
    // legend to Key's washer.
    const float ruleLeft = scHpfSpec.x - 47.5f, ruleRight = sourceToggleAt.x + 14.0f;
    print(g, "SIDE CHAIN", {ruleLeft, 283.0f, ruleRight - ruleLeft, 14.0f}, 10.0f);
    g.setColour(ink.withAlpha(0.8f));
    g.drawLine(ruleLeft, 299.0f, ruleRight, 299.0f, 1.0f);
}

void LustreOptoAudioProcessorEditor::advanceMeter(double seconds)
{
    const auto& readings = audioProcessor.getMeterReadings();
    const int mode = meterSwitch->getIndex();
    double target = 0.0;
    double omegaScale = 1.0;

    if (mode == static_cast<int>(params::Meter::GainReduction))
    {
        // GR on the VU scale: no reduction rests on 0 VU, 10 dB on -10.
        target = std::pow(10.0, -static_cast<double>(audioProcessor.getGainReductionDb()) / 20.0);
    }
    else
    {
        // The audio thread already applies VU ballistics: the needle only smooths frame steps.
        const auto& source =
            mode == static_cast<int>(params::Meter::Input) ? readings.inputDbfs : readings.outputDbfs;
        const double dbfs = std::max(source[0].load(std::memory_order_acquire),
                                     source[1].load(std::memory_order_acquire));
        target = std::pow(10.0, (dbfs - lustreopto::dsp::VUConstants::referenceDbfs) / 20.0);
        omegaScale = 4.0;
    }

    // Small steps keep the exact update accurate whatever the frame rate.
    for (double left = std::clamp(seconds, 0.0, 2.0); left > 0.0; left -= 1.0 / 240.0)
        needle.step(target, std::min(left, 1.0 / 240.0), omegaScale);

    vu.setDeflection(needle.position);
}

void LustreOptoAudioProcessorEditor::timerCallback()
{
    const double now = juce::Time::getMillisecondCounterHiRes();
    updateOversamplingStatus();
    updateUnits();
    advanceMeter((now - lastTick) * 1.0e-3);
    lastTick = now;
}
