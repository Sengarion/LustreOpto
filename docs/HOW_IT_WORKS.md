# How LustreOpto works

## Signal path

```
input > Input Drive > input transformer > opto cell > Gain > triode stage > push-pull stage > output transformer > Mix > Output
                                  |            ^
                                  +> detector > threshold, ratio, timing
```

Everything from the input transformer to the output transformer, including the detector, runs at the oversampled rate.

- **Input Drive** pushes the input transformer. It adds colour only: the detector compensates for it, so the amount of compression
  stays the same.
- **Gain** comes before the tubes, so make-up gain also sets how hard they work.
- **Heat** isn't part of the hardware that was studied. It adds colour that follows the gain reduction, and is off by default.
- **Oversampling** adds 0, 49, 61 or 65 samples of latency (Off, 2x, 4x, 8x), which the host compensates.

## Timing modes

| Mode | Behaviour |
|---|---|
| Fixed | 1 ms attack, 50 ms release |
| Manual | Your Attack and Release |
| Fix/Man | The stronger of the two above at any moment: fast peaks are caught, the rest follows your settings |
| Fix/2A | The stronger of Fixed and a two-stage opto release: half the gain reduction is back in 60 ms, then a slow tail that grows the longer and harder it compresses |

## What is fitted, and what isn't

| Part | Basis |
|---|---|
| Threshold curve and ratio | Fitted to recordings of a real unit ([credits](../CREDITS.md)) |
| Manual attack and release | Fitted to the same recordings; 0.82 dB RMS error in the gain reduction on passages kept out of the fit |
| Fixed timing | The published times |
| Frequency response | Published figures, with the top end fitted to the recorded sweeps |
| Harmonic distortion | Circuit models, calibrated to the published limits |
| Fix/2A's slow stage | Designed from published figures for classic opto levellers; not fitted to recordings |
| The 25 units | Designed, plausible component spreads; not measurements of 25 real units |

The recordings cover one unit, in Manual timing with Gain at 0 dB.

## Code

- `Source/dsp/`: the model, in plain C++20 without JUCE. Each stage is written once and runs on `double` (tests, fitting) or on two
  channels at a time (the plugin).
- `Source/`: the plugin and its interface.
- `tools/fit/`, `tools/dataset/`: fitting to the dataset, which you need to download yourself.
- `Tests/`: expected values come from specifications and theory, not from the code under test.
