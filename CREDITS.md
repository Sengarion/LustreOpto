# Credits

## Measurements

The threshold curve and the timing constants were fitted to recordings from:

> **Optical Dynamic Range Compressors (LA-2A, CL 1B)** by Riccardo Simionato and Stefano Fasciani,
> [Kaggle](https://www.kaggle.com/datasets/riccardosimionato/optical-dynamic-range-compressors-la-2a-cl-1b),
> DOI 10.34740/kaggle/dsv/8968089, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Only the two recordings of the CL 1B hardware were used. No audio from the dataset is included here. What was taken from it is a set
of fitted numbers, in `Source/dsp/GainComputer.h`, `Source/dsp/ControlPath.h` and `Source/dsp/AudioPath.h`. As far as those numbers are
an adaptation of the dataset, they are licensed under the GNU General Public License, version 3, which Creative Commons lists as a
[compatible licence](https://creativecommons.org/compatiblelicenses) for CC BY-SA 4.0, and
combined with the rest under section 13 of that licence. The authors of the dataset do not endorse this project.

The recordings are described in: R. Simionato and S. Fasciani, *Fully Conditioned and Low-Latency Black-Box Modeling of Analog
Compression*, DAFx-23, and *Modeling Time-Variant Responses of Optical Compressors with Selective State Space Models*,
[arXiv 2408.12549](https://arxiv.org/abs/2408.12549).

## Libraries

| Library | Used for | Licence |
|---|---|---|
| [JUCE 9](https://juce.com) | Plugin framework and interface | AGPLv3 |
| [VST3 SDK](https://github.com/steinbergmedia/vst3sdk) (in JUCE) | VST3 format | MIT |
| [CLAP](https://github.com/free-audio/clap) and [clap-helpers](https://github.com/free-audio/clap-helpers) | CLAP format | MIT |
| [clap-juce-extensions](https://github.com/free-audio/clap-juce-extensions) | CLAP format for JUCE | MIT |
| [Catch2](https://github.com/catchorg/Catch2) | Tests only | BSL-1.0 |

JUCE contains further libraries. Their licence texts, and those of the libraries above, are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); include that file with any binary you distribute.

## Artwork

The panel is rendered with Blender from `tools/ui/render_assets.py`. It uses no external images or textures.
