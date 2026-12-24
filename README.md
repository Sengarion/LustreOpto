# LustreOpto

A free, open-source optical compressor for macOS (VST3 and CLAP), inspired by a classic Danish tube opto compressor.

- **Opto compression fitted to measurements.** The threshold curve and the timing are fitted to public recordings of a real unit.
- **Tube and transformer colour** from circuit models, with 2x, 4x or 8x oversampling.
- **Four timing modes:** Fixed, Manual, Fix/Man (your timing plus fast peak catching) and Fix/2A (fast peaks plus a two-stage opto
  release that slows down the longer and harder it compresses).
- **Four stereo modes:** Linked, Dual Mono, Mid/Side and Mono. External sidechain and a sidechain low cut.
- **Every instance is slightly different.** Each one draws two of 25 modelled units, one per channel. Tolerance at 0 % makes them all
  identical.
- **Input Drive, Heat, Mix and Level Match**, a VU meter, and a drawer with harmonics and gain reduction displays.

## Requirements

- An Apple Silicon Mac with macOS 26 or later
- A host that loads VST3 or CLAP plugins (developed for REAPER)

## Build and install

You need Xcode, CMake 3.22 or later, and Ninja. The first configure downloads JUCE, the CLAP wrapper and Catch2.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build
```

The build also installs the plugins for your user, replacing any LustreOpto already there:
`~/Library/Audio/Plug-Ins/VST3/LustreOpto.vst3` and `~/Library/Audio/Plug-Ins/CLAP/LustreOpto.clap`.

Run the tests with:

```bash
ctest --test-dir build -j8
```

The plugins are signed ad hoc, not notarized by Apple. A copy you build yourself just works; macOS may block a copy downloaded from
elsewhere until you allow it in System Settings > Privacy & Security.

## How it works

See [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) for the model, what is fitted to data and what isn't. Some code comments refer to
development notes (`CLAUDE.md`, `docs/DECISIONS.md`, `docs/RESEARCH_AND_PLAN.md`) that aren't part of the public repository.

## Licence and credits

LustreOpto is free software under the [GNU Affero General Public License, version 3](LICENSE.md), without any warranty. If you
distribute it or a modified version, you must offer the source under the same licence.

[CREDITS.md](CREDITS.md) lists the measurements and libraries it builds on.

## Trademarks

LustreOpto is an independent project. It is not affiliated with, endorsed by or sponsored by any hardware or plugin manufacturer.
Product names mentioned in the documentation and the source code are trademarks of their owners and only identify the equipment that
was studied. TUBE-TECH is a registered trademark of Lydkraft ApS. VST is a trademark of Steinberg Media Technologies GmbH.
