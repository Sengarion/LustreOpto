# LustreOpto

A free, open-source optical compressor for macOS, Windows and Linux (VST3 and CLAP), inspired by a classic Danish
tube opto compressor.

**[Download](https://github.com/Sengarion/LustreOpto/releases)** for macOS, Windows and Linux. The
[wiki](https://github.com/Sengarion/LustreOpto/wiki) explains the whole signal path, with the equations.

- **Opto compression fitted to measurements.** The threshold curve and the timing are fitted to public recordings of a real unit.
- **Tube and transformer colour** from circuit models, with 2x, 4x or 8x oversampling.
- **Four timing modes:** Fixed, Manual, Fix/Man (your timing plus fast peak catching) and Fix/2A (fast peaks plus a two-stage opto
  release that slows down the longer and harder it compresses).
- **Four stereo modes:** Linked, Dual Mono, Mid/Side and Mono. External sidechain and a sidechain low cut.
- **Every instance is slightly different.** Each one draws two of 25 modelled units, one per channel. Tolerance at 0 % makes them all
  identical.
- **Input Drive, Heat, Mix and Level Match**, a VU meter, and a drawer with harmonics and gain reduction displays.

## Requirements

- **macOS:** 12 or later, Apple Silicon or Intel
- **Windows:** 64-bit Windows 10 or later. On an ARM computer, Windows 11: the ARM64 version is for hosts that run as native ARM64
  apps; for all other hosts, use the x64 version there too
- **Linux:** x86-64 with glibc 2.35 or later, as in Ubuntu 22.04
- A host that loads VST3 or CLAP plugins (developed for REAPER)

LustreOpto is developed and used on an Apple Silicon Mac. The other versions are built and tested
automatically, but have had little or no use in real projects. Reports are welcome under Issues.

## Build and install

You need CMake 3.22 or later, Ninja and Clang (macOS: Xcode; Windows: Visual Studio with clang-cl). The first configure downloads JUCE,
the CLAP wrapper and Catch2. On Linux, first install the packages listed in
[.github/workflows/build.yml](.github/workflows/build.yml).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build
```

- **macOS:** builds for Apple Silicon and macOS 26. For other Macs, add `"-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64"
  -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0`. The build also installs the plugins for your user, replacing any LustreOpto already there, in
  `~/Library/Audio/Plug-Ins/VST3` and `~/Library/Audio/Plug-Ins/CLAP`.
- **Windows:** configure in an x64 or, on an ARM computer, an ARM64 developer prompt, and add `-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`.
- **Linux:** add `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`.
- On Windows and Linux nothing is installed: the plugins are in `build/LustreOpto_artefacts/Release`.

Run the tests with:

```bash
ctest --test-dir build -j8
```

The Mac plugins are signed ad hoc, not notarized by Apple. A copy you build yourself just works; macOS may block a copy downloaded from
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
