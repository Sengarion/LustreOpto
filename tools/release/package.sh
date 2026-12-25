#!/bin/bash
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

# Builds the plugins from a committed copy of the source, tests them, and packs them with their
# licences. Runs on macOS (one download for Apple Silicon and Intel, macOS 12 and later), on Linux
# and on Windows (Git Bash, inside a Visual Studio x64 or arm64 environment); see .github/workflows/build.yml.
#
#   tools/release/package.sh <git repository> <output folder> [<folder with fetched dependencies>]
#
# Give it the published repository: the AGPL wants the source of exactly these binaries. The build
# runs in a temporary folder, and on macOS with a temporary HOME, so it doesn't touch the installed
# plugins. The third argument (e.g. build/_deps) saves downloading the pinned dependencies again.
set -euo pipefail

[ $# -ge 2 ] || { echo "usage: $0 <git repository> <output folder> [<_deps folder>]"; exit 2; }
mkdir -p "$2"
output=$(cd "$2" && pwd)
temporary=${RUNNER_TEMP:-${TMPDIR:-/tmp}}
here=$(cd "$(dirname "$0")" && pwd)
options=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLUSTREOPTO_BUILD_TOOLS=OFF)
display=()
exe=

case $(uname -s) in
    Darwin)
        platform=macOS-universal
        options+=("-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0) ;;
    Linux)
        platform=Linux-x86_64
        options+=(-DCMAKE_C_COMPILER="${CC:-clang}" -DCMAKE_CXX_COMPILER="${CXX:-clang++}")
        if [ -z "${DISPLAY:-}" ]; then display=(xvfb-run -a); fi ;;
    MINGW*|MSYS*|CLANGARM64*)
        platform=Windows-x64
        if [ "${VSCMD_ARG_TGT_ARCH:-}" = arm64 ]; then platform=Windows-arm64; fi
        temporary=$(cygpath -m "$temporary")
        options+=(-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl)
        exe=.exe ;;
    *) echo "unknown system"; exit 2 ;;
esac

if [ $# -ge 3 ]; then
    deps=$(cd "$3" && pwd)
    options+=(-DFETCHCONTENT_SOURCE_DIR_JUCE="$deps/juce-src"
              -DFETCHCONTENT_SOURCE_DIR_CLAP-JUCE-EXTENSIONS="$deps/clap-juce-extensions-src"
              -DFETCHCONTENT_SOURCE_DIR_CATCH2="$deps/catch2-src")
fi

work=$(mktemp -d "$temporary/lustreopto.XXXXXX")
trap 'rm -rf "$work"' EXIT
git clone -q "$1" "$work/source"
commit=$(git -C "$work/source" rev-parse --short HEAD)
version=$(sed -nE 's/^project\(LustreOpto VERSION ([0-9.]+).*/\1/p' "$work/source/CMakeLists.txt")
name="LustreOpto-$version-$platform"
archive="$name.zip"
if [ $platform = Linux-x86_64 ]; then archive="$name.tar.gz"; fi
[ ! -e "$output/$archive" ] || { echo "$output/$archive exists already"; exit 1; }
if [ $platform = macOS-universal ]; then export HOME="$work/home"; mkdir -p "$HOME"; fi

{ cmake -S "$work/source" -B "$work/build" "${options[@]}" && cmake --build "$work/build" -- -k 0; } > "$work/log" 2>&1 \
    || { "$here/ci_error.sh" "Build failed" "$work/log"; exit 1; }

# ${display[@]+...}: macOS's bash 3.2 calls an empty array unset.
on_display() { ${display[@]+"${display[@]}"} "$@"; }
on_display ctest --test-dir "$work/build" -j4 --output-on-failure > "$work/tests" 2>&1 \
    || { "$here/ci_error.sh" "Tests failed" "$work/tests"; exit 1; }
grep "tests passed" "$work/tests"
if [ $platform = macOS-universal ] && [ "$(uname -m)" = arm64 ] && arch -x86_64 /usr/bin/true 2>/dev/null; then
    for suite in LustreOptoDSPTests LustreOptoTests; do
        echo "Intel $suite: $(arch -x86_64 "$work/build/Tests/$suite" | grep "All tests passed")"
    done
fi

# A picture of the panel, to compare the platforms' fonts by eye.
LUSTREOPTO_SNAPSHOT="$work/panel.png" on_display "$work/build/Tests/LustreOptoTests$exe" "Snapshot: the editor at*" > /dev/null
cp "$work/panel.png" "$output/panel-$platform.png"

folder="$work/$name"
mkdir "$folder"
cp -R "$work/build/LustreOpto_artefacts/Release/VST3/LustreOpto.vst3" "$folder/"
cp -R "$work/build/LustreOpto_artefacts/Release/CLAP/LustreOpto.clap" "$folder/"
cp "$work/source"/{LICENSE,CREDITS,THIRD_PARTY_NOTICES}.md "$folder/"

case $platform in
    macOS-universal) needs="a Mac (Apple Silicon or Intel) with macOS 12 or later"; steps='1. In Finder, choose Go > Go to Folder and enter: ~/Library/Audio/Plug-Ins
2. Copy LustreOpto.vst3 into the VST3 folder, and LustreOpto.clap into the CLAP folder.
   You only need the format your host uses. Create the folder if it is not there.
3. Restart your host and let it scan for new plugins.

IF MACOS BLOCKS IT
LustreOpto is not notarized by Apple, so macOS may refuse to open a downloaded copy the first time.
Click Done (not Move to Trash), open System Settings > Privacy & Security, click Open Anyway next to
LustreOpto, and scan again in your host. Do this only for a copy from the address below.' ;;
    Windows-x64) needs="64-bit Windows 10 or later"; steps='1. Copy the whole LustreOpto.vst3 folder to C:\Program Files\Common Files\VST3
2. Copy LustreOpto.clap to C:\Program Files\Common Files\CLAP
   You only need the format your host uses. Create the folder if it is not there. Windows asks for
   administrator permission.
3. Restart your host and let it scan for new plugins.' ;;
    Windows-arm64) needs="Windows 11 on an ARM processor, and a host that runs as a native ARM64 app"
        steps='1. Copy the whole LustreOpto.vst3 folder to C:\Program Files\Common Files\VST3
2. Copy LustreOpto.clap to C:\Program Files\Common Files\CLAP
   You only need the format your host uses. Create the folder if it is not there. Windows asks for
   administrator permission.
3. Restart your host and let it scan for new plugins.

IF YOUR HOST DOES NOT FIND IT
It may be an x64 or ARM64EC app. Use the Windows-x64 download instead.' ;;
    Linux-x86_64) needs="64-bit Linux (x86-64) with glibc 2.35 or later, as in Ubuntu 22.04"; steps='1. Copy the whole LustreOpto.vst3 folder to ~/.vst3
2. Copy LustreOpto.clap to ~/.clap
   You only need the format your host uses. Create the folder if it is not there.
3. Restart your host and let it scan for new plugins.' ;;
esac
cat > "$folder/INSTALL.txt" <<TEXT
LustreOpto $version
Optical compressor, VST3 and CLAP. Needs $needs.

INSTALL
$steps

UNINSTALL
Delete the two from the folders above.

LICENCE AND SOURCE
Free software under the GNU Affero General Public License, version 3 (LICENSE.md), without any warranty.
Source of this build: https://github.com/Sengarion/LustreOpto (commit $commit)
CREDITS.md and THIRD_PARTY_NOTICES.md list what it builds on.
TEXT

if grep -rqaF "$work" "$folder" || grep -rqaF "/Users/$(id -un)" "$folder"; then
    echo "stopped: a path of this machine is in the plugins"; exit 1
fi

cd "$work"
case $platform in
    macOS-universal)
        for bundle in "$folder"/LustreOpto.{vst3,clap}; do
            codesign --verify --deep --strict "$bundle"
            [ "$(lipo -archs "$bundle/Contents/MacOS/LustreOpto" | tr " " "\n" | sort | xargs)" = "arm64 x86_64" ]
        done
        ditto -c -k --norsrc --noextattr --keepParent "$folder" "$output/$archive" ;;
    Windows-*)
        arch=x86_64-win
        if [ $platform = Windows-arm64 ]; then arch=arm64-win; fi
        [ -f "$folder/LustreOpto.vst3/Contents/$arch/LustreOpto.vst3" ] || { echo "not built for $platform"; exit 1; }
        cmake -E tar cf "$archive" --format=zip "$name"; cp "$archive" "$output/" ;;
    Linux-x86_64) tar czf "$output/$archive" "$name" ;;
esac
cd "$output"
# CMake's, because Git Bash on Windows has no shasum outside a login shell; tr: its line endings there.
cmake -E sha256sum "$archive" | tr -d "\r" | tee "$archive.sha256"
echo "built from commit $commit"
