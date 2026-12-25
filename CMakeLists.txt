# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

# LustreOpto: optical compressor modelled on the Tube-Tech CL 1B (VST3, CLAP).
# See docs/HOW_IT_WORKS.md, and CLAUDE.md and docs/RESEARCH_AND_PLAN.md. The build follows DynSat's (../DynSat/CMakeLists.txt).
cmake_minimum_required(VERSION 3.22)

# Must come before project() (DynSat docs/DECISIONS.md: the wrapper's 10.11 default warns with Xcode 27).
set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Apple Silicon only")

project(LustreOpto VERSION 0.2.1 LANGUAGES C CXX)

# The DSP uses GNU vector types, which Microsoft's own compiler lacks: use clang-cl on Windows.
if (MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "On Windows, build with clang-cl: -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl")
endif()

# x64 only: JUCE compiles parts of its WebP code with a pragma that adds AVX2 or SSE4.1 to every function. Before
# Clang 21 the Windows intrinsics header doesn't compile under it (LLVM issue 95133), so C files get that
# header first. JUCE builds its helper tool in a CMake run of its own, which reads the environment.
if (MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64")
    string(APPEND CMAKE_C_FLAGS " /FIintrin.h")
    set(ENV{CFLAGS} "$ENV{CFLAGS} /FIintrin.h")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # Linux: the static DSP library goes into shared objects
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>") # no redistributable needed

option(LUSTREOPTO_BUILD_STANDALONE "Build the development app" OFF)
option(LUSTREOPTO_BUILD_TESTS "Build the Catch2 test suite" ON)
if (WIN32)
    set(LUSTREOPTO_TOOLS_DEFAULT OFF) # tools/fit maps files the POSIX way
else()
    set(LUSTREOPTO_TOOLS_DEFAULT ON)
endif()
option(LUSTREOPTO_BUILD_TOOLS "Build the dataset fitting tool (tools/fit)" ${LUSTREOPTO_TOOLS_DEFAULT})

include(FetchContent)

# Pinned inputs, the same as DynSat (CLAUDE.md §0). JUCE 9.0.4 = 3fb5cbc0340758596dac39f7c8de47d562b4896e.
FetchContent_Declare(JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 9.0.4
    GIT_SHALLOW TRUE
    GIT_PROGRESS TRUE)

FetchContent_Declare(clap-juce-extensions
    GIT_REPOSITORY https://github.com/free-audio/clap-juce-extensions.git
    GIT_TAG 7adee3a1bd4684d4caa5601100e364abccff4b4d
    GIT_SUBMODULES_RECURSE TRUE
    GIT_PROGRESS TRUE)

FetchContent_MakeAvailable(JUCE clap-juce-extensions)
include(cmake/LustreClapState.cmake)

# Framework-agnostic DSP (CLAUDE.md §0): no JUCE include paths, so anything in Source/dsp/ that
# includes JUCE fails to compile in LustreOptoDSPTests. JUCE's recommended flag targets only add
# compiler options (optimisation, warnings).
add_library(LustreOptoDSP STATIC Source/dsp/TubeStage.cpp)
target_include_directories(LustreOptoDSP PUBLIC Source)
target_compile_features(LustreOptoDSP PUBLIC cxx_std_20)
target_link_libraries(LustreOptoDSP
    PRIVATE
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

# Only macOS installs the plugins after a build: Windows' VST3 folder needs administrator rights.
if (APPLE)
    set(LUSTREOPTO_INSTALL TRUE)
else()
    set(LUSTREOPTO_INSTALL FALSE)
endif()

set(LUSTREOPTO_JUCE_FORMATS VST3)
if (LUSTREOPTO_BUILD_STANDALONE)
    list(APPEND LUSTREOPTO_JUCE_FORMATS Standalone)
endif()

juce_add_plugin(LustreOpto
    PRODUCT_NAME "LustreOpto"
    COMPANY_NAME "Holtackers"
    PLUGIN_MANUFACTURER_CODE Hltk
    PLUGIN_CODE Lopt
    BUNDLE_ID com.holtackers.lustreopto
    FORMATS ${LUSTREOPTO_JUCE_FORMATS}
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    VST3_CATEGORIES Fx Dynamics
    COPY_PLUGIN_AFTER_BUILD ${LUSTREOPTO_INSTALL})

# CLAP via the wrapper. DO_COPY FALSE: the wrapper's copy step runs before anything signs the
# bundle, so the installed .clap would fail `codesign --verify` (DynSat docs/DECISIONS.md).
clap_juce_extensions_plugin(TARGET LustreOpto
    CLAP_ID "com.holtackers.lustreopto"
    CLAP_FEATURES audio-effect compressor stereo mono
    CLAP_PROCESS_EVENTS_RESOLUTION_SAMPLES 16
    CLAP_USE_JUCE_PARAMETER_RANGES DISCRETE
    DO_COPY FALSE)

# Ad-hoc sign the whole bundle (as JUCE does for VST3), then install it.
if (APPLE)
    set(LUSTREOPTO_CLAP_INSTALL_DIR "$ENV{HOME}/Library/Audio/Plug-Ins/CLAP")
    add_custom_command(TARGET LustreOpto_CLAP POST_BUILD
        COMMAND xcrun codesign --force --sign - "$<TARGET_BUNDLE_DIR:LustreOpto_CLAP>"
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${LUSTREOPTO_CLAP_INSTALL_DIR}/LustreOpto.clap"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${LUSTREOPTO_CLAP_INSTALL_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "$<TARGET_BUNDLE_DIR:LustreOpto_CLAP>"
            "${LUSTREOPTO_CLAP_INSTALL_DIR}/LustreOpto.clap"
        VERBATIM)
endif()

if (APPLE AND TARGET LustreOpto_Standalone)
    # The development app is signed locally and never installed.
    add_custom_command(TARGET LustreOpto_Standalone POST_BUILD
        COMMAND xcrun codesign --force --sign - "$<TARGET_BUNDLE_DIR:LustreOpto_Standalone>"
        VERBATIM)
endif()

target_sources(LustreOpto
    PRIVATE
        Source/AnalysisDrawer.cpp
        Source/PluginEditor.cpp
        Source/PluginProcessor.cpp)

target_include_directories(LustreOpto
    PUBLIC
        Source)

# Rendered UI images (Blender, tools/ui/render_assets.py). Without them the editor draws plain
# shapes, so a checkout without Resources/ui still builds. The contact sheet and the previews
# are for review only.
file(GLOB LUSTREOPTO_UI_IMAGES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/Resources/ui/*.png ${CMAKE_CURRENT_SOURCE_DIR}/Resources/ui/*.jpg)
list(FILTER LUSTREOPTO_UI_IMAGES EXCLUDE REGEX "contact_sheet")

if (LUSTREOPTO_UI_IMAGES)
    juce_add_binary_data(LustreOptoUiAssets
        HEADER_NAME LustreOptoUiAssets.h
        NAMESPACE LustreOptoUi
        SOURCES ${LUSTREOPTO_UI_IMAGES})
    target_link_libraries(LustreOpto PRIVATE LustreOptoUiAssets)
    target_compile_definitions(LustreOpto PUBLIC LUSTREOPTO_UI_ASSETS=1)
endif()

target_compile_definitions(LustreOpto
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0)

target_link_libraries(LustreOpto
    PRIVATE
        LustreOptoDSP
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

# Elsewhere, link-time optimisation needs a matching LLVM linker and archiver.
if (APPLE)
    target_link_libraries(LustreOpto PUBLIC juce::juce_recommended_lto_flags)
endif()

# Dataset fitting tool (docs/RESEARCH_AND_PLAN.md §7.4): runs the plugin's own control path, so
# no JUCE, like the DSP tests. Not installed.
if (LUSTREOPTO_BUILD_TOOLS)
    find_package(Threads REQUIRED)
    add_executable(lustreopto-fit tools/fit/FitControlPath.cpp)
    target_link_libraries(lustreopto-fit
        PRIVATE
            LustreOptoDSP
            Threads::Threads
            juce::juce_recommended_config_flags
            juce::juce_recommended_warning_flags)
endif()

if (LUSTREOPTO_BUILD_TESTS)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.16.1
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE)
    FetchContent_MakeAvailable(Catch2)

    enable_testing()
    add_subdirectory(Tests)
endif()
