# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

# Catch2 suite, as two executables (same split as DynSat).
include(Catch)

# DSP tests (Tests/dsp/*.cpp): no JUCE at all (CLAUDE.md §0), so they build and run fast and
# catch any JUCE include in Source/dsp/. JUCE's recommended flag targets only add compiler
# options (optimisation, warnings), not JUCE headers.
file(GLOB LUSTREOPTO_DSP_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dsp/*.cpp")

add_executable(LustreOptoDSPTests ${LUSTREOPTO_DSP_TEST_SOURCES})

target_link_libraries(LustreOptoDSPTests
    PRIVATE
        LustreOptoDSP
        Catch2::Catch2WithMain
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

catch_discover_tests(LustreOptoDSPTests)

# Plugin tests (Tests/plugin/*.cpp) run through the JUCE AudioProcessor.
file(GLOB LUSTREOPTO_PLUGIN_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/plugin/*.cpp")

add_executable(LustreOptoTests ${LUSTREOPTO_PLUGIN_TEST_SOURCES})

# Link the plugin's shared-code library and copy its compile definitions and include paths
# (JUCE module settings, JucePlugin_* macros, Source/), so tests compile the same headers the
# plugin does.
target_link_libraries(LustreOptoTests
    PRIVATE
        LustreOpto
        Catch2::Catch2WithMain)

target_compile_definitions(LustreOptoTests
    PRIVATE
        $<TARGET_PROPERTY:LustreOpto,COMPILE_DEFINITIONS>)

target_include_directories(LustreOptoTests
    PRIVATE
        $<TARGET_PROPERTY:LustreOpto,INCLUDE_DIRECTORIES>)

catch_discover_tests(LustreOptoTests)

# A processor-only test cannot detect a CLAP wrapper returning unconditional success.
# The validator exits successfully on warnings, so require a passing result explicitly.
find_program(CLAP_VALIDATOR_EXECUTABLE clap-validator HINTS "$ENV{HOME}/.local/bin")
if(APPLE AND CLAP_VALIDATOR_EXECUTABLE)
    add_test(NAME "CLAP rejects random state"
        COMMAND "${CLAP_VALIDATOR_EXECUTABLE}" validate --json -t "^state-invalid-random$"
                "$<TARGET_BUNDLE_DIR:LustreOpto_CLAP>")
    set_tests_properties("CLAP rejects random state" PROPERTIES
        PASS_REGULAR_EXPRESSION [=["code"[ ]*:[ ]*"success"]=])
endif()
