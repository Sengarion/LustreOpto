# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

# JUCE's setStateInformation returns void. The pinned CLAP wrapper therefore reports
# success for every nonempty stream. Change only its final handoff in a build-local copy.
function(lustre_opto_clap_state_adapter)
    get_target_property(root clap_juce_sources CLAP_JUCE_SOURCE_DIR)
    set(wrapper "${root}/src/wrapper/clap-juce-wrapper.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${wrapper}")
    file(READ "${wrapper}" source)
    set(original [=[        // JUCE has no way to report an unstream error; setStateInformation is void
        // So we just have to assume it works.
        processor->setStateInformation(chunkMemory.getData(), (int)chunkMemory.getSize());
        chunkMemory.reset();
        return true;]=])
    set(checked [=[        auto* opto = dynamic_cast<LustreOptoAudioProcessor*>(processor.get());
        const auto size = chunkMemory.getSize();
        const bool restored = opto != nullptr &&
            size <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
            opto->restoreState(chunkMemory.getData(), static_cast<int>(size));
        chunkMemory.reset();
        return restored;]=])
    string(REPLACE "${original}" "${checked}" adapted "${source}")
    if(adapted STREQUAL source)
        message(FATAL_ERROR "CLAP state loader changed. Review cmake/LustreClapState.cmake.")
    endif()

    # After the wrapper's own includes: it first asks JUCE for the X11 headers it needs on Linux.
    # On Windows those includes define min and max as macros.
    set(lastInclude "#include <clap-juce-extensions/clap-juce-extensions.h>\n")
    string(REPLACE "${lastInclude}" "${lastInclude}#undef min\n#undef max\n#include <limits>\n#include \"PluginProcessor.h\"\n"
           included "${adapted}")
    if(included STREQUAL adapted)
        message(FATAL_ERROR "CLAP wrapper includes changed. Review cmake/LustreClapState.cmake.")
    endif()

    set(dir "${CMAKE_CURRENT_BINARY_DIR}/LustreClap")
    set(unit "clap-juce-wrapper.cpp")
    file(GENERATE OUTPUT "${dir}/${unit}"
         CONTENT "${included}")
    if(APPLE)
        # The Objective-C++ shim includes the adjacent wrapper by filename.
        set(unit "clap-juce-mac.mm")
        configure_file("${root}/src/wrapper/${unit}" "${dir}/${unit}" COPYONLY)
    endif()
    get_target_property(units clap_juce_sources INTERFACE_SOURCES)
    if(NOT "${root}/src/wrapper/${unit}" IN_LIST units)
        message(FATAL_ERROR "CLAP wrapper translation unit missing")
    endif()
    list(REMOVE_ITEM units "${root}/src/wrapper/${unit}")
    set_property(TARGET clap_juce_sources PROPERTY INTERFACE_SOURCES "${units};${dir}/${unit}")
endfunction()
lustre_opto_clap_state_adapter()
