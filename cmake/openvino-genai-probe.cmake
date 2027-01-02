# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

set(PLANB_TEST_OPENVINO_GENAI_ARCHIVE "" CACHE FILEPATH "Pinned OpenVINO GenAI archive for the isolated model-free probe")
if(NOT PLANB_TEST_OPENVINO_GENAI_ARCHIVE)
    return()
endif()

function(planb_add_genai_probe archive)
    if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
        set(arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
    else()
        set(arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    string(TOLOWER "${arch}" arch)
    if(NOT arch MATCHES "^(x64|x86_64|amd64)$")
        message(FATAL_ERROR "The pinned GenAI probe requires x64")
    endif()
    set(runtime_version 2026.5.1)
    set(genai_version 2026.5.1.0)
    if(WIN32)
        set(archive_sha256 2b256746069443dacf4e90437ee824a6f0ae2a0ff691fefdda20f4df23aa3b64)
        set(name openvino_genai_windows_${genai_version}_x86_64)
        set(modules runtime/bin/intel64/Release)
        set(tbb runtime/3rdparty/tbb/bin)
        set(core "${modules}/openvino.dll")
        set(tokenizers "${modules}/openvino_tokenizers.dll")
        set(suffix "\\.dll$")
        set(tbb_version 2021.13.3)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(archive_sha256 82448ac2dd1f89af7e69eb53885ef176ca3aae59e2c23d875fa23271116577b3)
        set(name openvino_genai_ubuntu24_${genai_version}_x86_64)
        set(modules runtime/lib/intel64)
        set(tbb runtime/3rdparty/tbb/lib)
        set(core "${modules}/libopenvino.so.${runtime_version}")
        set(tokenizers "${modules}/libopenvino_tokenizers.so")
        set(suffix "\\.so(\\.[0-9.]+)?$")
        set(tbb_version 2021.13.1)
    else()
        message(FATAL_ERROR "The pinned GenAI probe supports Windows and Linux")
    endif()
    file(SHA256 "${archive}" actual_sha256)
    if(NOT actual_sha256 STREQUAL archive_sha256)
        message(FATAL_ERROR "GenAI archive failed its pinned SHA-256 verification")
    endif()
    set(vendor "${CMAKE_CURRENT_BINARY_DIR}/vendor/genai-${archive_sha256}")
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${vendor}")
    set(root "${vendor}/${name}")
    file(GLOB files RELATIVE "${root}" "${root}/${modules}/*" "${root}/${tbb}/*")
    set(pins)
    foreach(file IN LISTS files)
        if(file MATCHES "${suffix}" AND NOT file MATCHES "_debug\\.dll$" AND
           NOT IS_SYMLINK "${root}/${file}" AND NOT IS_DIRECTORY "${root}/${file}")
            file(SHA256 "${root}/${file}" digest)
            file(SIZE "${root}/${file}" size)
            string(APPEND pins "    {\"${file}\", ${size}, \"${digest}\"},\n")
        endif()
    endforeach()
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/genai_probe_pins.hpp" CONTENT [=[
#pragma once
inline constexpr char probe_root[] = R"(@root@)";
inline constexpr char probe_core[] = "@core@";
inline constexpr char probe_tokenizers[] = "@tokenizers@";
inline constexpr char probe_runtime_version[] = "@runtime_version@";
inline constexpr char probe_genai_version[] = "@genai_version@";
inline const planb::llm::ModelFile probe_pins[] = {
@pins@};
]=] @ONLY NEWLINE_STYLE UNIX)

    set(OpenVINO_DIR "${root}/runtime/cmake")
    set(OpenVINOGenAI_DIR "${root}/runtime/cmake")
    set(TBB_DIR "${root}/runtime/3rdparty/tbb/lib/cmake/TBB")
    find_package(TBB ${tbb_version} EXACT CONFIG REQUIRED COMPONENTS tbb
        PATHS "${TBB_DIR}" NO_DEFAULT_PATH)
    find_package(OpenVINO ${runtime_version} EXACT CONFIG REQUIRED COMPONENTS Runtime
        PATHS "${root}/runtime/cmake" NO_DEFAULT_PATH)
    find_package(OpenVINOGenAI ${genai_version} EXACT CONFIG REQUIRED
        PATHS "${root}/runtime/cmake" NO_DEFAULT_PATH)
    add_executable(planb_genai_probe tests/openvino_genai.cpp)
    target_include_directories(planb_genai_probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(planb_genai_probe PRIVATE PlanB::OpenVINO openvino::genai openvino::runtime TBB::tbb)
    set_target_properties(planb_genai_probe PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME openvino.genai-isolated-probe COMMAND planb_genai_probe CONFIGURATIONS Release)
    if(WIN32)
        set_property(TEST openvino.genai-isolated-probe PROPERTY ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:${root}/${tbb}" "PATH=path_list_prepend:${root}/${modules}")
    else()
        set_property(TEST openvino.genai-isolated-probe PROPERTY ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:${root}/${tbb}" "LD_LIBRARY_PATH=path_list_prepend:${root}/${modules}")
    endif()
    set_tests_properties(openvino.genai-isolated-probe PROPERTIES TIMEOUT 45)
endfunction()

planb_add_genai_probe("${PLANB_TEST_OPENVINO_GENAI_ARCHIVE}")
