# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.25)
include(cmake/version.cmake)
project(planb-ai-sdk VERSION ${PLANB_VERSION} DESCRIPTION "PlanB AI SDK" LANGUAGES C CXX)

include(cmake/ai-path-map.cmake)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
option(PLANB_AI_STATIC_MUSL "Build the SDK for fully static Linux musl consumers" OFF)
option(PLANB_AI_MODELS_ONLY "Build and install only the model storage library" OFF)

if(PLANB_AI_MODELS_ONLY AND (PLANB_LLM_ONNXRUNTIME_PACKAGE OR PLANB_LLM_LLAMA_ARCHIVE OR
        PLANB_LLM_SENTENCEPIECE_ARCHIVE OR PLANB_LLM_OPENVINO_HEADERS OR
        PLANB_WHISPER_GENAI_ROOT OR PLANB_WHISPER_CPP_ARCHIVE OR PLANB_WHISPER_JSON_ARCHIVE OR
        (PLANB_WHISPER_CPP_GPU AND NOT PLANB_WHISPER_CPP_GPU STREQUAL "none")))
    message(FATAL_ERROR "The model-only profile cannot include inference providers")
endif()
if(PLANB_AI_STATIC_MUSL)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
        OUTPUT_VARIABLE planb_ai_target OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT planb_ai_target MATCHES "-linux-musl$")
        message(FATAL_ERROR "PLANB_AI_STATIC_MUSL requires a Linux musl compiler")
    endif()
    if(PLANB_LLM_ONNXRUNTIME_PACKAGE OR PLANB_LLM_SENTENCEPIECE_ARCHIVE OR PLANB_LLM_LLAMA_ARCHIVE OR
            PLANB_LLM_OPENVINO_HEADERS OR PLANB_WHISPER_GENAI_ROOT)
        message(FATAL_ERROR "The static musl profile supports Models, query fallback and CPU whisper.cpp")
    endif()
    set(OPENSSL_USE_STATIC_LIBS TRUE)
endif()

include(cmake/models.cmake)
if(NOT PLANB_AI_MODELS_ONLY)
    if(WIN32 OR (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT PLANB_AI_STATIC_MUSL))
        include(cmake/openvino.cmake)
    endif()
    include(cmake/onnx.cmake)
    include(cmake/llm.cmake)
    include(cmake/whisper.cmake)
endif()

set(planb_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/PlanBAI")
install(EXPORT PlanBAITargets NAMESPACE PlanB:: DESTINATION "${planb_package_dir}")
configure_package_config_file(cmake/PlanBAIConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfig.cmake" INSTALL_DESTINATION "${planb_package_dir}"
    PATH_VARS CMAKE_INSTALL_BINDIR CMAKE_INSTALL_LIBDIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfigVersion.cmake" DESTINATION "${planb_package_dir}")
install(FILES LICENSE NOTICE docs/provenance.md DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk")

if(NOT PLANB_AI_MODELS_ONLY)
    include(cmake/ai-package.cmake)
endif()

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    configure_file(tests/installed.cmake.in tests/installed.cmake @ONLY)
    add_test(NAME ai.installed-consumer COMMAND "${CMAKE_COMMAND}"
        "-Dconfig=$<CONFIG>" -P "${CMAKE_CURRENT_BINARY_DIR}/tests/installed.cmake")
    set_tests_properties(ai.installed-consumer PROPERTIES TIMEOUT 150)
    if(PLANB_LLM_BOTPSY_TEST_MODEL)
        set_tests_properties(ai.installed-consumer PROPERTIES TIMEOUT 450)
    endif()
endif()
