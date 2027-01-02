# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.25)
project(planb-whisper-cpp-private LANGUAGES C CXX)
if(PLANB_CPP_GPU STREQUAL "metal")
    enable_language(OBJC ASM)
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../ai-path-map.cmake")

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS OFF)
foreach(option IN ITEMS WHISPER_BUILD_TESTS WHISPER_BUILD_EXAMPLES WHISPER_BUILD_SERVER
        WHISPER_USE_SYSTEM_GGML WHISPER_USE_SYSTEM_LLAMA WHISPER_CURL WHISPER_SDL2
        WHISPER_COREML WHISPER_OPENVINO WHISPER_VITISAI WHISPER_MKL
        GGML_BUILD_TESTS GGML_BUILD_EXAMPLES GGML_NATIVE GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS
        GGML_OPENMP GGML_OPENMP_FETCH GGML_ACCELERATE GGML_BLAS GGML_LLAMAFILE
        GGML_CPU_HBM GGML_CPU_KLEIDIAI GGML_SSE42 GGML_AVX GGML_AVX_VNNI
        GGML_AVX2 GGML_BMI2 GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
        GGML_AVX512_BF16 GGML_FMA GGML_F16C GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16
        GGML_CUDA GGML_MUSA GGML_HIP GGML_VULKAN GGML_WEBGPU GGML_ZDNN GGML_VIRTGPU
        GGML_METAL GGML_RPC GGML_SYCL GGML_OPENVINO GGML_OPENCL GGML_HEXAGON GGML_ZENDNN
        GGML_CANN GGML_ET)
    set(${option} OFF)
endforeach()
set(GGML_CPU ON)
set(GGML_CPU_ARM_ARCH "")
set(GGML_BACKEND_DIR "")
if(PLANB_CPP_GPU STREQUAL "metal")
    set(GGML_METAL ON)
    set(GGML_METAL_EMBED_LIBRARY ON)
    set(GGML_ACCELERATE ON)
elseif(PLANB_CPP_GPU STREQUAL "vulkan")
    set(GGML_VULKAN ON)
endif()

add_subdirectory("${PLANB_CPP_SOURCE}" vendor EXCLUDE_FROM_ALL)
if(PLANB_CPP_STATIC)
    add_library(planb-whisper-cpp-private STATIC ../../src/whisper_cpp.cpp)
    set_property(TARGET whisper PROPERTY INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${PLANB_CPP_SOURCE}/include>")
    foreach(dependency IN ITEMS whisper ggml ggml-base ggml-cpu)
        set_target_properties(${dependency} PROPERTIES
            EXPORT_NAME "WhisperCpp-${dependency}" OUTPUT_NAME "planb-speech-${dependency}" PUBLIC_HEADER "")
    endforeach()
    set_target_properties(planb-whisper-cpp-private PROPERTIES EXPORT_NAME WhisperCppPrivate)
else()
    add_library(planb-whisper-cpp-private SHARED ../../src/whisper_cpp.cpp)
    target_compile_definitions(planb-whisper-cpp-private PRIVATE PLANB_WHISPER_CPP_SHARED)
    set_target_properties(planb-whisper-cpp-private PROPERTIES
        INSTALL_NAME_DIR "@rpath"
        BUILD_WITH_INSTALL_NAME_DIR ON
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/out/$<CONFIG>"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/out/$<CONFIG>"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/out/$<CONFIG>")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(planb-whisper-cpp-private PRIVATE "LINKER:--exclude-libs,ALL")
    elseif(APPLE)
        # GGML's embedded assembly also defines globals. Export only the bridge factory.
        set(exports "${CMAKE_CURRENT_BINARY_DIR}/bridge.exports")
        file(WRITE "${exports}" "__ZN5planb7whisper6detail16make_whisper_cppE*\n")
        target_link_options(planb-whisper-cpp-private PRIVATE "LINKER:-exported_symbols_list,${exports}")
        set_property(TARGET planb-whisper-cpp-private APPEND PROPERTY LINK_DEPENDS "${exports}")
    elseif(MSVC AND GGML_VULKAN)
        target_link_options(planb-whisper-cpp-private PRIVATE /DELAYLOAD:vulkan-1.dll)
        target_link_libraries(planb-whisper-cpp-private PRIVATE delayimp)
    endif()
endif()
target_include_directories(planb-whisper-cpp-private PRIVATE ../../include)
target_compile_features(planb-whisper-cpp-private PRIVATE cxx_std_20)
set_target_properties(planb-whisper-cpp-private PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(planb-whisper-cpp-private PRIVATE PLANB_WHISPER_HAS_VULKAN=$<BOOL:${GGML_VULKAN}>)
target_link_libraries(planb-whisper-cpp-private PRIVATE whisper)
