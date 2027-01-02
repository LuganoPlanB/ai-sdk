# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

set(PLANB_WHISPER_GENAI_ROOT "" CACHE PATH "Verified, extracted OpenVINO GenAI 2026.5.1.0 SDK root")
set(PLANB_WHISPER_JSON_ARCHIVE "" CACHE FILEPATH "Pinned nlohmann/json 3.12.0 source archive for GenAI")
set(PLANB_WHISPER_CPP_ARCHIVE "" CACHE FILEPATH "Pinned whisper.cpp v1.9.6 source archive")
set(PLANB_WHISPER_CPP_GPU "none" CACHE STRING "whisper.cpp GPU backend: none, metal or vulkan")
set_property(CACHE PLANB_WHISPER_CPP_GPU PROPERTY STRINGS none metal vulkan)

add_library(planb-whisper STATIC src/whisper.cpp src/whisper_native.cpp)
add_library(PlanB::Whisper ALIAS planb-whisper)
target_compile_features(planb-whisper PUBLIC cxx_std_20)
target_include_directories(planb-whisper PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(planb-whisper PROPERTIES EXPORT_NAME Whisper CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
install(TARGETS planb-whisper EXPORT PlanBAITargets)
install(FILES include/planb/whisper.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb")
install(FILES docs/whisper.md DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk")

set(PLANB_WHISPER_HAS_ONNX OFF)
if(TARGET PlanB::ONNX)
    set(PLANB_WHISPER_HAS_ONNX ON)
    target_sources(planb-whisper PRIVATE src/whisper_onnx_profile.cpp
        src/whisper_onnx.cpp src/whisper_onnx_frontend.cpp)
    target_link_libraries(planb-whisper PRIVATE PlanB::ONNX)
endif()

set(PLANB_WHISPER_HAS_GENAI OFF)
set(PLANB_WHISPER_HAS_CPP OFF)
set(PLANB_WHISPER_HAS_METAL OFF)
set(PLANB_WHISPER_HAS_VULKAN OFF)
set(PLANB_WHISPER_CPP_MODE off)
if(PLANB_WHISPER_GENAI_ROOT)
    include(cmake/whisper-genai.cmake)
endif()
if(NOT PLANB_WHISPER_CPP_GPU MATCHES "^(none|metal|vulkan)$")
    message(FATAL_ERROR "PLANB_WHISPER_CPP_GPU must be none, metal or vulkan")
endif()
if(PLANB_WHISPER_CPP_ARCHIVE)
    include(cmake/whisper-cpp.cmake)
elseif(NOT PLANB_WHISPER_CPP_GPU STREQUAL "none")
    message(FATAL_ERROR "A whisper.cpp GPU mode requires the pinned whisper.cpp archive")
endif()
target_compile_definitions(planb-whisper PRIVATE
    PLANB_WHISPER_HAS_ONNX=$<BOOL:${PLANB_WHISPER_HAS_ONNX}>
    PLANB_WHISPER_HAS_GENAI=$<BOOL:${PLANB_WHISPER_HAS_GENAI}>
    PLANB_WHISPER_HAS_CPP=$<BOOL:${PLANB_WHISPER_HAS_CPP}>
    PLANB_WHISPER_HAS_METAL=$<BOOL:${PLANB_WHISPER_HAS_METAL}>
    PLANB_WHISPER_HAS_VULKAN=$<BOOL:${PLANB_WHISPER_HAS_VULKAN}>)

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    set(whisper_native_model_free_tests
        whisper.windows whisper.malformed whisper.cancellation whisper.lifecycle whisper.native-linkage)
    add_executable(planb_whisper_onnx_profile_tests tests/whisper_onnx_profile.cpp)
    target_include_directories(planb_whisper_onnx_profile_tests PRIVATE src)
    set_target_properties(planb_whisper_onnx_profile_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(TARGET PlanB::ONNX)
        target_link_libraries(planb_whisper_onnx_profile_tests PRIVATE PlanB::Whisper PlanB::Models)
        add_executable(planb_whisper_onnx_tests tests/whisper_onnx.cpp)
        target_include_directories(planb_whisper_onnx_tests PRIVATE src)
        target_link_libraries(planb_whisper_onnx_tests PRIVATE PlanB::Whisper PlanB::ONNX)
        set_target_properties(planb_whisper_onnx_tests PROPERTIES CXX_EXTENSIONS OFF)
        foreach(case IN ITEMS turbo tiny limit silence malformed fallback cancellation frontend)
            add_test(NAME whisper.onnx-${case} COMMAND "${CMAKE_COMMAND}"
                "-Dclient=$<TARGET_FILE:planb_whisper_onnx_tests>" "-Druntime=${ort_runtime}"
                "-Dcase=${case}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/distribution/onnx.cmake")
            set_tests_properties(whisper.onnx-${case} PROPERTIES TIMEOUT 60
                ENVIRONMENT "HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
            list(APPEND whisper_native_model_free_tests whisper.onnx-${case})
        endforeach()
    else()
        target_sources(planb_whisper_onnx_profile_tests PRIVATE src/whisper_onnx_profile.cpp)
        target_link_libraries(planb_whisper_onnx_profile_tests PRIVATE PlanB::Models)
    endif()
    foreach(case IN ITEMS profiles layout family shards revisions offline)
        add_test(NAME whisper.onnx-export-${case} COMMAND planb_whisper_onnx_profile_tests ${case})
        set_tests_properties(whisper.onnx-export-${case} PROPERTIES TIMEOUT 20
            ENVIRONMENT "HF_HUB_OFFLINE=1;TRANSFORMERS_OFFLINE=1")
    endforeach()
    add_executable(planb_whisper_tests tests/whisper.cpp)
    target_link_libraries(planb_whisper_tests PRIVATE PlanB::Whisper)
    set_target_properties(planb_whisper_tests PROPERTIES CXX_EXTENSIONS OFF)
    foreach(case IN ITEMS windows malformed cancellation lifecycle)
        add_test(NAME whisper.${case} COMMAND planb_whisper_tests ${case})
        set_tests_properties(whisper.${case} PROPERTIES TIMEOUT 20)
    endforeach()
    add_executable(planb_whisper_linkage tests/whisper_linkage.cpp)
    target_link_libraries(planb_whisper_linkage PRIVATE PlanB::Whisper PlanB::LLM)
    set_target_properties(planb_whisper_linkage PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME whisper.native-linkage COMMAND planb_whisper_linkage
        "${PLANB_WHISPER_HAS_GENAI}" "${PLANB_WHISPER_HAS_CPP}"
        "${PLANB_WHISPER_HAS_METAL}" "${PLANB_WHISPER_HAS_VULKAN}" "${PLANB_WHISPER_HAS_ONNX}")
    set_tests_properties(whisper.native-linkage PROPERTIES TIMEOUT 20)
    if(PLANB_WHISPER_HAS_GENAI)
        add_executable(planb_whisper_genai_tests tests/whisper_openvino.cpp)
        target_include_directories(planb_whisper_genai_tests PRIVATE src)
        target_link_libraries(planb_whisper_genai_tests PRIVATE PlanB::Whisper)
        set_target_properties(planb_whisper_genai_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME whisper.openvino-contract COMMAND planb_whisper_genai_tests
            "${CMAKE_CURRENT_BINARY_DIR}/Testing/genai-contract-fixture")
        set_tests_properties(whisper.openvino-contract PROPERTIES TIMEOUT 20)
        list(APPEND whisper_native_model_free_tests whisper.openvino-contract)
    endif()
    if(PLANB_WHISPER_HAS_CPP)
        add_executable(planb_whisper_cpp_tests tests/whisper_cpp.cpp src/whisper_cpp.cpp)
        target_include_directories(planb_whisper_cpp_tests PRIVATE src
            "${PLANB_CPP_SOURCE}/include" "${PLANB_CPP_SOURCE}/ggml/include")
        target_link_libraries(planb_whisper_cpp_tests PRIVATE PlanB::Whisper)
        target_compile_definitions(planb_whisper_cpp_tests PRIVATE PLANB_WHISPER_HAS_VULKAN=0)
        set_target_properties(planb_whisper_cpp_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME whisper.cpp-native-contract COMMAND planb_whisper_cpp_tests
            "${CMAKE_CURRENT_BINARY_DIR}/Testing/whisper-cpp-model.fixture")
        set_tests_properties(whisper.cpp-native-contract PROPERTIES TIMEOUT 20)
        list(APPEND whisper_native_model_free_tests whisper.cpp-native-contract)
    endif()
    if(WIN32)
        if(PLANB_WHISPER_CPP_MODE STREQUAL "shared")
            foreach(test IN LISTS whisper_native_model_free_tests)
                set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                    "PATH=path_list_prepend:$<TARGET_FILE_DIR:PlanB::WhisperCppPrivate>")
            endforeach()
        endif()
        if(PLANB_WHISPER_HAS_GENAI)
            foreach(test IN LISTS whisper_native_model_free_tests)
                set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                    "PATH=path_list_prepend:${whisper_tbb_modules}"
                    "PATH=path_list_prepend:${whisper_genai_modules}")
            endforeach()
        endif()
    elseif(PLANB_WHISPER_HAS_GENAI)
        foreach(test IN LISTS whisper_native_model_free_tests)
            set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION
                "LD_LIBRARY_PATH=path_list_prepend:${whisper_tbb_modules}"
                "LD_LIBRARY_PATH=path_list_prepend:${whisper_genai_modules}")
        endforeach()
    endif()
endif()
