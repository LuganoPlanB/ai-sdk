# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(planb-ai-sdk STATIC src/models.cpp src/model_digest.cpp src/model_install.cpp
    src/llm_embed.cpp src/llm_rerank.cpp)
add_library(PlanB::AI ALIAS planb-ai-sdk)
target_compile_features(planb-ai-sdk PUBLIC cxx_std_20)
target_include_directories(planb-ai-sdk PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(planb-ai-sdk PROPERTIES EXPORT_NAME AI CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
set(PLANB_LLM_OPENSSL OFF)
find_package(Threads REQUIRED)
target_link_libraries(planb-ai-sdk PRIVATE Threads::Threads)
if(WIN32)
    target_sources(planb-ai-sdk PRIVATE src/model_http_windows.cpp)
    target_link_libraries(planb-ai-sdk PRIVATE bcrypt winhttp)
else()
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(planb-ai-sdk PRIVATE OpenSSL::Crypto)
    set(PLANB_LLM_OPENSSL ON)
endif()

set(llm_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/PlanBAI")
include(cmake/llm-cpu.cmake)
include(cmake/llm-botpsy.cmake)
install(TARGETS planb-ai-sdk EXPORT PlanBAITargets)
install(FILES include/planb/models.hpp include/planb/llm.h include/planb/llm.hpp include/planb/commands.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb")
install(FILES src/llm_internal.hpp src/models_internal.hpp
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb/detail")
install(FILES docs/model-storage.md docs/cpu-inference.md docs/command-filters.md docs/provenance.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk")
install(EXPORT PlanBAITargets NAMESPACE PlanB:: DESTINATION "${llm_package_dir}")
configure_package_config_file(cmake/PlanBAIConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfig.cmake" INSTALL_DESTINATION "${llm_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PlanBAIConfigVersion.cmake" DESTINATION "${llm_package_dir}")

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    add_executable(planb_llm_c_test tests/llm_c_api.c)
    target_compile_features(planb_llm_c_test PRIVATE c_std_11)
    target_link_libraries(planb_llm_c_test PRIVATE PlanB::AI)
    set_target_properties(planb_llm_c_test PROPERTIES C_EXTENSIONS OFF)
    add_test(NAME llm.c-api COMMAND planb_llm_c_test)
    set_tests_properties(llm.c-api PROPERTIES TIMEOUT 20)

    add_executable(planb_query_tests tests/query_commands.cpp)
    target_link_libraries(planb_query_tests PRIVATE PlanB::AI)
    set_target_properties(planb_query_tests PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(planb_query_tests PRIVATE /utf-8)
    endif()
    add_test(NAME ai.command-fallback COMMAND planb_query_tests)
    set_tests_properties(ai.command-fallback PROPERTIES TIMEOUT 20)
    if(PLANB_LLM_BOTPSY_TEST_MODEL)
        add_test(NAME ai.command-botpsy COMMAND planb_query_tests "${PLANB_LLM_BOTPSY_TEST_MODEL}")
        set_tests_properties(ai.command-botpsy PROPERTIES TIMEOUT 270)
    endif()

    add_executable(planb_model_tests tests/models.cpp)
    target_link_libraries(planb_model_tests PRIVATE PlanB::AI)
    set_target_properties(planb_model_tests PROPERTIES CXX_EXTENSIONS OFF)
    foreach(case IN ITEMS locations resolution import)
        add_test(NAME llm.model-${case} COMMAND planb_model_tests ${case})
        set_tests_properties(llm.model-${case} PROPERTIES TIMEOUT 20)
    endforeach()
    add_executable(planb_acquisition_tests tests/model_acquisition.cpp)
    target_include_directories(planb_acquisition_tests PRIVATE src)
    target_link_libraries(planb_acquisition_tests PRIVATE PlanB::AI Threads::Threads)
    if(WIN32)
        target_link_libraries(planb_acquisition_tests PRIVATE ws2_32)
    endif()
    set_target_properties(planb_acquisition_tests PROPERTIES CXX_EXTENSIONS OFF)
    foreach(case IN ITEMS acquisition offline offline-hf offline-transformers)
        add_test(NAME llm.model-${case} COMMAND planb_acquisition_tests ${case})
        set_tests_properties(llm.model-${case} PROPERTIES TIMEOUT 45
            ENVIRONMENT "HF_HUB_OFFLINE=0;TRANSFORMERS_OFFLINE=0")
    endforeach()
    set_tests_properties(llm.model-offline-hf PROPERTIES ENVIRONMENT "HF_HUB_OFFLINE=yes;TRANSFORMERS_OFFLINE=0")
    set_tests_properties(llm.model-offline-transformers PROPERTIES ENVIRONMENT "HF_HUB_OFFLINE=0;TRANSFORMERS_OFFLINE=True")
endif()
