# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(planb-ai-sdk STATIC src/llm_embed.cpp src/llm_rerank.cpp)
add_library(PlanB::AI ALIAS planb-ai-sdk)
add_library(PlanB::LLM ALIAS planb-ai-sdk)
target_compile_features(planb-ai-sdk PUBLIC cxx_std_20)
target_include_directories(planb-ai-sdk PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(planb-ai-sdk PROPERTIES EXPORT_NAME AI CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(planb-ai-sdk PUBLIC PlanB::Models PRIVATE Threads::Threads)

include(cmake/llm-cpu.cmake)
include(cmake/llm-botpsy.cmake)
install(TARGETS planb-ai-sdk EXPORT PlanBAITargets)
install(FILES include/planb/llm.h include/planb/llm.hpp include/planb/commands.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb")
install(FILES src/llm_internal.hpp
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb/detail")
install(FILES docs/cpu-inference.md docs/command-filters.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk")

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
endif()
