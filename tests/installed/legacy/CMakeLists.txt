# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

# Preserve the original Search lookup and forbid implicit speech discovery.
set(CMAKE_DISABLE_FIND_PACKAGE_TBB TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_OpenVINO TRUE)
set(CMAKE_DISABLE_FIND_PACKAGE_OpenVINOGenAI TRUE)
find_package(PlanBAI ${PLANB_PACKAGE_VERSION} EXACT CONFIG REQUIRED
    PATHS "${PLANB_TEST_PREFIX}" NO_DEFAULT_PATH)
add_executable(installed_legacy_ai ../../llm_c_api.c)
target_link_libraries(installed_legacy_ai PRIVATE PlanB::AI)
add_test(NAME ai.installed-legacy-ai COMMAND installed_legacy_ai)

find_package(PlanBAI ${PLANB_PACKAGE_VERSION} EXACT CONFIG REQUIRED COMPONENTS LLM
    PATHS "${PLANB_TEST_PREFIX}" NO_DEFAULT_PATH)
add_executable(installed_llm ../../llm_c_api.c)
target_link_libraries(installed_llm PRIVATE PlanB::LLM)
add_test(NAME ai.installed-llm COMMAND installed_llm)
foreach(client IN ITEMS installed_legacy_ai installed_llm)
    target_compile_features(${client} PRIVATE c_std_11)
    set_target_properties(${client} PROPERTIES C_EXTENSIONS OFF)
endforeach()
if(PlanBAI_Whisper_GenAI STREQUAL "ON")
    find_package(PlanBAI ${PLANB_PACKAGE_VERSION} EXACT CONFIG REQUIRED COMPONENTS LLM
        OPTIONAL_COMPONENTS Whisper PATHS "${PLANB_TEST_PREFIX}" NO_DEFAULT_PATH)
    if(PlanBAI_Whisper_FOUND)
        message(FATAL_ERROR "The GenAI Whisper component requires its speech dependencies")
    endif()
endif()
