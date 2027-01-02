# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(planb-models STATIC src/models.cpp src/model_digest.cpp src/model_install.cpp src/model_http.cpp)
add_library(PlanB::Models ALIAS planb-models)
target_compile_features(planb-models PUBLIC cxx_std_20)
target_include_directories(planb-models PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(planb-models PROPERTIES EXPORT_NAME Models CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
find_package(Threads REQUIRED)
target_link_libraries(planb-models PRIVATE Threads::Threads)
set(PLANB_MODELS_OPENSSL OFF)
if(WIN32)
    target_link_libraries(planb-models PRIVATE bcrypt)
else()
    find_package(OpenSSL REQUIRED COMPONENTS Crypto SSL)
    target_link_libraries(planb-models PRIVATE OpenSSL::Crypto)
    set(PLANB_MODELS_OPENSSL ON)
endif()

include(cmake/model-transfer.cmake)

install(TARGETS planb-models EXPORT PlanBAITargets)
install(FILES include/planb/models.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb")
install(FILES src/models_internal.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb/detail")
install(FILES docs/model-storage.md DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk")

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    add_executable(planb_model_tests tests/models.cpp)
    target_link_libraries(planb_model_tests PRIVATE PlanB::Models)
    set_target_properties(planb_model_tests PROPERTIES CXX_EXTENSIONS OFF)
    foreach(case IN ITEMS locations resolution legacy-exports import siblings)
        add_test(NAME llm.model-${case} COMMAND planb_model_tests ${case})
        set_tests_properties(llm.model-${case} PROPERTIES TIMEOUT 20)
    endforeach()
    add_test(NAME llm.model-registry-processes COMMAND "${CMAKE_COMMAND}"
        "-Dclient=$<TARGET_FILE:planb_model_tests>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/model_registry_process.cmake")
    set_tests_properties(llm.model-registry-processes PROPERTIES TIMEOUT 65)
    add_executable(planb_acquisition_tests tests/model_acquisition.cpp)
    target_include_directories(planb_acquisition_tests PRIVATE src)
    target_link_libraries(planb_acquisition_tests PRIVATE PlanB::Models Threads::Threads)
    if(WIN32)
        target_link_libraries(planb_acquisition_tests PRIVATE ws2_32)
    endif()
    set_target_properties(planb_acquisition_tests PROPERTIES CXX_EXTENSIONS OFF)
    foreach(case IN ITEMS acquisition offline offline-hf offline-transformers environment-token
            hub-resume hub-redirects hub-failures hub-legacy-lock hub-exports hub-cancellation)
        add_test(NAME llm.model-${case} COMMAND planb_acquisition_tests ${case})
        set_tests_properties(llm.model-${case} PROPERTIES TIMEOUT 45
            ENVIRONMENT "HF_HUB_OFFLINE=0;TRANSFORMERS_OFFLINE=0;HF_TOKEN=;HUGGINGFACE_HUB_TOKEN=")
    endforeach()
    set_property(TEST llm.model-offline-hf PROPERTY ENVIRONMENT_MODIFICATION "HF_HUB_OFFLINE=set:yes")
    set_property(TEST llm.model-offline-transformers PROPERTY ENVIRONMENT_MODIFICATION "TRANSFORMERS_OFFLINE=set:True")
endif()
