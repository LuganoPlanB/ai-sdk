# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

add_library(planb-openvino STATIC src/openvino_runtime.cpp src/openvino_selection.cpp)
add_library(PlanB::OpenVINO ALIAS planb-openvino)
target_compile_features(planb-openvino PUBLIC cxx_std_20)
set_target_properties(planb-openvino PROPERTIES EXPORT_NAME OpenVINO CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(planb-openvino PUBLIC PlanB::Models PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
install(TARGETS planb-openvino EXPORT PlanBAITargets)
install(FILES include/planb/openvino.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/planb")

if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    add_executable(planb_openvino_tests tests/distribution/openvino.cpp)
    target_link_libraries(planb_openvino_tests PRIVATE PlanB::OpenVINO)
    set_target_properties(planb_openvino_tests PROPERTIES CXX_EXTENSIONS OFF)
    add_test(NAME openvino.selection COMMAND planb_openvino_tests selection)
    add_test(NAME openvino.cancellation COMMAND planb_openvino_tests cancellation)
    set_tests_properties(openvino.selection openvino.cancellation PROPERTIES TIMEOUT 20)
    if(WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_include_directories(planb_openvino_tests PRIVATE src)
        target_compile_definitions(planb_openvino_tests PRIVATE PLANB_TEST_OPENVINO_ORIGINS)
        add_test(NAME openvino.origins COMMAND planb_openvino_tests origins)
        set_tests_properties(openvino.origins PROPERTIES TIMEOUT 20)
    endif()
    include(cmake/openvino-genai-probe.cmake)
endif()
