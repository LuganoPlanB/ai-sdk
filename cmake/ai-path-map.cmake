# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

include_guard(DIRECTORY)
set(PLANB_AI_PATH_MAP_ROOT "" CACHE PATH "Build work directory to redact from SDK artifacts")
if(NOT PLANB_AI_PATH_MAP_ROOT)
    return()
endif()

cmake_path(SET sdk_source NORMALIZE "${CMAKE_CURRENT_LIST_DIR}/..")
if(MSVC)
    cmake_path(NATIVE_PATH PLANB_AI_PATH_MAP_ROOT NORMALIZE sdk_work_native)
    cmake_path(NATIVE_PATH sdk_source NORMALIZE sdk_source_native)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:/experimental:deterministic>"
        "$<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${sdk_work_native}=/build>"
        "$<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${sdk_source_native}=.>"
        "$<$<COMPILE_LANGUAGE:CXX>:/we4530>")
    # PE debug directory entries can otherwise retain the link-time PDB path.
    add_link_options("/PDBALTPATH:%_PDB%")
else()
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX,OBJC>:-ffile-prefix-map=${PLANB_AI_PATH_MAP_ROOT}=/build>"
        "$<$<COMPILE_LANGUAGE:C,CXX,OBJC>:-ffile-prefix-map=${sdk_source}=.>")
endif()
