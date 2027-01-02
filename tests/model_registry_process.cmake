# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

foreach(order IN ITEMS turbo-first tiny-first)
    string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef serial)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/registry-process-${serial}")
    file(MAKE_DIRECTORY "${root}/inputs")
    file(WRITE "${root}/inputs/weights.gguf" "abc")
    file(WRITE "${root}/inputs/tiny.bin" "hello")
    execute_process(COMMAND "${client}" registry-interrupt "${order}"
        WORKING_DIRECTORY "${root}" RESULT_VARIABLE interrupted TIMEOUT 10)
    if(NOT interrupted STREQUAL "42")
        file(REMOVE_RECURSE "${root}")
        message(FATAL_ERROR "${order}: interrupted writer returned ${interrupted}")
    endif()

    # CMake starts all pipeline members concurrently as independent processes.
    # The fixture uses marker files because the writers and reader exchange no stream data.
    execute_process(
        COMMAND "${client}" registry-first "${order}"
        COMMAND "${client}" registry-second "${order}"
        COMMAND "${client}" registry-reader "${order}"
        WORKING_DIRECTORY "${root}" RESULTS_VARIABLE settled TIMEOUT 20)
    file(REMOVE_RECURSE "${root}")
    if(NOT settled STREQUAL "0;0;0")
        message(FATAL_ERROR "${order}: first writer, second writer and reader returned ${settled}")
    endif()
    message(STATUS "${order}: interrupted writer returned 42; concurrent processes returned ${settled}")
endforeach()
