# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef serial)
set(root "${CMAKE_CURRENT_BINARY_DIR}/onnx-${case}-${serial}")
execute_process(COMMAND "${client}" generate "${root}" COMMAND_ERROR_IS_FATAL ANY)
file(GLOB_RECURSE fixtures LIST_DIRECTORIES FALSE "${root}/model/*")
foreach(fixture IN LISTS fixtures)
    file(SHA256 "${fixture}" digest)
    file(WRITE "${fixture}.sha256" "${digest}\n")
endforeach()
execute_process(COMMAND "${client}" "${case}" "${runtime}" "${root}" RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
    message(FATAL_ERROR "ONNX ${case} fixture failed (${status}). Fixture retained at ${root}")
endif()
file(REMOVE_RECURSE "${root}")
