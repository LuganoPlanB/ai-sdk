# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

set(whisper_cpp_revision 96ec4d9823e9d0211944172da35f9f29134af990)
file(SHA256 "${PLANB_WHISPER_CPP_ARCHIVE}" whisper_cpp_digest)
if(NOT whisper_cpp_digest STREQUAL "4d46e659151f31535b3947e322a58b0c604d3cbe93dfb284294e989a19d25ad7")
    message(FATAL_ERROR "whisper.cpp archive failed pinned SHA-256 verification")
endif()
set(whisper_cpp_vendor "${CMAKE_CURRENT_BINARY_DIR}/vendor")
file(ARCHIVE_EXTRACT INPUT "${PLANB_WHISPER_CPP_ARCHIVE}" DESTINATION "${whisper_cpp_vendor}")
set(PLANB_CPP_SOURCE "${whisper_cpp_vendor}/whisper.cpp-${whisper_cpp_revision}")
set(PLANB_CPP_GPU "${PLANB_WHISPER_CPP_GPU}")
if(PLANB_CPP_GPU STREQUAL "metal")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        message(FATAL_ERROR "whisper.cpp Metal requires macOS")
    endif()
    set(PLANB_WHISPER_HAS_METAL ON)
elseif(PLANB_CPP_GPU STREQUAL "vulkan")
    if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR MSVC) OR PLANB_AI_STATIC_MUSL)
        message(FATAL_ERROR "whisper.cpp Vulkan requires native Linux or Windows MSVC")
    endif()
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    find_package(SPIRV-Headers CONFIG REQUIRED HINTS "$ENV{VULKAN_SDK}")
    set(PLANB_WHISPER_HAS_VULKAN ON)
endif()

# The private pinned build requires an admitted GPU when explicitly selected,
# and its built-in backends never discover or load external GGML plugins.
function(planb_patch_whisper path old new)
    file(READ "${PLANB_CPP_SOURCE}/${path}" before)
    string(REPLACE "${old}" "${new}" after "${before}")
    if(before STREQUAL after)
        message(FATAL_ERROR "Missing expected whisper.cpp source context in ${path}")
    endif()
    file(WRITE "${PLANB_CPP_SOURCE}/${path}" "${after}")
endfunction()
planb_patch_whisper(src/whisper.cpp
    "if (backend_gpu) {\n        result.push_back(backend_gpu);"
    "if (!backend_gpu && params.use_gpu) {\n        return {};\n    }\n    if (backend_gpu) {\n        result.push_back(backend_gpu);")
planb_patch_whisper(ggml/src/ggml-backend-dl.h "FreeLibrary(handle);" "(void) handle;")
planb_patch_whisper(ggml/src/ggml-backend-dl.h "dlclose(handle);" "(void) handle;")
planb_patch_whisper(ggml/src/CMakeLists.txt "target_link_libraries(ggml PRIVATE dl)"
    "# PlanB's speech build uses only linked GGML backends.")
file(WRITE "${PLANB_CPP_SOURCE}/ggml/src/ggml-backend-dl.cpp" [=[
#include "ggml-backend-dl.h"
dl_handle * dl_load_library(const fs::path &) { return nullptr; }
void * dl_get_sym(dl_handle *, const char *) { return nullptr; }
const char * dl_error() { return "Dynamic GGML plugins are disabled"; }
]=])
if(WIN32 AND PLANB_WHISPER_HAS_VULKAN)
    planb_patch_whisper(ggml/src/ggml-backend-reg.cpp "#include \"ggml-vulkan.h\""
        "#include \"ggml-vulkan.h\"\nextern \"C\" bool planb_whisper_vulkan_loader() noexcept;")
    planb_patch_whisper(ggml/src/ggml-backend-reg.cpp "if (getenv(\"GGML_DISABLE_VULKAN\") == nullptr)"
        "if (getenv(\"GGML_DISABLE_VULKAN\") == nullptr && planb_whisper_vulkan_loader())")
endif()

if(PLANB_AI_STATIC_MUSL)
    set(PLANB_CPP_STATIC ON)
    add_subdirectory(cmake/whisper-cpp "${whisper_cpp_vendor}/whisper-cpp-static" EXCLUDE_FROM_ALL)
    set(PLANB_WHISPER_CPP_MODE static)
    target_link_libraries(planb-whisper PRIVATE planb-whisper-cpp-private)
    install(TARGETS planb-whisper-cpp-private whisper ggml ggml-base ggml-cpu EXPORT PlanBAITargets)
else()
    include(ExternalProject)
    set(whisper_cpp_binary "${whisper_cpp_vendor}/whisper-cpp-build")
    set(whisper_cpp_config "$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Release>")
    set(whisper_cpp_file "${CMAKE_SHARED_LIBRARY_PREFIX}planb-whisper-cpp-private${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(whisper_cpp_import "${CMAKE_IMPORT_LIBRARY_PREFIX}planb-whisper-cpp-private${CMAKE_IMPORT_LIBRARY_SUFFIX}")
    set(whisper_cpp_byproducts "${whisper_cpp_binary}/out/${whisper_cpp_config}/${whisper_cpp_file}")
    if(WIN32)
        list(APPEND whisper_cpp_byproducts "${whisper_cpp_binary}/out/${whisper_cpp_config}/${whisper_cpp_import}")
    endif()
    set(whisper_cpp_args "-DPLANB_CPP_SOURCE=${PLANB_CPP_SOURCE}" "-DPLANB_CPP_GPU=${PLANB_CPP_GPU}"
        "-DCMAKE_BUILD_TYPE=${whisper_cpp_config}"
        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DPLANB_AI_PATH_MAP_ROOT:PATH=${PLANB_AI_PATH_MAP_ROOT}"
        "-DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}"
        "-DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}")
    foreach(setting IN ITEMS CMAKE_TOOLCHAIN_FILE CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET
            CMAKE_OSX_SYSROOT CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_MAKE_PROGRAM Vulkan_ROOT
            Vulkan_INCLUDE_DIR Vulkan_LIBRARY Vulkan_GLSLC_EXECUTABLE SPIRV-Headers_DIR)
        if(DEFINED ${setting})
            string(REPLACE ";" "|" setting_value "${${setting}}")
            list(APPEND whisper_cpp_args "-D${setting}=${setting_value}")
        endif()
    endforeach()
    ExternalProject_Add(planb_whisper_cpp_build
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cmake/whisper-cpp"
        BINARY_DIR "${whisper_cpp_binary}"
        PREFIX "${whisper_cpp_binary}/project"
        CMAKE_ARGS ${whisper_cpp_args}
        LIST_SEPARATOR "|"
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config ${whisper_cpp_config} --target planb-whisper-cpp-private --parallel 2
        BUILD_ALWAYS TRUE
        BUILD_BYPRODUCTS ${whisper_cpp_byproducts}
        INSTALL_COMMAND "")
    add_library(PlanB::WhisperCppPrivate SHARED IMPORTED)
    add_dependencies(PlanB::WhisperCppPrivate planb_whisper_cpp_build)
    if(APPLE)
        # The external project has not built the dylib when CMake generates
        # its consumers. Declare its install name so CMake adds LC_RPATH.
        set(whisper_cpp_install_name "@rpath/${whisper_cpp_file}")
        set_property(TARGET PlanB::WhisperCppPrivate PROPERTY IMPORTED_SONAME "${whisper_cpp_install_name}")
    endif()
    set(whisper_cpp_configs ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
    if(NOT whisper_cpp_configs)
        set(whisper_cpp_configs "NOCONFIG")
    endif()
    foreach(config IN LISTS whisper_cpp_configs)
        string(TOUPPER "${config}" config_upper)
        if(config STREQUAL "NOCONFIG")
            set(config "Release")
        endif()
        set_property(TARGET PlanB::WhisperCppPrivate PROPERTY IMPORTED_LOCATION_${config_upper}
            "${whisper_cpp_binary}/out/${config}/${whisper_cpp_file}")
        if(WIN32)
            set_property(TARGET PlanB::WhisperCppPrivate PROPERTY IMPORTED_IMPLIB_${config_upper}
                "${whisper_cpp_binary}/out/${config}/${whisper_cpp_import}")
        endif()
    endforeach()
    set(PLANB_WHISPER_CPP_MODE shared)
    target_compile_definitions(planb-whisper PRIVATE PLANB_WHISPER_CPP_IMPORT)
    target_link_libraries(planb-whisper PRIVATE PlanB::WhisperCppPrivate)
    if(WIN32)
        install(FILES "${whisper_cpp_binary}/out/${whisper_cpp_config}/${whisper_cpp_file}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
        install(FILES "${whisper_cpp_binary}/out/${whisper_cpp_config}/${whisper_cpp_import}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    else()
        install(FILES "${whisper_cpp_binary}/out/${whisper_cpp_config}/${whisper_cpp_file}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    endif()
endif()
install(FILES "${PLANB_CPP_SOURCE}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk/whisper.cpp")
set(PLANB_WHISPER_HAS_CPP ON)
