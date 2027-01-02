# Copyright (C) 2026-2027 Denis Roio, Plan B foundation
# SPDX-License-Identifier: GPL-3.0-or-later

include(FetchContent)
set(PLANB_MODEL_CURL_VERSION 8.24.0)
set(PLANB_MODEL_CURL_SHA256 fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174)

function(planb_model_transport)
    set(BUILD_TESTING OFF)
    set(BUILD_CURL_EXE OFF)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_STATIC_LIBS ON)
    set(CURL_ENABLE_EXPORT_TARGET OFF)
    set(CURL_DISABLE_INSTALL ON)
    set(HTTP_ONLY ON)
    set(CURL_DISABLE_LDAP ON)
    set(CURL_DISABLE_LDAPS ON)
    set(CURL_USE_LIBPSL OFF)
    set(CURL_USE_LIBSSH2 OFF)
    set(CURL_USE_LIBSSH OFF)
    set(CURL_USE_GSSAPI OFF)
    set(USE_LIBIDN2 OFF)
    set(USE_NGHTTP2 OFF)
    set(USE_NGTCP2 OFF)
    set(ENABLE_THREADED_RESOLVER ON)
    foreach(dependency CURL_ZLIB CURL_BROTLI CURL_ZSTD)
        set(${dependency} OFF CACHE STRING "Exclude optional model transport compression dependencies" FORCE)
    endforeach()
    if(WIN32)
        set(CURL_USE_SCHANNEL ON)
        set(CURL_USE_OPENSSL OFF)
    else()
        set(CURL_USE_OPENSSL ON)
    endif()
    FetchContent_Declare(planb_model_curl
        URL "https://curl.se/download/curl-${PLANB_MODEL_CURL_VERSION}.tar.xz"
        URL_HASH "SHA256=${PLANB_MODEL_CURL_SHA256}")
    FetchContent_MakeAvailable(planb_model_curl)
    set_target_properties(libcurl_static PROPERTIES EXPORT_NAME ModelHTTP
        PREFIX "${CMAKE_STATIC_LIBRARY_PREFIX}" OUTPUT_NAME "planb-model-http"
        POSITION_INDEPENDENT_CODE ON)
    # Keep upstream's GNU link order aliases in the build tree. Give their
    # installed counterparts SDK names so consumers can also configure curl.
    get_target_property(curl_links libcurl_static INTERFACE_LINK_LIBRARIES)
    string(REPLACE "CURL::OpenSSL_Crypto"
        "$<BUILD_INTERFACE:CURL::OpenSSL_Crypto>$<INSTALL_INTERFACE:PlanB::ModelCryptoOrder>"
        curl_links "${curl_links}")
    string(REPLACE "CURL::win32_winsock"
        "$<BUILD_INTERFACE:CURL::win32_winsock>$<INSTALL_INTERFACE:PlanB::ModelWinsockOrder>"
        curl_links "${curl_links}")
    set_property(TARGET libcurl_static PROPERTY INTERFACE_LINK_LIBRARIES "${curl_links}")
    target_link_libraries(planb-models PRIVATE libcurl_static)
    install(TARGETS libcurl_static EXPORT PlanBAITargets)
    install(FILES "${planb_model_curl_SOURCE_DIR}/COPYING"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/planb-ai-sdk/curl" RENAME LICENSE)
endfunction()

planb_model_transport()
