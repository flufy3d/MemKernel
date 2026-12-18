cmake_minimum_required(VERSION 3.18)
project(memkernel_cpp LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LLAMA_CPP_DIR "/mnt/d/Projects/llama.cpp" CACHE PATH "Path to local llama.cpp fork")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel" CACHE PATH "Path to built llama.cpp directory")

set(LLAMA_BIN_DIR "${LLAMA_CPP_BUILD_DIR}/bin")
find_library(LLAMA_LIB llama PATHS "${LLAMA_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS "${LLAMA_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS "${LLAMA_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
find_package(ZLIB REQUIRED)

add_library(memkernel SHARED
    src/mk_llama.cpp
    src/mk_text.cpp
    src/mk_npz.cpp
    src/mk_store.cpp
    src/mk_llm.cpp
    src/mk_ops.cpp
    src/mk_session.cpp
    src/mk_capi.cpp
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
)
target_include_directories(memkernel PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel PRIVATE
    "${LLAMA_CPP_DIR}/src"
    "${LLAMA_CPP_DIR}/vendor"
    "${LLAMA_CPP_DIR}/vendor/hash"
)
target_link_libraries(memkernel PUBLIC
    "${LLAMA_LIB}"
    "${GGML_LIB}"
    "${GGML_BASE_LIB}"
    ZLIB::ZLIB
    pthread
    dl
)
set_target_properties(memkernel PROPERTIES
    BUILD_RPATH "${LLAMA_BIN_DIR}"
    INSTALL_RPATH "$ORIGIN:${LLAMA_BIN_DIR}"
)

# Pure C11 ABI smoke & concurrency test (verifies include/memkernel.h contains zero C++ types)
add_executable(test_capi tests/test_capi.c)
target_link_libraries(test_capi PRIVATE memkernel pthread m)
target_compile_options(test_capi PRIVATE -Wall -Wextra -Werror -Wpedantic)
set_target_properties(test_capi PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}:${LLAMA_BIN_DIR}"
)

# Python nanobind module (`memkernel._native`)
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RC
)
if(NOT NB_RC EQUAL 0)
    message(FATAL_ERROR "nanobind not found for ${Python_EXECUTABLE}")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_native
    bindings/py_memkernel.cpp
)
target_include_directories(_native PRIVATE "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(_native PRIVATE memkernel)
set_target_properties(_native PROPERTIES
    BUILD_RPATH "$ORIGIN:${LLAMA_BIN_DIR}:${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH "$ORIGIN:${LLAMA_BIN_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../memkernel"
)
