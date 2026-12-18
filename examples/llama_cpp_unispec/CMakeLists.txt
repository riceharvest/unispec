cmake_minimum_required(VERSION 3.18)
project(unispec_llama_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_BUILD_DIR "" CACHE PATH "Path to llama.cpp build directory")
set(UNISPEC_ROOT "" CACHE PATH "Path to unispec repo root")

add_executable(unispec_llama_runner unispec_llama_runner.cpp)
target_include_directories(unispec_llama_runner PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${UNISPEC_ROOT}/crates/unispec-core/include"
)
target_link_directories(unispec_llama_runner PRIVATE
    "${LLAMA_BUILD_DIR}/bin"
    "${LLAMA_BUILD_DIR}/src"
    "${LLAMA_BUILD_DIR}/ggml/src"
    "${UNISPEC_ROOT}/target/release"
)
target_link_libraries(unispec_llama_runner PRIVATE
    llama
    ggml
    ggml-base
    unispec_core
)
foreach(_ggml_opt ggml-cpu ggml-vulkan ggml-cuda)
    find_library(_found_${_ggml_opt} NAMES ${_ggml_opt}
        PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/ggml/src" NO_DEFAULT_PATH)
    if(_found_${_ggml_opt})
        target_link_libraries(unispec_llama_runner PRIVATE "${_found_${_ggml_opt}}")
    endif()
endforeach()
if(UNIX AND NOT APPLE)
    target_link_libraries(unispec_llama_runner PRIVATE pthread dl m)
endif()
set_target_properties(unispec_llama_runner PROPERTIES
    BUILD_RPATH "${LLAMA_BUILD_DIR}/bin:${LLAMA_BUILD_DIR}/src:${LLAMA_BUILD_DIR}/ggml/src:${UNISPEC_ROOT}/target/release"
)
