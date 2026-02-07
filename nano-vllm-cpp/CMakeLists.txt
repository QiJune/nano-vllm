cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(nanovllm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Detect platform
if(APPLE)
    set(MACOS TRUE)
    message(STATUS "Building for macOS")
else()
    set(MACOS FALSE)
endif()

# Options
option(USE_FLASH_ATTN "Use Flash Attention" ON)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_EXAMPLES "Build examples" ON)

# Find dependencies
find_package(Torch REQUIRED)

# Make CUDA optional
set(CUDA_AVAILABLE FALSE)
if(NOT MACOS)
    enable_language(CUDA)
    find_package(CUDAToolkit)
    if(CUDAToolkit_FOUND)
        set(CUDA_AVAILABLE TRUE)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        add_compile_definitions(CUDA_AVAILABLE)
        message(STATUS "CUDA support enabled")

        # CUDA architectures (adjust based on target GPU)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
    else()
        message(STATUS "CUDA not found, building CPU-only version")
    endif()
else()
    message(STATUS "CUDA not available on macOS, building CPU/Metal version")
endif()

# Set C++ flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")

# Add third-party dependencies
add_subdirectory(third_party)

# Source files
file(GLOB NANOVLLM_TOP_SOURCES nanovllm/*.cc)
file(GLOB_RECURSE NANOVLLM_SUB_SOURCES
    nanovllm/engine/*.cc
    nanovllm/layers/*.cc
    nanovllm/models/*.cc
    nanovllm/utils/*.cc
    nanovllm/kernels/*.cc
)
set(NANOVLLM_SOURCES ${NANOVLLM_TOP_SOURCES} ${NANOVLLM_SUB_SOURCES})

# Conditional CUDA sources
if(CUDA_AVAILABLE)
    file(GLOB_RECURSE NANOVLLM_CUDA_SOURCES
        nanovllm/kernels/*.cu
    )
else()
    set(NANOVLLM_CUDA_SOURCES "")
endif()

# Main library
add_library(nanovllm SHARED
    ${NANOVLLM_SOURCES}
    ${NANOVLLM_CUDA_SOURCES}
)

target_include_directories(nanovllm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORCH_INCLUDE_DIRS}
)

# Conditional CUDA includes
if(CUDA_AVAILABLE)
    target_include_directories(nanovllm PUBLIC
        ${CUDAToolkit_INCLUDE_DIRS}
    )
endif()

target_link_libraries(nanovllm PUBLIC
    ${TORCH_LIBRARIES}
    xxhash
    nlohmann_json::nlohmann_json
    tokenizers_cpp
)

# Conditional CUDA linking
if(CUDA_AVAILABLE)
    target_link_libraries(nanovllm PUBLIC
        CUDA::cudart
        CUDA::cuda_driver
    )
endif()

# NCCL support (only for CUDA)
if(CUDA_AVAILABLE)
    find_library(NCCL_LIBRARY nccl HINTS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64)
    if(NCCL_LIBRARY)
        message(STATUS "Found NCCL: ${NCCL_LIBRARY}")
        target_link_libraries(nanovllm PUBLIC ${NCCL_LIBRARY})
        target_compile_definitions(nanovllm PUBLIC USE_NCCL)
    else()
        message(WARNING "NCCL not found. Multi-GPU support will be disabled.")
    endif()
else()
    message(STATUS "NCCL not available (requires CUDA)")
endif()

# Flash Attention support
if(USE_FLASH_ATTN)
    find_package(FlashAttention)
    if(FlashAttention_FOUND)
        target_link_libraries(nanovllm PUBLIC FlashAttention::FlashAttention)
        target_compile_definitions(nanovllm PUBLIC USE_FLASH_ATTN)
        message(STATUS "Flash Attention enabled")
    else()
        message(WARNING "Flash Attention not found. Will use PyTorch native attention.")
        set(USE_FLASH_ATTN OFF)
    endif()
endif()

# Set properties
set_target_properties(nanovllm PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# Conditional CUDA properties
if(CUDA_AVAILABLE)
    set_target_properties(nanovllm PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endif()

# Examples
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Installation
install(TARGETS nanovllm
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY nanovllm
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

# Print configuration summary
message(STATUS "")
message(STATUS "Configuration Summary:")
message(STATUS "  Platform: ${CMAKE_SYSTEM_NAME}")
message(STATUS "  CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")
message(STATUS "  CMAKE_CXX_COMPILER: ${CMAKE_CXX_COMPILER}")
if(CUDA_AVAILABLE)
    message(STATUS "  CMAKE_CUDA_COMPILER: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "  CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "  TORCH_LIBRARIES: ${TORCH_LIBRARIES}")
message(STATUS "  CUDA_AVAILABLE: ${CUDA_AVAILABLE}")
message(STATUS "  USE_FLASH_ATTN: ${USE_FLASH_ATTN}")
if(NCCL_LIBRARY)
    message(STATUS "  USE_NCCL: ${NCCL_LIBRARY}")
else()
    message(STATUS "  USE_NCCL: NO")
endif()
message(STATUS "  BUILD_TESTS: ${BUILD_TESTS}")
message(STATUS "  BUILD_EXAMPLES: ${BUILD_EXAMPLES}")
message(STATUS "")
