# Third-party dependencies

# xxhash - Fast hash algorithm for prefix caching
# Can be installed via: apt-get install libxxhash-dev (Linux) or brew install xxhash (macOS)
# Or built from source: https://github.com/Cyan4973/xxHash
find_library(XXHASH_LIBRARY xxhash)
find_path(XXHASH_INCLUDE_DIR xxhash.h)

if(XXHASH_LIBRARY AND XXHASH_INCLUDE_DIR)
    message(STATUS "Found xxhash: ${XXHASH_LIBRARY}")
    add_library(xxhash INTERFACE)
    target_link_libraries(xxhash INTERFACE ${XXHASH_LIBRARY})
    target_include_directories(xxhash INTERFACE ${XXHASH_INCLUDE_DIR})
else()
    message(FATAL_ERROR "xxhash not found. Please install: brew install xxhash (macOS) or apt-get install libxxhash-dev (Linux)")
endif()

# tokenizers-cpp - HuggingFace tokenizers binding
add_subdirectory(tokenizers-cpp EXCLUDE_FROM_ALL)

# nlohmann_json - JSON parsing for configuration
# Header-only library, can be downloaded from: https://github.com/nlohmann/json

# First try to find the header file directly (works with brew install)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
    PATHS
    /usr/include
    /usr/local/include
    /opt/homebrew/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(NLOHMANN_JSON_INCLUDE_DIR)
    message(STATUS "Found nlohmann_json: ${NLOHMANN_JSON_INCLUDE_DIR}")
    add_library(nlohmann_json INTERFACE)
    add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
    target_include_directories(nlohmann_json INTERFACE ${NLOHMANN_JSON_INCLUDE_DIR})
else()
    # Try find_package as fallback
    find_package(nlohmann_json QUIET)
    if(nlohmann_json_FOUND)
        message(STATUS "Found nlohmann_json package")
    else()
        message(STATUS "nlohmann_json not found. Downloading single header...")
        file(DOWNLOAD
            "https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/nlohmann/json.hpp"
            SHOW_PROGRESS
        )
        add_library(nlohmann_json INTERFACE)
        add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
        target_include_directories(nlohmann_json INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()
