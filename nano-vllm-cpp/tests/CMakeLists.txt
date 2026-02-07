# Tests

# Find or download Google Test
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
FetchContent_MakeAvailable(googletest)

# Helper function to add tests
function(add_nanovllm_test test_name)
    add_executable(${test_name} ${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE
        nanovllm
        ${TORCH_LIBRARIES}
        gtest
        gtest_main
    )
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

# Unit tests
add_nanovllm_test(test_block_manager)
add_nanovllm_test(test_scheduler)

# Integration tests
add_nanovllm_test(test_end_to_end)
