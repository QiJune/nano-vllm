# Examples

# Simple example showing basic usage
add_executable(example example.cpp)
target_link_libraries(example PRIVATE nanovllm ${TORCH_LIBRARIES})

# Benchmark for performance testing
add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark PRIVATE nanovllm ${TORCH_LIBRARIES})

# SafeTensors inference test
add_executable(test_safetensors_inference test_safetensors_inference.cpp)
target_link_libraries(test_safetensors_inference PRIVATE nanovllm ${TORCH_LIBRARIES})

# Qwen macOS demo with full generation
add_executable(qwen_macos_demo qwen_macos_demo.cpp)
target_link_libraries(qwen_macos_demo PRIVATE nanovllm ${TORCH_LIBRARIES})

# Tokenizer test
add_executable(test_tokenizer_example test_tokenizer_example.cpp)
target_link_libraries(test_tokenizer_example PRIVATE nanovllm ${TORCH_LIBRARIES})

# macOS-specific benchmark
add_executable(macos_benchmark macos_benchmark.cpp)
target_link_libraries(macos_benchmark PRIVATE nanovllm ${TORCH_LIBRARIES})

install(TARGETS example benchmark test_safetensors_inference qwen_macos_demo test_tokenizer_example macos_benchmark
    RUNTIME DESTINATION bin
)
