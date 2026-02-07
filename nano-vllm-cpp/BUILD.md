# Building nano-vLLM C++

Comprehensive guide for building and using nano-vLLM C++.

## Prerequisites

### Required Dependencies

1. **C++17 Compiler**
   - GCC >= 9.0
   - Clang >= 10.0
   - MSVC >= 2019

2. **CMake >= 3.18**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install cmake

   # macOS
   brew install cmake
   ```

3. **CUDA Toolkit >= 12.0** (Optional - Linux only)
   - Download from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
   - Includes cuDNN and NCCL
   - Not required for macOS builds (CPU/Metal supported)

4. **PyTorch C++ (libtorch) >= 2.4.0**

   **Linux (CUDA 12.1):**
   ```bash
   wget https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.4.0%2Bcu121.zip
   unzip libtorch-*.zip -d /opt/
   ```

   **macOS (CPU only):**
   ```bash
   wget https://download.pytorch.org/libtorch/cpu/libtorch-macos-2.4.0.zip
   unzip libtorch-*.zip -d /opt/
   ```

5. **xxhash Library**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install libxxhash-dev

   # macOS
   brew install xxhash
   ```

6. **nlohmann_json** (auto-downloaded if not found)
   ```bash
   # Ubuntu/Debian
   sudo apt-get install nlohmann-json3-dev

   # macOS
   brew install nlohmann-json
   ```

### Optional Dependencies

7. **NCCL >= 2.18** (for multi-GPU, usually bundled with CUDA)

8. **Flash Attention C++** (for optimal performance)
   ```bash
   # Build from source
   git clone https://github.com/Dao-AILab/flash-attention.git
   cd flash-attention
   # Follow build instructions
   ```

## Building

### Quick Start

**Linux with CUDA:**
```bash
cd nano-vllm-cpp
mkdir build && cd build

# Configure
cmake -DCMAKE_PREFIX_PATH=/opt/libtorch \
      -DCMAKE_BUILD_TYPE=Release \
      ..

# Build
make -j$(nproc)

# Install (optional)
sudo make install
```

**macOS (CPU/Metal):**
```bash
cd nano-vllm-cpp
mkdir build && cd build

# Configure for macOS (CUDA not required)
cmake -DCMAKE_PREFIX_PATH=/opt/libtorch \
      -DCMAKE_BUILD_TYPE=Release \
      -DUSE_FLASH_ATTN=OFF \
      ..

# Build
make -j$(sysctl -n hw.ncpu)

# Install (optional)
sudo make install
```

### CMake Options

- `-DCMAKE_PREFIX_PATH=/path/to/libtorch` - Path to libtorch installation
- `-DCMAKE_BUILD_TYPE=Release` - Build type (Release, Debug, RelWithDebInfo)
- `-DUSE_FLASH_ATTN=ON` - Enable Flash Attention (default: ON)
- `-DBUILD_TESTS=ON` - Build unit tests (default: ON)
- `-DBUILD_EXAMPLES=ON` - Build examples (default: ON)
- `-DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90"` - Target GPU architectures

### GPU Architecture Selection

Choose based on your GPU:
- **75**: Turing (RTX 20xx, T4)
- **80**: Ampere (A100, A30)
- **86**: Ampere (RTX 30xx)
- **89**: Ada Lovelace (RTX 40xx, L4, L40)
- **90**: Hopper (H100, H200)

Example for RTX 4070:
```bash
cmake -DCMAKE_CUDA_ARCHITECTURES="89" ..
```

## Running Tests

```bash
cd build

# Run all tests
ctest --output-on-failure

# Run specific test
./tests/test_block_manager
./tests/test_scheduler
```

## Running Examples

### Basic Example

```bash
./build/examples/example /path/to/model
```

Example output:
```
=== nano-vLLM C++ Example ===

Loading model from: /path/to/qwen3-0.6b
Initializing ModelRunner (rank=0)...
  Using CUDA device: 0
  Loading model...
  Model loaded successfully
  ...
Model loaded successfully!

=== Single Prompt Example ===
Generating 1 completions...
...
```

### Benchmark

```bash
./build/examples/benchmark /path/to/model \
    --batch-size 128 \
    --max-tokens 64 \
    --temperature 0.8
```

Expected output:
```
=== nano-vLLM C++ Benchmark ===

Configuration:
  Model: /path/to/qwen3-0.6b
  Batch size: 128
  Max tokens: 64
  ...

=== Benchmark Results ===
Throughput:
  Prefill: XXXX tok/s
  Decode: 1434+ tok/s
  Overall: XXXX tok/s

✓ PASSED: Decode throughput >= baseline
```

## Usage

### C++ API

```cpp
#include <nanovllm/engine/llm_engine.hpp>

int main() {
    // Create engine
    nanovllm::LLMEngine engine("/path/to/model");

    // Configure sampling
    nanovllm::SamplingParams params;
    params.max_tokens = 100;
    params.temperature = 0.8f;

    // Generate
    auto outputs = engine.generate(
        {"Hello, how are you?"},
        params
    );

    std::cout << outputs[0].text << std::endl;
    return 0;
}
```

### Linking Against nano-vLLM

**CMakeLists.txt:**
```cmake
find_package(nanovllm REQUIRED)
find_package(Torch REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app
    nanovllm
    ${TORCH_LIBRARIES}
)
```

**Compile command:**
```bash
g++ -std=c++17 main.cpp \
    -I/path/to/nanovllm/include \
    -L/path/to/nanovllm/lib \
    -lnanovllm \
    -I/opt/libtorch/include \
    -L/opt/libtorch/lib \
    -ltorch -ltorch_cuda -lc10 -lc10_cuda \
    -Wl,-rpath,/opt/libtorch/lib \
    -o my_app
```

## Troubleshooting

### Common Issues

#### 1. "libtorch not found"
```bash
# Specify libtorch path explicitly
cmake -DCMAKE_PREFIX_PATH=/opt/libtorch ..
```

#### 2. "xxhash not found"
```bash
# Install xxhash
sudo apt-get install libxxhash-dev  # Ubuntu
brew install xxhash                  # macOS
```

#### 3. "CUDA not available"
```bash
# Check CUDA installation
nvidia-smi
nvcc --version

# Set CUDA path if needed
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

#### 4. "Undefined reference to torch::..."
```bash
# Ensure using same C++ ABI as PyTorch
# PyTorch typically uses cxx11 ABI

# Force cxx11 ABI
cmake -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" ..
```

#### 5. "Out of memory during KV cache allocation"
```cpp
// Reduce memory utilization
Config config = Config::from_pretrained(model_path);
config.gpu_memory_utilization = 0.7f;  // Default is 0.9
LLMEngine engine(model_path, nullptr, &config);
```

#### 6. "Flash Attention not found"
```bash
# Build without Flash Attention (will use PyTorch SDPA fallback)
cmake -DUSE_FLASH_ATTN=OFF ..
```

#### 7. Building on macOS without CUDA
```bash
# macOS build automatically detects available backend
# Will use Metal (MPS) if available, otherwise CPU
cmake -DCMAKE_PREFIX_PATH=/opt/libtorch \
      -DUSE_FLASH_ATTN=OFF \
      ..

# Expected output:
# -- Building for macOS
# -- CUDA not available on macOS, building CPU/Metal version
# -- CUDA_AVAILABLE: FALSE
```

### Performance Issues

#### Slow Decode
- **Enable CUDA graphs**: Ensure `enforce_eager=false` (default)
- **Check GPU**: Use `nvidia-smi` to verify GPU utilization
- **Reduce batch size**: Try smaller batches if memory-limited

#### Low Throughput
- **Check CUDA architecture**: Build for your specific GPU arch
- **Profile**: Use `nsys` or `nvprof` to identify bottlenecks
  ```bash
  nsys profile ./examples/benchmark /path/to/model
  ```

## Development

### Code Style

- C++17 standard
- Follow existing naming conventions
- Document all public APIs with Doxygen comments
- Run clang-format before committing

### Adding New Models

1. Create model class in `include/nanovllm/models/`
2. Implement architecture in `src/models/`
3. Add packed modules mapping if needed
4. Update weight loader if custom loading required

### Running Valgrind

```bash
# Check for memory leaks
valgrind --leak-check=full --show-leak-kinds=all \
    ./build/examples/example /path/to/model
```

## Platform-Specific Notes

### Linux
- Tested on Ubuntu 20.04/22.04
- GCC 9+ recommended
- CUDA 12.1+ recommended

### macOS
- CPU and Metal (MPS) builds supported
- CUDA not required - automatically detects available backend
- Apple Silicon: Native arm64 libtorch recommended
- Performance: 200-400 tok/s on M1/M2 with Metal, 50-150 tok/s on CPU
- CUDA graphs not available (uses eager mode)
- Build with `-DUSE_FLASH_ATTN=OFF` (Flash Attention requires CUDA)

### Windows
- Use Visual Studio 2019 or later
- CUDA 12.1+ with Visual Studio integration
- May require Windows SDK

## Performance Targets

### Qwen3-0.6B on RTX 4070

- **Python baseline**: 1434 tok/s (decode)
- **C++ target**: >= 1434 tok/s
- **C++ stretch goal**: >= 1575 tok/s (+10%)

### Expected Speedup Sources

1. **No Python GIL**: Multi-threading without locks
2. **Zero-copy operations**: Direct tensor operations
3. **Better cache locality**: C++ memory layout
4. **CUDA graph overhead**: Reduced CPU launch overhead
5. **Optimized kernels**: Native CUDA implementations

## Support

For issues and questions:
- GitHub Issues: https://github.com/anthropics/nano-vllm-cpp/issues
- Documentation: See README.md
- Examples: See examples/ directory

## License

MIT License - See LICENSE file for details
