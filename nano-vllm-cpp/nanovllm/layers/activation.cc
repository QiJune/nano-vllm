#include "nanovllm/layers/activation.h"
#include <torch/nn/functional.h>

namespace nanovllm {

torch::Tensor SiluAndMul::forward(torch::Tensor x) {
    // Split input in half along last dimension
    auto chunks = x.chunk(2, /*dim=*/-1);
    auto x1 = chunks[0];
    auto x2 = chunks[1];

    // Apply SiLU to first half and multiply with second half
    // silu(x) = x * sigmoid(x)
    auto silu_x1 = torch::nn::functional::silu(x1);

    return silu_x1 * x2;
}

} // namespace nanovllm
