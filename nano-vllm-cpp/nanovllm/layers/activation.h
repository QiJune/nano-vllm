#pragma once

#include <torch/torch.h>

namespace nanovllm {

/**
 * Fused SiLU (Swish) and element-wise multiplication.
 *
 * Used in MLP layers for efficiency. Splits input in half along last dimension,
 * applies SiLU to first half, and multiplies with second half.
 *
 * Formula: y = silu(x[:, :, :d/2]) * x[:, :, d/2:]
 * where silu(x) = x * sigmoid(x)
 */
class SiluAndMul : public torch::nn::Module {
public:
    SiluAndMul() = default;

    /**
     * Forward pass.
     *
     * @param x Input tensor with last dimension divisible by 2
     * @return Output tensor with last dimension = input_dim / 2
     */
    torch::Tensor forward(torch::Tensor x);
};


} // namespace nanovllm
