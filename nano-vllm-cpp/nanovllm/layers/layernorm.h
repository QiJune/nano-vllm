#pragma once

#include <torch/torch.h>

namespace nanovllm {

/**
 * Root Mean Square Layer Normalization (RMSNorm).
 *
 * Normalizes input by RMS (root mean square) instead of mean/variance.
 * More efficient than LayerNorm and commonly used in LLMs.
 *
 * Formula: y = x / sqrt(mean(x^2) + eps) * weight
 *
 * Supports fused residual addition for efficiency:
 * - Without residual: y = RMSNorm(x)
 * - With residual: y = RMSNorm(x + residual), returns (y, x + residual)
 */
class RMSNorm : public torch::nn::Module {
public:
    /**
     * Create RMSNorm layer.
     *
     * @param hidden_size Size of the last dimension
     * @param eps Small constant for numerical stability
     */
    RMSNorm(int32_t hidden_size, float eps = 1e-6f);

    /**
     * Forward pass without residual.
     *
     * @param x Input tensor
     * @return Normalized tensor
     */
    torch::Tensor forward(torch::Tensor x);

    /**
     * Forward pass with fused residual addition.
     *
     * Computes: normalized = RMSNorm(x + residual)
     * Returns both the normalized output and the new residual (x + residual).
     *
     * @param x Input tensor
     * @param residual Residual tensor to add
     * @return Tuple of (normalized, new_residual)
     */
    std::tuple<torch::Tensor, torch::Tensor> forward_with_residual(
        torch::Tensor x, torch::Tensor residual);

private:
    float eps_;
    torch::Tensor weight_;  ///< Learnable scale parameter
};


} // namespace nanovllm
