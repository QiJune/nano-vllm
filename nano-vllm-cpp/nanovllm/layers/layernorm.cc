#include "nanovllm/layers/layernorm.h"

namespace nanovllm {

RMSNorm::RMSNorm(int32_t hidden_size, float eps)
    : eps_(eps) {
    weight_ = register_parameter("weight", torch::ones({hidden_size}));
}

torch::Tensor RMSNorm::forward(torch::Tensor x) {
    auto orig_dtype = x.dtype();

    // Convert to float32 for precision
    x = x.to(torch::kFloat32);

    // Compute RMS: sqrt(mean(x^2) + eps)
    auto variance = x.pow(2).mean(-1, /*keepdim=*/true);
    auto rms = torch::rsqrt(variance + eps_);

    // Normalize and scale
    x = x * rms;
    x = x.to(orig_dtype) * weight_;

    return x;
}

std::tuple<torch::Tensor, torch::Tensor> RMSNorm::forward_with_residual(
    torch::Tensor x, torch::Tensor residual) {

    auto orig_dtype = x.dtype();

    // Fused residual addition
    x = x.to(torch::kFloat32) + residual.to(torch::kFloat32);

    // Save new residual
    auto new_residual = x.to(orig_dtype);

    // Compute RMS normalization
    auto variance = x.pow(2).mean(-1, /*keepdim=*/true);
    auto rms = torch::rsqrt(variance + eps_);

    x = x * rms;
    x = x.to(orig_dtype) * weight_;

    return std::make_tuple(x, new_residual);
}

} // namespace nanovllm
