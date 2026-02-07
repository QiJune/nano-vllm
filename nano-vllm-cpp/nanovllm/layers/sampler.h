#pragma once

#include <torch/torch.h>

namespace nanovllm {

/**
 * Token sampler using Gumbel-Max trick.
 *
 * Implements temperature-based sampling for next token prediction.
 * Uses Gumbel-Max trick for efficient and numerically stable sampling.
 *
 * Algorithm:
 * 1. Scale logits by 1/temperature
 * 2. Compute probabilities via softmax
 * 3. Sample using Gumbel-Max: argmax(log(p) + Gumbel(0,1))
 *    Equivalent to: argmax(p / Exponential(1))
 *
 * Reference: https://arxiv.org/abs/1406.2661
 */
class Sampler : public torch::nn::Module {
public:
    Sampler() = default;

    /**
     * Sample tokens from logits.
     *
     * @param logits Next token logits [batch_size, vocab_size]
     * @param temperatures Temperature for each sequence [batch_size]
     *                     Higher temperature = more random, lower = more deterministic
     * @return Sampled token IDs [batch_size]
     */
    torch::Tensor forward(torch::Tensor logits, torch::Tensor temperatures);
};


} // namespace nanovllm
