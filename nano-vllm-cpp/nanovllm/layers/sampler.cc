#include "nanovllm/layers/sampler.h"

namespace nanovllm {

torch::Tensor Sampler::forward(torch::Tensor logits, torch::Tensor temperatures) {
    // Convert to float32 for numerical stability
    logits = logits.to(torch::kFloat32);

    // Scale by temperature: logits / temperature
    // temperatures: [batch_size] -> unsqueeze to [batch_size, 1]
    auto temps_expanded = temperatures.unsqueeze(1);
    logits = logits / temps_expanded;

    // Compute probabilities via softmax
    auto probs = torch::softmax(logits, /*dim=*/-1);

    // Gumbel-Max trick:
    // Sample from Categorical(probs) by computing:
    //   argmax(probs / Exponential(1))
    // which is equivalent to:
    //   argmax(log(probs) + Gumbel(0, 1))

    // Generate Exponential(1) random samples
    auto gumbel_samples = torch::empty_like(probs).exponential_(1.0);

    // Clamp to avoid division by zero
    gumbel_samples = gumbel_samples.clamp_min(1e-10);

    // Divide probabilities by Gumbel samples and take argmax
    auto perturbed_probs = probs / gumbel_samples;
    auto sample_tokens = perturbed_probs.argmax(/*dim=*/-1);

    return sample_tokens;
}

} // namespace nanovllm
