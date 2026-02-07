#include "nanovllm/layers/embed_head.h"
#include "nanovllm/utils/context.h"
#include <torch/nn/functional.h>
#include <stdexcept>

namespace nanovllm {

using namespace distributed;

// ============================================================================
// VocabParallelEmbedding
// ============================================================================

VocabParallelEmbedding::VocabParallelEmbedding(int32_t num_embeddings,
                                               int32_t embedding_dim)
    : tp_rank_(get_rank()),
      tp_size_(get_world_size()),
      num_embeddings_(num_embeddings) {

    if (num_embeddings % tp_size_ != 0) {
        throw std::invalid_argument("num_embeddings must be divisible by tp_size");
    }

    num_embeddings_per_partition_ = num_embeddings / tp_size_;
    vocab_start_idx_ = num_embeddings_per_partition_ * tp_rank_;
    vocab_end_idx_ = vocab_start_idx_ + num_embeddings_per_partition_;

    // Register weight parameter
    weight_ = register_parameter("weight",
                                torch::empty({num_embeddings_per_partition_,
                                             embedding_dim}));
}

void VocabParallelEmbedding::load_weights(const torch::Tensor& weight) {
    // Shard vocabulary dimension
    int32_t shard_size = num_embeddings_per_partition_;
    int32_t start_idx = tp_rank_ * shard_size;

    auto sharded_weight = weight.narrow(0, start_idx, shard_size);
    weight_.copy_(sharded_weight);
}

torch::Tensor VocabParallelEmbedding::forward(torch::Tensor input_ids) {
    torch::Tensor y;

    if (tp_size_ > 1) {
        // Create mask for tokens in this rank's vocabulary range
        auto mask = (input_ids >= vocab_start_idx_) & (input_ids < vocab_end_idx_);

        // Shift indices to local range
        auto local_ids = mask * (input_ids - vocab_start_idx_);

        // Lookup embeddings
        y = torch::nn::functional::embedding(local_ids, weight_);

        // Zero out embeddings for out-of-range tokens
        // Expand mask to match embedding dimensions
        auto mask_expanded = mask.unsqueeze(-1);
        y = y * mask_expanded;

        // All-reduce to get contributions from all ranks
        all_reduce(y);
    } else {
        // Single GPU - no masking needed
        y = torch::nn::functional::embedding(input_ids, weight_);
    }

    return y;
}

// ============================================================================
// ParallelLMHead
// ============================================================================

ParallelLMHead::ParallelLMHead(int32_t num_embeddings, int32_t embedding_dim,
                               bool bias)
    : VocabParallelEmbedding(num_embeddings, embedding_dim) {

    if (bias) {
        throw std::invalid_argument("bias not supported for ParallelLMHead");
    }
}

torch::Tensor ParallelLMHead::forward(torch::Tensor hidden_states) {
    auto& context = get_context();

    // In prefill mode, extract last token per sequence
    if (context.is_prefill) {
        if (!context.cu_seqlens_q.has_value()) {
            throw std::runtime_error("cu_seqlens_q required for prefill mode");
        }

        // cu_seqlens_q[i+1] - 1 gives index of last token in sequence i
        auto cu_seqlens = context.cu_seqlens_q.value();
        auto last_indices = cu_seqlens.slice(0, 1) - 1;  // Skip first element (0)

        hidden_states = hidden_states.index_select(0, last_indices).contiguous();
    }

    // Compute logits: [num_seqs, vocab_per_partition]
    auto logits = torch::nn::functional::linear(hidden_states, weight_);

    // Gather logits from all ranks to get full vocabulary
    if (tp_size_ > 1) {
        // Only rank 0 needs the full logits
        if (tp_rank_ == 0) {
            // Prepare buffers for gathering
            std::vector<torch::Tensor> all_logits;
            for (int32_t i = 0; i < tp_size_; i++) {
                all_logits.push_back(torch::empty_like(logits));
            }

            // Gather from all ranks
            // Note: This is a simplified version. Full implementation would use
            // c10d::GatherOptions with proper process group
            // For now, we'll use a workaround with all_gather

            // Create list for all_gather
            std::vector<torch::Tensor> tensor_list(tp_size_);
            for (int i = 0; i < tp_size_; i++) {
                tensor_list[i] = torch::empty_like(logits);
            }

            // All-gather logits from all ranks
            // In real implementation: process_group->allgather(tensor_list, {logits})->wait();
            // For single-GPU or simplified version:
            if (tp_size_ == 1) {
                return logits;
            }

            // Placeholder for multi-GPU gather
            // This would require proper c10d integration
            throw std::runtime_error("Multi-GPU gather not fully implemented - use single GPU for now");

        } else {
            // Non-rank-0: return empty tensor (not used)
            return torch::Tensor();
        }
    }

    return logits;
}

} // namespace nanovllm
