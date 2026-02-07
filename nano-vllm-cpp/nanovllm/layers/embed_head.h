#pragma once

#include <torch/torch.h>
#include "nanovllm/utils/distributed.h"

namespace nanovllm {

/**
 * Vocabulary-parallel embedding layer.
 *
 * Shards vocabulary across tensor parallel ranks.
 * Each rank stores a subset of the embedding table.
 *
 * For multi-GPU:
 * - Maps input tokens to local embedding indices
 * - Masks out-of-range tokens (zeros for other ranks' tokens)
 * - All-reduces to get full embeddings
 */
class VocabParallelEmbedding : public torch::nn::Module {
public:
    /**
     * Create vocab-parallel embedding.
     *
     * @param num_embeddings Total vocabulary size
     * @param embedding_dim Embedding dimension
     */
    VocabParallelEmbedding(int32_t num_embeddings, int32_t embedding_dim);

    /**
     * Load embedding weights with sharding.
     *
     * @param weight Full embedding weight [num_embeddings, embedding_dim]
     */
    void load_weights(const torch::Tensor& weight);

    /**
     * Forward pass.
     *
     * @param input_ids Token IDs [batch_size, seq_len] or [num_tokens]
     * @return Embeddings [batch_size, seq_len, embedding_dim] or [num_tokens, embedding_dim]
     */
    torch::Tensor forward(torch::Tensor input_ids);

protected:
    int32_t tp_rank_;
    int32_t tp_size_;
    int32_t num_embeddings_;               ///< Total vocab size
    int32_t num_embeddings_per_partition_; ///< Per-rank vocab size
    int32_t vocab_start_idx_;              ///< Start of this rank's vocab range
    int32_t vocab_end_idx_;                ///< End of this rank's vocab range

    torch::Tensor weight_;  ///< Embedding weight [num_embeddings_per_partition, embedding_dim]
};

/**
 * Parallel language model head.
 *
 * Projects hidden states to vocabulary logits.
 * Uses same weight as embedding (tied embeddings).
 *
 * For prefill: Extracts last token per sequence using cu_seqlens_q
 * For decode: All tokens are last tokens
 *
 * Multi-GPU: Gathers logits from all ranks (each has partial vocab)
 */
class ParallelLMHead : public VocabParallelEmbedding {
public:
    /**
     * Create parallel LM head.
     *
     * @param num_embeddings Vocabulary size
     * @param embedding_dim Hidden dimension
     * @param bias Whether to use bias (must be false, not supported)
     */
    ParallelLMHead(int32_t num_embeddings, int32_t embedding_dim, bool bias = false);

    /**
     * Forward pass.
     *
     * Computes logits for next token prediction.
     * Uses execution context to determine prefill/decode mode.
     *
     * @param hidden_states Hidden states [num_tokens, hidden_dim]
     * @return Logits [num_seqs, vocab_size] or nullptr for non-rank-0
     */
    torch::Tensor forward(torch::Tensor hidden_states);
};


} // namespace nanovllm
