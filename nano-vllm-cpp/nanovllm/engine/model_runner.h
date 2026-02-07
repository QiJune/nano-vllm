#pragma once

#include "nanovllm/config.h"
#include "nanovllm/engine/sequence.h"
#include "nanovllm/models/qwen3.h"
#include "nanovllm/layers/sampler.h"
#include <torch/torch.h>
#include <vector>
#include <map>
#include <memory>

namespace nanovllm {

/**
 * Model runner for executing inference.
 *
 * Responsibilities:
 * - Initialize distributed process group (for multi-GPU)
 * - Load model weights
 * - Allocate KV cache based on available GPU memory
 * - Prepare inputs for prefill/decode phases
 * - Execute model forward passes
 * - Capture and replay CUDA graphs for decode optimization
 * - Sample tokens from logits
 */
class ModelRunner {
public:
    /**
     * Create model runner.
     *
     * @param config Engine configuration
     * @param rank Process rank (0 for single-GPU)
     */
    ModelRunner(const Config& config, int32_t rank = 0);

    /**
     * Cleanup resources.
     */
    ~ModelRunner();

    /**
     * Run inference on a batch of sequences.
     *
     * @param seqs Sequences to process
     * @param is_prefill Whether this is prefill (true) or decode (false)
     * @return Sampled token IDs (one per sequence, only on rank 0)
     */
    std::vector<int32_t> run(const std::vector<Sequence*>& seqs, bool is_prefill);

    /**
     * Exit and cleanup (for multi-GPU coordination).
     */
    void exit();

    /**
     * Get number of allocated KV cache blocks.
     */
    int64_t num_kvcache_blocks() const { return num_kvcache_blocks_; }

private:
    /**
     * Warmup model to measure peak memory usage.
     */
    void warmup_model();

    /**
     * Allocate KV cache based on available GPU memory.
     */
    void allocate_kv_cache();

    /**
     * Capture CUDA graphs for decode phase.
     */
    void capture_cuda_graph();

    /**
     * Prepare inputs for prefill phase.
     *
     * @param seqs Sequences to process
     * @return Tuple of (input_ids, positions)
     */
    std::tuple<torch::Tensor, torch::Tensor> prepare_prefill(const std::vector<Sequence*>& seqs);

    /**
     * Prepare inputs for decode phase.
     *
     * @param seqs Sequences to process
     * @return Tuple of (input_ids, positions)
     */
    std::tuple<torch::Tensor, torch::Tensor> prepare_decode(const std::vector<Sequence*>& seqs);

    /**
     * Prepare block tables tensor.
     *
     * @param seqs Sequences to process
     * @return Block tables [batch_size, max_num_blocks]
     */
    torch::Tensor prepare_block_tables(const std::vector<Sequence*>& seqs);

    /**
     * Prepare temperature tensor for sampling.
     *
     * @param seqs Sequences to sample
     * @return Temperatures [batch_size]
     */
    torch::Tensor prepare_sample(const std::vector<Sequence*>& seqs);

    /**
     * Run model forward pass.
     *
     * @param input_ids Input token IDs
     * @param positions Position indices
     * @param is_prefill Whether this is prefill phase
     * @return Logits for next token prediction
     */
    torch::Tensor run_model(torch::Tensor input_ids, torch::Tensor positions, bool is_prefill);

    // Configuration
    Config config_;
    int32_t block_size_;
    bool enforce_eager_;
    int32_t world_size_;
    int32_t rank_;

    // Model and sampler
    std::shared_ptr<Qwen3ForCausalLM> model_;
    std::shared_ptr<Sampler> sampler_;

    // KV cache
    torch::Tensor kv_cache_;  ///< [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    int64_t num_kvcache_blocks_;

    // CUDA graphs (only available on CUDA)
    std::vector<int32_t> graph_bs_;  ///< Batch sizes for graphs [1, 2, 4, 8, 16, 32, ...]
#ifdef CUDA_AVAILABLE
    std::map<int32_t, c10::cuda::CUDAGraph> graphs_;  ///< Captured graphs by batch size
    std::optional<c10::cuda::MempoolId_t> graph_pool_;  ///< Shared memory pool
#endif

    // Graph variables (pre-allocated)
    struct GraphVariables {
        torch::Tensor input_ids;
        torch::Tensor positions;
        torch::Tensor slot_mapping;
        torch::Tensor context_lens;
        torch::Tensor block_tables;
        torch::Tensor outputs;
    };
    std::optional<GraphVariables> graph_vars_;
};

} // namespace nanovllm
