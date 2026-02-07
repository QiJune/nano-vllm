#pragma once

#include <torch/torch.h>
#include "nanovllm/utils/distributed.h"
#include <optional>
#include <vector>

namespace nanovllm {

/**
 * Base class for linear layers with tensor parallelism support.
 *
 * Stores tp_dim (dimension to shard), tp_rank, and tp_size.
 * Derived classes implement weight loading logic with sharding.
 */
class LinearBase : public torch::nn::Module {
public:
    LinearBase(int32_t input_size, int32_t output_size, bool bias,
               std::optional<int32_t> tp_dim = std::nullopt);

    virtual ~LinearBase() = default;

    /**
     * Load weights into this layer.
     * Derived classes override to implement sharding logic.
     *
     * @param weight Weight tensor to load (may be sharded)
     * @param bias Bias tensor to load (optional)
     */
    virtual void load_weights(const torch::Tensor& weight,
                             const std::optional<torch::Tensor>& bias = std::nullopt) = 0;

protected:
    std::optional<int32_t> tp_dim_;  ///< Dimension to shard (0 or 1)
    int32_t tp_rank_;                ///< Rank in tensor parallel group
    int32_t tp_size_;                ///< Size of tensor parallel group

    torch::Tensor weight_;           ///< Weight parameter
    std::optional<torch::Tensor> bias_;  ///< Bias parameter (optional)
};

/**
 * Replicated linear layer (no sharding).
 *
 * All processes have identical copies of the weight.
 */
class ReplicatedLinear : public LinearBase {
public:
    ReplicatedLinear(int32_t input_size, int32_t output_size, bool bias = false);

    void load_weights(const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias = std::nullopt) override;

    torch::Tensor forward(torch::Tensor x);
};

/**
 * Column-parallel linear layer.
 *
 * Shards output dimension across processes:
 * - Each process has weight[:, output_size/tp_size]
 * - No communication in forward pass
 */
class ColumnParallelLinear : public LinearBase {
public:
    ColumnParallelLinear(int32_t input_size, int32_t output_size, bool bias = false);

    void load_weights(const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias = std::nullopt) override;

    torch::Tensor forward(torch::Tensor x);

protected:
    int32_t total_output_size_;  ///< Total output size (before sharding)
};

/**
 * Row-parallel linear layer.
 *
 * Shards input dimension across processes:
 * - Each process has weight[input_size/tp_size, :]
 * - Requires all_reduce after matmul
 */
class RowParallelLinear : public LinearBase {
public:
    RowParallelLinear(int32_t input_size, int32_t output_size, bool bias = false);

    void load_weights(const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias = std::nullopt) override;

    torch::Tensor forward(torch::Tensor x);

protected:
    int32_t total_input_size_;  ///< Total input size (before sharding)
};

/**
 * Merged column-parallel linear layer.
 *
 * Merges multiple output matrices (e.g., gate and up projections in MLP).
 * - Output is concatenation of multiple sharded matrices
 * - Weight loading handles multiple shards
 */
class MergedColumnParallelLinear : public ColumnParallelLinear {
public:
    MergedColumnParallelLinear(int32_t input_size,
                               const std::vector<int32_t>& output_sizes,
                               bool bias = false);

    /**
     * Load weights for a specific shard.
     *
     * @param weight Weight tensor for this shard
     * @param shard_id Which output matrix this belongs to
     * @param bias Bias tensor (optional)
     */
    void load_weights_shard(const torch::Tensor& weight, int32_t shard_id,
                           const std::optional<torch::Tensor>& bias = std::nullopt);

    void load_weights(const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias = std::nullopt) override;

private:
    std::vector<int32_t> output_sizes_;  ///< Size of each output matrix
};

/**
 * QKV parallel linear layer for attention.
 *
 * Special case of merged column-parallel for Q, K, V projections.
 * - Q: num_heads * head_size
 * - K, V: num_kv_heads * head_size (may differ for GQA/MQA)
 * - Total output: (num_heads + 2 * num_kv_heads) * head_size
 */
class QKVParallelLinear : public ColumnParallelLinear {
public:
    QKVParallelLinear(int32_t hidden_size, int32_t head_size,
                      int32_t total_num_heads, int32_t total_num_kv_heads,
                      bool bias = false);

    /**
     * Load weights for Q, K, or V projection.
     *
     * @param weight Weight tensor (already sharded by TP)
     * @param component "q", "k", or "v"
     * @param bias Bias tensor (optional)
     */
    void load_weights_qkv(const torch::Tensor& weight,
                         const std::string& component,
                         const std::optional<torch::Tensor>& bias = std::nullopt);

    void load_weights(const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias = std::nullopt) override;

private:
    int32_t head_size_;
    int32_t num_heads_;      ///< Per-process head count
    int32_t num_kv_heads_;   ///< Per-process KV head count
};

// Register modules with torch

} // namespace nanovllm
