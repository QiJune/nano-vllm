#include "nanovllm/layers/linear.h"
#include <torch/nn/functional.h>
#include <stdexcept>

namespace nanovllm {

using namespace distributed;

// ============================================================================
// LinearBase
// ============================================================================

LinearBase::LinearBase(int32_t input_size, int32_t output_size, bool bias,
                       std::optional<int32_t> tp_dim)
    : tp_dim_(tp_dim),
      tp_rank_(get_rank()),
      tp_size_(get_world_size()) {

    // Register weight parameter
    weight_ = register_parameter("weight",
                                 torch::empty({output_size, input_size}));

    // Register bias if needed
    if (bias) {
        bias_ = register_parameter("bias", torch::empty({output_size}));
    }
}

// ============================================================================
// ReplicatedLinear
// ============================================================================

ReplicatedLinear::ReplicatedLinear(int32_t input_size, int32_t output_size, bool bias)
    : LinearBase(input_size, output_size, bias) {
}

void ReplicatedLinear::load_weights(const torch::Tensor& weight,
                                   const std::optional<torch::Tensor>& bias) {
    weight_.copy_(weight);
    if (bias.has_value() && bias_.has_value()) {
        bias_->copy_(bias.value());
    }
}

torch::Tensor ReplicatedLinear::forward(torch::Tensor x) {
    if (bias_.has_value()) {
        return torch::nn::functional::linear(x, weight_, bias_.value());
    } else {
        return torch::nn::functional::linear(x, weight_, {});
    }
}

// ============================================================================
// ColumnParallelLinear
// ============================================================================

ColumnParallelLinear::ColumnParallelLinear(int32_t input_size, int32_t output_size,
                                           bool bias)
    : LinearBase(input_size, divide(output_size, get_world_size()), bias, 0),
      total_output_size_(output_size) {
}

void ColumnParallelLinear::load_weights(const torch::Tensor& weight,
                                       const std::optional<torch::Tensor>& bias) {
    // Shard along output dimension (dim 0)
    int32_t shard_size = weight_.size(0);
    int32_t start_idx = tp_rank_ * shard_size;

    auto sharded_weight = weight.narrow(0, start_idx, shard_size);
    weight_.copy_(sharded_weight);

    if (bias.has_value() && bias_.has_value()) {
        auto sharded_bias = bias->narrow(0, start_idx, shard_size);
        bias_->copy_(sharded_bias);
    }
}

torch::Tensor ColumnParallelLinear::forward(torch::Tensor x) {
    if (bias_.has_value()) {
        return torch::nn::functional::linear(x, weight_, bias_.value());
    } else {
        return torch::nn::functional::linear(x, weight_, {});
    }
}

// ============================================================================
// RowParallelLinear
// ============================================================================

RowParallelLinear::RowParallelLinear(int32_t input_size, int32_t output_size,
                                     bool bias)
    : LinearBase(divide(input_size, get_world_size()), output_size, bias, 1),
      total_input_size_(input_size) {
}

void RowParallelLinear::load_weights(const torch::Tensor& weight,
                                    const std::optional<torch::Tensor>& bias) {
    // Shard along input dimension (dim 1)
    int32_t shard_size = weight_.size(1);
    int32_t start_idx = tp_rank_ * shard_size;

    auto sharded_weight = weight.narrow(1, start_idx, shard_size);
    weight_.copy_(sharded_weight);

    // Only rank 0 has bias
    if (bias.has_value() && bias_.has_value() && tp_rank_ == 0) {
        bias_->copy_(bias.value());
    }
}

torch::Tensor RowParallelLinear::forward(torch::Tensor x) {
    // Apply bias only on rank 0
    torch::Tensor y;
    if (bias_.has_value() && tp_rank_ == 0) {
        y = torch::nn::functional::linear(x, weight_, bias_.value());
    } else {
        y = torch::nn::functional::linear(x, weight_, {});
    }

    // All-reduce across tensor parallel group
    if (tp_size_ > 1) {
        all_reduce(y);
    }

    return y;
}

// ============================================================================
// MergedColumnParallelLinear
// ============================================================================

MergedColumnParallelLinear::MergedColumnParallelLinear(
    int32_t input_size,
    const std::vector<int32_t>& output_sizes,
    bool bias)
    : ColumnParallelLinear(input_size,
                          std::accumulate(output_sizes.begin(), output_sizes.end(), 0),
                          bias),
      output_sizes_(output_sizes) {
}

void MergedColumnParallelLinear::load_weights_shard(
    const torch::Tensor& weight, int32_t shard_id,
    const std::optional<torch::Tensor>& bias) {

    if (shard_id < 0 || shard_id >= static_cast<int32_t>(output_sizes_.size())) {
        throw std::invalid_argument("Invalid shard_id");
    }

    // Calculate offset for this shard
    int32_t shard_offset = 0;
    for (int32_t i = 0; i < shard_id; i++) {
        shard_offset += output_sizes_[i] / tp_size_;
    }

    int32_t shard_size = output_sizes_[shard_id] / tp_size_;

    // Get the slice of our merged weight for this shard
    auto weight_slice = weight_.narrow(0, shard_offset, shard_size);

    // Shard the incoming weight by TP
    auto sharded_weight = weight.chunk(tp_size_, 0)[tp_rank_];
    weight_slice.copy_(sharded_weight);

    // Handle bias similarly if present
    if (bias.has_value() && bias_.has_value()) {
        auto bias_slice = bias_->narrow(0, shard_offset, shard_size);
        auto sharded_bias = bias->chunk(tp_size_, 0)[tp_rank_];
        bias_slice.copy_(sharded_bias);
    }
}

void MergedColumnParallelLinear::load_weights(
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& bias) {
    // For merged column parallel, we expect load_weights_shard to be called
    // for each component separately. This method just calls the base class.
    ColumnParallelLinear::load_weights(weight, bias);
}

// ============================================================================
// QKVParallelLinear
// ============================================================================

QKVParallelLinear::QKVParallelLinear(int32_t hidden_size, int32_t head_size,
                                     int32_t total_num_heads,
                                     int32_t total_num_kv_heads, bool bias)
    : ColumnParallelLinear(
          hidden_size,
          (total_num_heads + 2 * total_num_kv_heads) * head_size,
          bias),
      head_size_(head_size),
      num_heads_(divide(total_num_heads, get_world_size())),
      num_kv_heads_(divide(total_num_kv_heads, get_world_size())) {
}

void QKVParallelLinear::load_weights_qkv(
    const torch::Tensor& weight,
    const std::string& component,
    const std::optional<torch::Tensor>& bias) {

    int32_t shard_size, shard_offset;

    if (component == "q") {
        shard_size = num_heads_ * head_size_;
        shard_offset = 0;
    } else if (component == "k") {
        shard_size = num_kv_heads_ * head_size_;
        shard_offset = num_heads_ * head_size_;
    } else if (component == "v") {
        shard_size = num_kv_heads_ * head_size_;
        shard_offset = num_heads_ * head_size_ + num_kv_heads_ * head_size_;
    } else {
        throw std::invalid_argument("component must be 'q', 'k', or 'v'");
    }

    // Get the slice of our merged QKV weight for this component
    auto weight_slice = weight_.narrow(0, shard_offset, shard_size);

    // Shard the incoming weight by TP
    auto sharded_weight = weight.chunk(tp_size_, 0)[tp_rank_];
    weight_slice.copy_(sharded_weight);

    // Handle bias similarly if present
    if (bias.has_value() && bias_.has_value()) {
        auto bias_slice = bias_->narrow(0, shard_offset, shard_size);
        auto sharded_bias = bias->chunk(tp_size_, 0)[tp_rank_];
        bias_slice.copy_(sharded_bias);
    }
}

void QKVParallelLinear::load_weights(const torch::Tensor& weight,
                                    const std::optional<torch::Tensor>& bias) {
    // For QKV parallel, we expect load_weights_qkv to be called for each
    // component separately. This method just calls the base class.
    ColumnParallelLinear::load_weights(weight, bias);
}

} // namespace nanovllm
