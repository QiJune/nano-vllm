#include "nanovllm/models/qwen3.h"
#include "nanovllm/utils/distributed.h"
#include <stdexcept>

namespace nanovllm {

using namespace distributed;

// ============================================================================
// Qwen3Attention
// ============================================================================

Qwen3Attention::Qwen3Attention(
    int32_t hidden_size,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t max_position,
    int32_t head_dim,
    float rms_norm_eps,
    bool qkv_bias,
    float rope_theta,
    const std::optional<std::string>& rope_scaling)
    : total_num_heads_(num_heads),
      total_num_kv_heads_(num_kv_heads),
      qkv_bias_(qkv_bias) {

    int32_t tp_size = get_world_size();

    // Validate divisibility
    if (total_num_heads_ % tp_size != 0) {
        throw std::invalid_argument("num_heads must be divisible by tp_size");
    }
    if (total_num_kv_heads_ % tp_size != 0) {
        throw std::invalid_argument("num_kv_heads must be divisible by tp_size");
    }

    // Compute per-process head counts
    num_heads_ = divide(total_num_heads_, tp_size);
    num_kv_heads_ = divide(total_num_kv_heads_, tp_size);

    // Compute head dimension
    head_dim_ = (head_dim > 0) ? head_dim : (hidden_size / total_num_heads_);

    // Compute sizes
    q_size_ = num_heads_ * head_dim_;
    kv_size_ = num_kv_heads_ * head_dim_;
    scaling_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    // Create submodules
    qkv_proj_ = register_module("qkv_proj",
        std::make_shared<QKVParallelLinear>(
            hidden_size, head_dim_, total_num_heads_, total_num_kv_heads_, qkv_bias));

    o_proj_ = register_module("o_proj",
        std::make_shared<RowParallelLinear>(
            total_num_heads_ * head_dim_, hidden_size, false));

    rotary_emb_ = get_rope(head_dim_, head_dim_, max_position, rope_theta, rope_scaling);

    attn_ = register_module("attn",
        std::make_shared<Attention>(num_heads_, head_dim_, scaling_, num_kv_heads_));

    // Optional Q/K normalization (when no QKV bias)
    if (!qkv_bias_) {
        q_norm_ = register_module("q_norm",
            std::make_shared<RMSNorm>(head_dim_, rms_norm_eps));
        k_norm_ = register_module("k_norm",
            std::make_shared<RMSNorm>(head_dim_, rms_norm_eps));
    }
}

torch::Tensor Qwen3Attention::forward(torch::Tensor positions, torch::Tensor hidden_states) {
    // QKV projection
    auto qkv = qkv_proj_->forward(hidden_states);

    // Split into Q, K, V
    auto splits = qkv.split({q_size_, kv_size_, kv_size_}, /*dim=*/-1);
    auto q = splits[0];
    auto k = splits[1];
    auto v = splits[2];

    // Reshape: [num_tokens, num_heads, head_dim]
    q = q.view({-1, num_heads_, head_dim_});
    k = k.view({-1, num_kv_heads_, head_dim_});
    v = v.view({-1, num_kv_heads_, head_dim_});

    // Apply Q/K normalization if needed
    if (!qkv_bias_) {
        q = q_norm_->forward(q);
        k = k_norm_->forward(k);
    }

    // Apply rotary embeddings
    auto [q_rot, k_rot] = rotary_emb_->forward(positions, q, k);

    // Attention
    auto o = attn_->forward(q_rot, k_rot, v);

    // Output projection
    // Flatten heads: [num_tokens, num_heads * head_dim]
    o = o.flatten(1, -1);
    auto output = o_proj_->forward(o);

    return output;
}

// ============================================================================
// Qwen3MLP
// ============================================================================

Qwen3MLP::Qwen3MLP(
    int32_t hidden_size,
    int32_t intermediate_size,
    const std::string& hidden_act) {

    if (hidden_act != "silu") {
        throw std::invalid_argument("Only 'silu' activation is supported");
    }

    // Merged gate and up projections
    gate_up_proj_ = register_module("gate_up_proj",
        std::make_shared<MergedColumnParallelLinear>(
            hidden_size, std::vector<int32_t>{intermediate_size, intermediate_size}, false));

    // Down projection
    down_proj_ = register_module("down_proj",
        std::make_shared<RowParallelLinear>(intermediate_size, hidden_size, false));

    // Activation
    act_fn_ = register_module("act_fn", std::make_shared<SiluAndMul>());
}

torch::Tensor Qwen3MLP::forward(torch::Tensor x) {
    auto gate_up = gate_up_proj_->forward(x);
    x = act_fn_->forward(gate_up);
    x = down_proj_->forward(x);
    return x;
}

// ============================================================================
// Qwen3DecoderLayer
// ============================================================================

Qwen3DecoderLayer::Qwen3DecoderLayer(const ModelConfig& config) {
    // Extract optional parameters with defaults
    int32_t head_dim = config.head_dim;
    bool qkv_bias = config.attention_bias;
    float rope_theta = config.rope_theta;
    std::optional<std::string> rope_scaling = std::nullopt;
    if (!config.rope_scaling.empty()) {
        rope_scaling = config.rope_scaling;
    }

    // Self-attention
    self_attn_ = register_module("self_attn",
        std::make_shared<Qwen3Attention>(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.max_position_embeddings,
            head_dim,
            config.rms_norm_eps,
            qkv_bias,
            rope_theta,
            rope_scaling
        ));

    // MLP
    mlp_ = register_module("mlp",
        std::make_shared<Qwen3MLP>(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act
        ));

    // Layer norms
    input_layernorm_ = register_module("input_layernorm",
        std::make_shared<RMSNorm>(config.hidden_size, config.rms_norm_eps));

    post_attention_layernorm_ = register_module("post_attention_layernorm",
        std::make_shared<RMSNorm>(config.hidden_size, config.rms_norm_eps));
}

std::tuple<torch::Tensor, torch::Tensor> Qwen3DecoderLayer::forward(
    torch::Tensor positions,
    torch::Tensor hidden_states,
    torch::Tensor residual) {

    // Pre-attention norm with residual
    torch::Tensor normed;
    if (!residual.defined()) {
        // First layer: no previous residual
        normed = input_layernorm_->forward(hidden_states);
        residual = hidden_states;
    } else {
        // Fused residual add + norm
        std::tie(normed, residual) = input_layernorm_->forward_with_residual(hidden_states, residual);
    }

    // Self-attention
    hidden_states = self_attn_->forward(positions, normed);

    // Post-attention norm with residual
    std::tie(normed, residual) = post_attention_layernorm_->forward_with_residual(hidden_states, residual);

    // MLP
    hidden_states = mlp_->forward(normed);

    return std::make_tuple(hidden_states, residual);
}

// ============================================================================
// Qwen3Model
// ============================================================================

Qwen3Model::Qwen3Model(const ModelConfig& config) {
    // Embedding layer
    embed_tokens_ = register_module("embed_tokens",
        std::make_shared<VocabParallelEmbedding>(config.vocab_size, config.hidden_size));

    // Decoder layers
    // Note: PyTorch doesn't allow dots in submodule names
    // Using "layer_N" instead of "layers.N"
    for (int32_t i = 0; i < config.num_hidden_layers; i++) {
        auto layer = register_module("layer_" + std::to_string(i),
            std::make_shared<Qwen3DecoderLayer>(config));
        layers_.push_back(layer);
    }

    // Final norm
    norm_ = register_module("norm",
        std::make_shared<RMSNorm>(config.hidden_size, config.rms_norm_eps));
}

torch::Tensor Qwen3Model::forward(torch::Tensor input_ids, torch::Tensor positions) {
    // Embedding
    auto hidden_states = embed_tokens_->forward(input_ids);

    // Process through layers
    torch::Tensor residual;  // Undefined initially
    for (auto& layer : layers_) {
        std::tie(hidden_states, residual) = layer->forward(positions, hidden_states, residual);
    }

    // Final norm with residual
    auto [output, _] = norm_->forward_with_residual(hidden_states, residual);

    return output;
}

// ============================================================================
// Qwen3ForCausalLM
// ============================================================================

// Define packed modules mapping
const Qwen3ForCausalLM::PackedModuleMapping Qwen3ForCausalLM::packed_modules_mapping = {
    {"q_proj", {"qkv_proj", std::string("q")}},
    {"k_proj", {"qkv_proj", std::string("k")}},
    {"v_proj", {"qkv_proj", std::string("v")}},
    {"gate_proj", {"gate_up_proj", 0}},
    {"up_proj", {"gate_up_proj", 1}},
};

Qwen3ForCausalLM::Qwen3ForCausalLM(const ModelConfig& config)
    : tie_word_embeddings_(config.tie_word_embeddings) {

    // Base model
    model_ = register_module("model", std::make_shared<Qwen3Model>(config));

    // Language modeling head
    lm_head_ = register_module("lm_head",
        std::make_shared<ParallelLMHead>(config.vocab_size, config.hidden_size, false));

    // Tie embeddings if configured
    // Matches Python: self.lm_head.weight.data = self.model.embed_tokens.weight.data
    if (tie_word_embeddings_) {
        auto embed_weight = model_->embed_tokens()->named_parameters()["weight"];
        auto lm_head_weight = lm_head_->named_parameters()["weight"];
        lm_head_weight.set_data(embed_weight.data());
    }
}

torch::Tensor Qwen3ForCausalLM::forward(torch::Tensor input_ids, torch::Tensor positions) {
    return model_->forward(input_ids, positions);
}

torch::Tensor Qwen3ForCausalLM::compute_logits(torch::Tensor hidden_states) {
    return lm_head_->forward(hidden_states);
}

} // namespace nanovllm
