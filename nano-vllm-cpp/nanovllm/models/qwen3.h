#pragma once

#include <torch/torch.h>
#include "nanovllm/config.h"
#include "nanovllm/layers/linear.h"
#include "nanovllm/layers/layernorm.h"
#include "nanovllm/layers/attention.h"
#include "nanovllm/layers/activation.h"
#include "nanovllm/layers/rotary_embedding.h"
#include "nanovllm/layers/embed_head.h"
#include <memory>
#include <map>
#include <string>
#include <variant>

namespace nanovllm {

/**
 * Qwen3 Attention module.
 *
 * Combines QKV projection, rotary embeddings, multi-head attention, and output projection.
 * Optionally uses Q/K normalization when qkv_bias is false.
 */
class Qwen3Attention : public torch::nn::Module {
public:
    Qwen3Attention(
        int32_t hidden_size,
        int32_t num_heads,
        int32_t num_kv_heads,
        int32_t max_position = 4096 * 32,
        int32_t head_dim = -1,  // -1 means use hidden_size / num_heads
        float rms_norm_eps = 1e-6f,
        bool qkv_bias = false,
        float rope_theta = 1000000.0f,
        const std::optional<std::string>& rope_scaling = std::nullopt
    );

    torch::Tensor forward(torch::Tensor positions, torch::Tensor hidden_states);

    // Accessors for weight loading
    QKVParallelLinear* qkv_proj() { return qkv_proj_.get(); }
    RowParallelLinear* o_proj() { return o_proj_.get(); }
    Attention* attn() { return attn_.get(); }
    RMSNorm* q_norm() { return q_norm_.get(); }
    RMSNorm* k_norm() { return k_norm_.get(); }

private:
    int32_t total_num_heads_;
    int32_t num_heads_;         // Per-process (after TP sharding)
    int32_t total_num_kv_heads_;
    int32_t num_kv_heads_;      // Per-process
    int32_t head_dim_;
    int32_t q_size_;            // num_heads * head_dim
    int32_t kv_size_;           // num_kv_heads * head_dim
    float scaling_;
    bool qkv_bias_;

    std::shared_ptr<QKVParallelLinear> qkv_proj_;
    std::shared_ptr<RowParallelLinear> o_proj_;
    std::shared_ptr<RotaryEmbedding> rotary_emb_;
    std::shared_ptr<Attention> attn_;
    std::shared_ptr<RMSNorm> q_norm_;  // Optional, only when !qkv_bias
    std::shared_ptr<RMSNorm> k_norm_;  // Optional, only when !qkv_bias
};

/**
 * Qwen3 MLP module.
 *
 * Two-layer feed-forward network with SiLU activation:
 * - gate_up_proj: Merged gate and up projections (column parallel)
 * - SiluAndMul: Fused activation
 * - down_proj: Down projection (row parallel with all_reduce)
 */
class Qwen3MLP : public torch::nn::Module {
public:
    Qwen3MLP(
        int32_t hidden_size,
        int32_t intermediate_size,
        const std::string& hidden_act = "silu"
    );

    torch::Tensor forward(torch::Tensor x);

    // Accessors for weight loading
    MergedColumnParallelLinear* gate_up_proj() { return gate_up_proj_.get(); }
    RowParallelLinear* down_proj() { return down_proj_.get(); }

private:
    std::shared_ptr<MergedColumnParallelLinear> gate_up_proj_;
    std::shared_ptr<RowParallelLinear> down_proj_;
    std::shared_ptr<SiluAndMul> act_fn_;
};

/**
 * Qwen3 Decoder Layer.
 *
 * Single transformer layer with:
 * - Pre-attention RMSNorm
 * - Self-attention
 * - Post-attention RMSNorm
 * - MLP
 * - Residual connections (fused with RMSNorm)
 */
class Qwen3DecoderLayer : public torch::nn::Module {
public:
    explicit Qwen3DecoderLayer(const ModelConfig& config);

    /**
     * Forward pass.
     *
     * @param positions Position IDs [num_tokens]
     * @param hidden_states Input hidden states [num_tokens, hidden_size]
     * @param residual Previous residual (nullptr for first layer)
     * @return Tuple of (output_hidden_states, new_residual)
     */
    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor positions,
        torch::Tensor hidden_states,
        torch::Tensor residual
    );

    // Accessors for weight loading
    Qwen3Attention* self_attn() { return self_attn_.get(); }
    Qwen3MLP* mlp() { return mlp_.get(); }
    RMSNorm* input_layernorm() { return input_layernorm_.get(); }
    RMSNorm* post_attention_layernorm() { return post_attention_layernorm_.get(); }

private:
    std::shared_ptr<Qwen3Attention> self_attn_;
    std::shared_ptr<Qwen3MLP> mlp_;
    std::shared_ptr<RMSNorm> input_layernorm_;
    std::shared_ptr<RMSNorm> post_attention_layernorm_;
};

/**
 * Qwen3 Model (without language modeling head).
 *
 * Stacked transformer layers with embedding and final norm.
 */
class Qwen3Model : public torch::nn::Module {
public:
    explicit Qwen3Model(const ModelConfig& config);

    torch::Tensor forward(torch::Tensor input_ids, torch::Tensor positions);

    // Accessors for weight loading
    VocabParallelEmbedding* embed_tokens() { return embed_tokens_.get(); }
    Qwen3DecoderLayer* layer(int32_t idx) { return layers_[idx].get(); }
    int32_t num_layers() const { return static_cast<int32_t>(layers_.size()); }
    RMSNorm* norm() { return norm_.get(); }

private:
    std::shared_ptr<VocabParallelEmbedding> embed_tokens_;
    std::vector<std::shared_ptr<Qwen3DecoderLayer>> layers_;
    std::shared_ptr<RMSNorm> norm_;
};

/**
 * Qwen3 for Causal Language Modeling.
 *
 * Complete model with language modeling head.
 * Supports tied embeddings (lm_head shares weight with embed_tokens).
 */
class Qwen3ForCausalLM : public torch::nn::Module {
public:
    // Packed modules mapping for weight loading
    // Maps original weight names to (packed_name, component_id)
    using PackedModuleMapping = std::map<std::string, std::pair<std::string, std::variant<std::string, int>>>;

    static const PackedModuleMapping packed_modules_mapping;

    explicit Qwen3ForCausalLM(const ModelConfig& config);

    /**
     * Forward pass (returns hidden states, not logits).
     *
     * @param input_ids Token IDs [num_tokens]
     * @param positions Position IDs [num_tokens]
     * @return Hidden states [num_tokens, hidden_size]
     */
    torch::Tensor forward(torch::Tensor input_ids, torch::Tensor positions);

    /**
     * Compute logits from hidden states.
     *
     * @param hidden_states Hidden states [num_tokens, hidden_size]
     * @return Logits [num_seqs, vocab_size] (only on rank 0 for multi-GPU)
     */
    torch::Tensor compute_logits(torch::Tensor hidden_states);

    // Accessors
    Qwen3Model* model() { return model_.get(); }
    ParallelLMHead* lm_head() { return lm_head_.get(); }

private:
    std::shared_ptr<Qwen3Model> model_;
    std::shared_ptr<ParallelLMHead> lm_head_;
    bool tie_word_embeddings_;
};

} // namespace nanovllm
