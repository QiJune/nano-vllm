#include "nanovllm/engine/sequence.h"
#include <stdexcept>

namespace nanovllm {

std::atomic<int64_t> Sequence::seq_counter_{0};

Sequence::Sequence(std::vector<int32_t> token_ids,
                   const SamplingParams& sampling_params)
    : seq_id_(seq_counter_++),
      status_(SequenceStatus::WAITING),
      token_ids_(std::move(token_ids)),
      last_token_(token_ids_.back()),
      num_tokens_(static_cast<int32_t>(token_ids_.size())),
      num_prompt_tokens_(static_cast<int32_t>(token_ids_.size())),
      num_cached_tokens_(0),
      temperature_(sampling_params.temperature),
      max_tokens_(sampling_params.max_tokens),
      ignore_eos_(sampling_params.ignore_eos) {

    if (token_ids_.empty()) {
        throw std::invalid_argument("token_ids cannot be empty");
    }

    sampling_params.validate();
}

std::vector<int32_t> Sequence::block(int32_t block_idx) const {
    if (block_idx < 0 || block_idx >= num_blocks()) {
        throw std::out_of_range("block_idx out of range");
    }

    int32_t start = block_idx * BLOCK_SIZE;
    int32_t end = std::min(start + BLOCK_SIZE, num_tokens_);

    return std::vector<int32_t>(token_ids_.begin() + start,
                                 token_ids_.begin() + end);
}

void Sequence::append_token(int32_t token_id) {
    token_ids_.push_back(token_id);
    last_token_ = token_id;
    num_tokens_++;
}

} // namespace nanovllm
