#include "nanovllm/engine/scheduler.h"
#include <algorithm>
#include <stdexcept>

namespace nanovllm {

Scheduler::Scheduler(const Config& config)
    : max_num_seqs_(config.max_num_seqs),
      max_num_batched_tokens_(config.max_num_batched_tokens),
      eos_token_id_(config.eos_token_id),
      block_manager_(config.num_kvcache_blocks, config.kvcache_block_size) {
}

void Scheduler::add(std::unique_ptr<Sequence> seq) {
    seq->set_status(SequenceStatus::WAITING);
    waiting_.push_back(std::move(seq));
}

SchedulerOutput Scheduler::schedule() {
    SchedulerOutput output;
    output.is_prefill = false;

    // Phase 1: Prefill
    // Try to schedule waiting sequences for initial prompt processing
    int32_t num_seqs = 0;
    int32_t num_batched_tokens = 0;

    while (!waiting_.empty() && num_seqs < max_num_seqs_) {
        Sequence* seq = waiting_.front().get();

        // Check constraints
        int32_t seq_len = seq->num_tokens();
        int32_t tokens_to_process = seq_len - seq->num_cached_tokens();

        if (num_batched_tokens + tokens_to_process > max_num_batched_tokens_) {
            break;  // Would exceed token budget
        }

        if (!block_manager_.can_allocate(seq)) {
            break;  // Not enough blocks
        }

        // Schedule this sequence
        num_seqs++;
        block_manager_.allocate(seq);
        num_batched_tokens += tokens_to_process;
        seq->set_status(SequenceStatus::RUNNING);

        output.scheduled_seqs.push_back(seq);

        // Move from waiting to running
        running_.push_back(std::move(waiting_.front()));
        waiting_.pop_front();
    }

    if (!output.scheduled_seqs.empty()) {
        output.is_prefill = true;
        return output;
    }

    // Phase 2: Decode
    // Schedule running sequences for token generation
    std::vector<std::unique_ptr<Sequence>> decode_seqs;
    num_seqs = 0;

    while (!running_.empty() && num_seqs < max_num_seqs_) {
        std::unique_ptr<Sequence> seq = std::move(running_.front());
        running_.pop_front();

        // Check if we can append a token (may need new block)
        while (!block_manager_.can_append(seq.get())) {
            // Out of memory - need to preempt sequences
            if (!running_.empty()) {
                // Preempt from end of running queue (most recent)
                std::unique_ptr<Sequence> victim = std::move(running_.back());
                running_.pop_back();
                preempt(std::move(victim));
            } else {
                // No other sequences to preempt, must preempt self
                preempt(std::move(seq));
                seq = nullptr;  // Mark as preempted
                break;
            }
        }

        if (seq) {
            // Successfully reserved space for append
            num_seqs++;
            block_manager_.may_append(seq.get());
            output.scheduled_seqs.push_back(seq.get());
            decode_seqs.push_back(std::move(seq));
        }
    }

    if (output.scheduled_seqs.empty()) {
        throw std::runtime_error("Scheduler failed to schedule any sequences");
    }

    // Put scheduled sequences back to front of running queue (in reverse order)
    for (auto it = decode_seqs.rbegin(); it != decode_seqs.rend(); ++it) {
        running_.push_front(std::move(*it));
    }

    output.is_prefill = false;
    return output;
}

void Scheduler::preempt(std::unique_ptr<Sequence> seq) {
    seq->set_status(SequenceStatus::WAITING);
    block_manager_.deallocate(seq.get());

    // Add to front of waiting queue (priority)
    waiting_.push_front(std::move(seq));
}

void Scheduler::postprocess(const std::vector<Sequence*>& seqs,
                            const std::vector<int32_t>& token_ids) {
    if (seqs.size() != token_ids.size()) {
        throw std::invalid_argument("seqs and token_ids must have same size");
    }

    std::vector<Sequence*> finished_seqs;

    for (size_t i = 0; i < seqs.size(); i++) {
        Sequence* seq = seqs[i];
        int32_t token_id = token_ids[i];

        // Append generated token
        seq->append_token(token_id);

        // Check for completion
        bool is_eos = (!seq->ignore_eos() && token_id == eos_token_id_);
        bool is_max_tokens = (seq->num_completion_tokens() >= seq->max_tokens());

        if (is_eos || is_max_tokens) {
            seq->set_status(SequenceStatus::FINISHED);
            finished_seqs.push_back(seq);
        }
    }

    // Deallocate and remove finished sequences
    for (Sequence* seq : finished_seqs) {
        block_manager_.deallocate(seq);

        // Find and remove from running queue
        auto it = std::find_if(running_.begin(), running_.end(),
                               [seq](const std::unique_ptr<Sequence>& s) {
                                   return s.get() == seq;
                               });

        if (it != running_.end()) {
            running_.erase(it);
        } else {
            throw std::runtime_error("Finished sequence not found in running queue");
        }
    }
}

} // namespace nanovllm
