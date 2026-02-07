#pragma once

#include "nanovllm/config.h"
#include "nanovllm/engine/sequence.h"
#include "nanovllm/engine/block_manager.h"
#include <deque>
#include <vector>
#include <memory>

namespace nanovllm {

/**
 * Result of a scheduling operation.
 */
struct SchedulerOutput {
    /// Sequences scheduled for execution
    std::vector<Sequence*> scheduled_seqs;

    /// Whether this is prefill (true) or decode (false) phase
    bool is_prefill;
};

/**
 * Two-phase scheduler for managing sequence execution.
 *
 * Implements continuous batching with two phases:
 * 1. Prefill: Schedule waiting sequences for initial prompt processing
 * 2. Decode: Schedule running sequences for token generation
 *
 * Features:
 * - Preemption: Evict sequences when out of memory
 * - Block allocation via BlockManager
 * - Token budget management
 *
 * Thread-safety: Not thread-safe. External synchronization required.
 */
class Scheduler {
public:
    /**
     * Create a scheduler.
     *
     * @param config Engine configuration
     */
    explicit Scheduler(const Config& config);

    /**
     * Check if scheduler has no pending work.
     *
     * @return true if both waiting and running queues are empty
     */
    bool is_finished() const {
        return waiting_.empty() && running_.empty();
    }

    /**
     * Add a new sequence to the waiting queue.
     *
     * Transfers ownership of the sequence to the scheduler.
     *
     * @param seq Unique pointer to sequence
     */
    void add(std::unique_ptr<Sequence> seq);

    /**
     * Schedule sequences for execution (two-phase scheduling).
     *
     * Phase 1 (Prefill):
     * - Try to schedule waiting sequences
     * - Constraints: max_num_seqs, max_num_batched_tokens, block availability
     * - Allocate blocks and move to running queue
     * - Return with is_prefill=true if any scheduled
     *
     * Phase 2 (Decode):
     * - If no prefills, schedule running sequences
     * - Check if can append tokens (may need new blocks)
     * - Preempt sequences if out of memory
     * - Return with is_prefill=false
     *
     * @return SchedulerOutput with scheduled sequences and phase
     */
    SchedulerOutput schedule();

    /**
     * Postprocess generated tokens.
     *
     * For each sequence:
     * - Append generated token
     * - Check for completion (EOS or max_tokens)
     * - Deallocate finished sequences
     *
     * @param seqs Sequences that were executed
     * @param token_ids Generated token IDs (one per sequence)
     */
    void postprocess(const std::vector<Sequence*>& seqs,
                     const std::vector<int32_t>& token_ids);

    /**
     * Get block manager for direct access (e.g., for KV cache initialization).
     */
    BlockManager& block_manager() { return block_manager_; }
    const BlockManager& block_manager() const { return block_manager_; }

    // Statistics
    size_t num_waiting() const { return waiting_.size(); }
    size_t num_running() const { return running_.size(); }

private:
    /**
     * Preempt a sequence (evict from running to waiting).
     *
     * - Set status to WAITING
     * - Deallocate blocks
     * - Move to front of waiting queue
     *
     * @param seq Sequence to preempt
     */
    void preempt(std::unique_ptr<Sequence> seq);

    /**
     * Move sequence from running deque to ownership (for preemption).
     * Searches for the sequence pointer and transfers ownership.
     */
    std::unique_ptr<Sequence> extract_from_running(Sequence* seq_ptr);

    int32_t max_num_seqs_;
    int32_t max_num_batched_tokens_;
    int32_t eos_token_id_;

    BlockManager block_manager_;

    /// Waiting queue (FIFO, but preempted sequences go to front)
    std::deque<std::unique_ptr<Sequence>> waiting_;

    /// Running queue (sequences being executed)
    /// Note: We use raw pointers in scheduled output, but maintain ownership here
    std::deque<std::unique_ptr<Sequence>> running_;
};

} // namespace nanovllm
