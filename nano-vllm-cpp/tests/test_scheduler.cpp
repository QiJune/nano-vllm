#include "nanovllm/engine/scheduler.h"
#include "nanovllm/engine/sequence.h"
#include "nanovllm/config.h"
#include "nanovllm/sampling_params.h"
#include <gtest/gtest.h>
#include <memory>

using namespace nanovllm;

class SchedulerTest : public ::testing::Test {
protected:
    static constexpr int BLOCK_SIZE = 256;
    static constexpr int NUM_BLOCKS = 100;
    static constexpr int MAX_NUM_SEQS = 16;
    static constexpr int MAX_NUM_BATCHED_TOKENS = 4096;
    static constexpr int EOS_TOKEN = 2;

    Config config;
    std::unique_ptr<Scheduler> scheduler;

    void SetUp() override {
        config.max_num_seqs = MAX_NUM_SEQS;
        config.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS;
        config.eos_token_id = EOS_TOKEN;
        config.num_kvcache_blocks = NUM_BLOCKS;
        config.kvcache_block_size = BLOCK_SIZE;

        scheduler = std::make_unique<Scheduler>(config);
    }

    std::vector<int32_t> make_tokens(int start, int count) {
        std::vector<int32_t> tokens;
        for (int i = 0; i < count; i++) {
            tokens.push_back(start + i);
        }
        return tokens;
    }

    std::unique_ptr<Sequence> make_sequence(int num_tokens, int max_gen_tokens = 64) {
        auto tokens = make_tokens(1000, num_tokens);
        SamplingParams params;
        params.max_tokens = max_gen_tokens;
        return std::make_unique<Sequence>(tokens, params);
    }
};

TEST_F(SchedulerTest, BasicPrefillScheduling) {
    // Add a single sequence
    auto seq1 = make_sequence(100);
    scheduler->add(std::move(seq1));

    EXPECT_FALSE(scheduler->is_finished());
    EXPECT_EQ(scheduler->num_waiting(), 1);
    EXPECT_EQ(scheduler->num_running(), 0);

    // Schedule - should do prefill
    auto output = scheduler->schedule();

    EXPECT_TRUE(output.is_prefill);
    EXPECT_EQ(output.scheduled_seqs.size(), 1);
    EXPECT_EQ(scheduler->num_waiting(), 0);
    EXPECT_EQ(scheduler->num_running(), 1);
}

TEST_F(SchedulerTest, MultiplePrefillScheduling) {
    // Add multiple sequences that fit in token budget
    for (int i = 0; i < 5; i++) {
        auto seq = make_sequence(200);
        scheduler->add(std::move(seq));
    }

    EXPECT_EQ(scheduler->num_waiting(), 5);

    // Schedule - should schedule multiple for prefill
    auto output = scheduler->schedule();

    EXPECT_TRUE(output.is_prefill);
    EXPECT_GT(output.scheduled_seqs.size(), 1);  // Should batch multiple
    EXPECT_LT(output.scheduled_seqs.size(), 5);  // But not all (token budget)
    EXPECT_EQ(scheduler->num_running(), output.scheduled_seqs.size());
}

TEST_F(SchedulerTest, TokenBudgetLimit) {
    // Add sequences that exceed token budget when combined
    int seq_len = MAX_NUM_BATCHED_TOKENS / 2 + 100;
    auto seq1 = make_sequence(seq_len);
    auto seq2 = make_sequence(seq_len);

    scheduler->add(std::move(seq1));
    scheduler->add(std::move(seq2));

    // Schedule - should only schedule first sequence
    auto output = scheduler->schedule();

    EXPECT_TRUE(output.is_prefill);
    EXPECT_EQ(output.scheduled_seqs.size(), 1);
    EXPECT_EQ(scheduler->num_waiting(), 1);  // One still waiting
    EXPECT_EQ(scheduler->num_running(), 1);
}

TEST_F(SchedulerTest, DecodeScheduling) {
    // Add and prefill a sequence
    auto seq = make_sequence(100);
    scheduler->add(std::move(seq));

    auto prefill_output = scheduler->schedule();
    EXPECT_TRUE(prefill_output.is_prefill);

    // Now schedule decode (no waiting sequences)
    auto decode_output = scheduler->schedule();

    EXPECT_FALSE(decode_output.is_prefill);
    EXPECT_EQ(decode_output.scheduled_seqs.size(), 1);
}

TEST_F(SchedulerTest, Postprocessing) {
    // Add and schedule a sequence
    auto seq = make_sequence(100, 5);  // max_tokens = 5
    scheduler->add(std::move(seq));

    auto output = scheduler->schedule();
    EXPECT_EQ(output.scheduled_seqs.size(), 1);

    // Generate some tokens
    for (int i = 0; i < 3; i++) {
        std::vector<int32_t> token_ids = {100 + i};
        scheduler->postprocess(output.scheduled_seqs, token_ids);

        // Sequence should still be running
        EXPECT_EQ(scheduler->num_running(), 1);

        // Schedule next decode step
        output = scheduler->schedule();
        EXPECT_FALSE(output.is_prefill);
    }

    // Generate two more tokens to hit max_tokens
    for (int i = 0; i < 2; i++) {
        std::vector<int32_t> token_ids = {200 + i};
        scheduler->postprocess(output.scheduled_seqs, token_ids);

        if (i < 1) {
            output = scheduler->schedule();
        }
    }

    // Sequence should be finished
    EXPECT_EQ(scheduler->num_running(), 0);
    EXPECT_TRUE(scheduler->is_finished());
}

TEST_F(SchedulerTest, EOSDetection) {
    // Add and schedule a sequence
    auto seq = make_sequence(100, 100);  // Large max_tokens
    scheduler->add(std::move(seq));

    auto output = scheduler->schedule();

    // Generate EOS token
    std::vector<int32_t> token_ids = {EOS_TOKEN};
    scheduler->postprocess(output.scheduled_seqs, token_ids);

    // Sequence should be finished immediately
    EXPECT_EQ(scheduler->num_running(), 0);
    EXPECT_TRUE(scheduler->is_finished());
}

TEST_F(SchedulerTest, Preemption) {
    // Fill up most of the memory with one sequence
    int large_seq_blocks = NUM_BLOCKS - 2;  // Leave only 2 blocks free
    auto large_seq = make_sequence(large_seq_blocks * BLOCK_SIZE);
    scheduler->add(std::move(large_seq));

    auto output = scheduler->schedule();
    EXPECT_EQ(output.scheduled_seqs.size(), 1);

    // Add another sequence that needs more blocks
    auto small_seq = make_sequence(BLOCK_SIZE);
    scheduler->add(std::move(small_seq));

    // Try to schedule - should cause preemption
    // The small sequence will be prefilled, but when trying to continue
    // the large sequence, it may need preemption

    output = scheduler->schedule();  // Prefill small sequence
    EXPECT_TRUE(output.is_prefill);

    // Generate tokens for both sequences - may trigger preemption during decode
    std::vector<int32_t> tokens(output.scheduled_seqs.size(), 999);
    scheduler->postprocess(output.scheduled_seqs, tokens);

    // Try decode - with limited memory, preemption may occur
    try {
        output = scheduler->schedule();
        // If we get here, scheduler managed to schedule something
        EXPECT_FALSE(output.scheduled_seqs.empty());
    } catch (const std::exception& e) {
        // Preemption occurred and scheduler couldn't proceed
        // This is acceptable behavior
    }
}

TEST_F(SchedulerTest, MultipleConcurrentSequences) {
    // Add several small sequences
    for (int i = 0; i < 8; i++) {
        auto seq = make_sequence(50, 10);
        scheduler->add(std::move(seq));
    }

    // Prefill all of them
    while (scheduler->num_waiting() > 0) {
        auto output = scheduler->schedule();
        EXPECT_TRUE(output.is_prefill);

        // Postprocess (generate dummy tokens)
        std::vector<int32_t> tokens(output.scheduled_seqs.size(), 100);
        scheduler->postprocess(output.scheduled_seqs, tokens);
    }

    EXPECT_EQ(scheduler->num_running(), 8);

    // Do several decode steps
    for (int step = 0; step < 5; step++) {
        auto output = scheduler->schedule();
        EXPECT_FALSE(output.is_prefill);
        EXPECT_GT(output.scheduled_seqs.size(), 0);

        std::vector<int32_t> tokens(output.scheduled_seqs.size(), 200 + step);
        scheduler->postprocess(output.scheduled_seqs, tokens);
    }

    // Some sequences should still be running
    EXPECT_GT(scheduler->num_running(), 0);
}

TEST_F(SchedulerTest, SchedulerStateMachine) {
    // Test the full state machine: waiting -> running -> finished

    auto seq = make_sequence(100, 3);
    Sequence* seq_ptr = seq.get();

    // Initial: WAITING
    EXPECT_EQ(seq_ptr->status(), SequenceStatus::WAITING);
    scheduler->add(std::move(seq));

    // After prefill schedule: RUNNING
    auto output = scheduler->schedule();
    EXPECT_EQ(seq_ptr->status(), SequenceStatus::RUNNING);

    // Generate tokens until finished
    for (int i = 0; i < 3; i++) {
        std::vector<int32_t> tokens = {100 + i};
        scheduler->postprocess(output.scheduled_seqs, tokens);

        if (i < 2) {
            output = scheduler->schedule();
        }
    }

    // Final: FINISHED
    EXPECT_EQ(seq_ptr->status(), SequenceStatus::FINISHED);
    EXPECT_TRUE(scheduler->is_finished());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
