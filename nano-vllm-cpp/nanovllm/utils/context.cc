#include "nanovllm/utils/context.h"

namespace nanovllm {

// Thread-local storage for execution context
thread_local ExecutionContext _context;

ExecutionContext& get_context() {
    return _context;
}

void set_context(const ExecutionContext& ctx) {
    _context = ctx;
}

void reset_context() {
    _context.reset();
}

} // namespace nanovllm
